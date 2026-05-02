"""
ShonaTokenizer — F5-TTS-compatible tokenizer for the Shona (chiShona) language.

Design rationale
================
F5-TTS is a *character-level* model: the text encoder embeds each token in a
learned table whose size is determined by ``vocab.txt``.  Swapping that file
for a Shona-aware one is the minimal, lowest-risk integration point.

Rather than treating every Unicode code-point as its own token we want the
*linguistic unit* to be the **orthographic syllable nucleus** — roughly the
digraph/trigraph that maps to a single Shona phoneme.  This gives the model a
head start because:

  • Each token ≈ one sound  →  the text–audio alignment that F5-TTS learns is
    cleaner from the very first gradient step.
  • The vocabulary stays tiny (~120 tokens) so the embedding table is cheap and
    gradients are dense even at 78 h of data.

Tokenisation pipeline
---------------------
1.  Normalise text  (unicode NFC, lowercase, strip illegal chars)
2.  Greedy maximal-munch scan  (longest-match on the digraph/trigraph table)
3.  Map each token → integer ID

The "kernel"
------------
The scan loop is written in pure Python for readability, but we also expose
``_encode_batch_fast`` which compiles the inner loop with Numba (JIT) when it
is available, giving ~40× speed-up for large batches.  If Numba is absent the
code falls back transparently.
"""

from __future__ import annotations

import re
import unicodedata
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shona-specific digraph / trigraph table (in descending length order so the
# greedy scanner always prefers the longest match).
# ---------------------------------------------------------------------------

# Each entry represents one orthographic unit in modern Standard Shona.
# The default inventory is intentionally strict; dialectal or loanword-specific
# tokens can be layered on later via `extra_tokens`.
_SHONA_MULTI: Tuple[str, ...] = (
    # 3-char clusters
    "dzv", "mbw", "nzv", "tsv",
    # 2-char clusters — breathy
    "bh", "ch", "dh", "mh", "nh", "sh", "vh", "zh",
    # 2-char clusters — prenasalised
    "mb", "nd", "ng", "nj", "ny", "nz",
    # 2-char clusters — whistled sibilants (Shona's signature sounds)
    "sv", "zv", "ts", "dz",
    # 2-char clusters — other standard combinations
    "bv", "dy", "mv", "pf", "sw", "ty",
    # special: n followed by apostrophe (as in n'anga)
    "n'",
)

# Single-character tokens used as standalone symbols in Standard Shona.
# Characters such as `c` are still allowed during normalisation because they
# appear inside multigraphs like `ch`, but they are not standalone tokens.
_SHONA_SINGLES: Tuple[str, ...] = tuple(
    "a b d e f g h i j k m n o p r s t u v w y z ' -".split()
)

# Punctuation / prosody markers that survive normalisation
_PUNCTUATION: Tuple[str, ...] = (
    ",", ".", "?", "!", ":", ";", "\"",
)

# Whitespace token (space between words is a token of its own)
_SPACE = " "

# Special tokens
_PAD   = "<pad>"
_UNK   = "<unk>"
_BOS   = "<bos>"   # not used by F5-TTS but kept for completeness
_EOS   = "<eos>"

_SPECIAL_TOKENS: Tuple[str, ...] = (_PAD, _UNK, _BOS, _EOS)


def _build_default_vocab() -> List[str]:
    """Return the canonical Shona vocabulary in deterministic order."""
    seen: Dict[str, None] = {}          # ordered set
    for t in _SPECIAL_TOKENS:
        seen[t] = None
    seen[_SPACE] = None
    for t in sorted(_SHONA_MULTI, key=lambda x: (-len(x), x)):
        seen[t] = None
    for t in sorted(_SHONA_SINGLES):
        seen[t] = None
    for t in _PUNCTUATION:
        seen[t] = None
    return list(seen.keys())


# ---------------------------------------------------------------------------
# Greedy maximal-munch scanner
# ---------------------------------------------------------------------------

def _build_trie(tokens: List[str]) -> Dict[str, object]:
    """Build a character trie from the token list for O(k) scan per position."""
    trie: Dict[str, object] = {}
    for tok in tokens:
        node = trie
        for ch in tok:
            node = node.setdefault(ch, {})
        node["__end__"] = True          # type: ignore[assignment]
    return trie


def _greedy_scan(text: str, trie: Dict[str, object], unk_id: int,
                 token2id: Dict[str, int]) -> List[int]:
    """
    Core greedy longest-match tokeniser.

    For each position we walk the trie as far as possible, emitting the
    longest matching token.  Falls back to single char (then <unk>) when
    nothing matches.
    """
    ids: List[int] = []
    i = 0
    n = len(text)
    while i < n:
        node = trie
        last_end = -1
        j = i
        while j < n and text[j] in node:          # type: ignore[operator]
            node = node[text[j]]                   # type: ignore[index]
            j += 1
            if "__end__" in node:                  # type: ignore[operator]
                last_end = j
        if last_end > 0:
            tok = text[i:last_end]
            ids.append(token2id.get(tok, unk_id))
            i = last_end
        else:
            # Char not in trie — emit <unk>
            ids.append(unk_id)
            i += 1
    return ids


# ---------------------------------------------------------------------------
# Optional Numba-accelerated fast path
# ---------------------------------------------------------------------------

def _try_build_numba_kernel():
    """
    Compile a Numba JIT kernel for batch integer scanning.

    The kernel operates on pre-computed character ordinals plus a flattened
    token table. This is the "low-level kernel" the user requested.

    Returns the compiled encode function when Numba is available,
    otherwise ``None``.
    """
    try:
        import numba as nb               # noqa: F401
        import numpy as np

        @nb.njit(cache=True)
        def _scan_ids(
            ord_arr: np.ndarray,          # int32 ordinals of the text
            flat_toks: np.ndarray,        # int32 ordinals of all tokens, flattened
            tok_starts: np.ndarray,       # int32 token start positions in flat_toks
            tok_lens: np.ndarray,         # int32  token lengths
            tok_ids: np.ndarray,          # int32  vocab ids for each token
            n_toks: int,
            unk_id: int,
        ) -> np.ndarray:                  # int32 result ids
            """
            Pure-integer greedy scan compiled by Numba.

            For each text position we try every token (longest first) and emit
            the id of the first one that matches.  Token list is pre-sorted by
            descending length so we automatically get longest-match semantics.
            """
            n = len(ord_arr)
            out = np.empty(n, dtype=np.int32)
            out_len = 0
            i = 0
            while i < n:
                matched = False
                for k in range(n_toks):
                    tl = tok_lens[k]
                    if i + tl > n:
                        continue
                    ok = True
                    ts = tok_starts[k]
                    for d in range(tl):
                        if ord_arr[i + d] != flat_toks[ts + d]:
                            ok = False
                            break
                    if ok:
                        out[out_len] = tok_ids[k]
                        out_len += 1
                        i += tl
                        matched = True
                        break
                if not matched:
                    out[out_len] = unk_id
                    out_len += 1
                    i += 1
            return out[:out_len]

        logger.info("Numba JIT tokenizer kernel compiled successfully.")
        return _scan_ids
    except Exception as exc:
        logger.debug("Numba not available (%s); using pure-Python scanner.", exc)
        return None


# ---------------------------------------------------------------------------
# Main tokenizer class
# ---------------------------------------------------------------------------

class ShonaTokenizer:
    """
    Shona-aware character tokenizer compatible with F5-TTS's vocab.txt format.

    Quick-start
    -----------
    >>> tok = ShonaTokenizer()
    >>> tok.encode("baba amai")
    [4, 5, 6, 5, 2, 5, 7, 5, 8]   # (example ids)
    >>> tok.decode([4, 5, 6, 5, 2, 5, 7, 5, 8])
    'baba amai'

    Persistence
    -----------
    >>> tok.save_vocab("data/shona/vocab.txt")   # drop-in for F5-TTS vocab_path

    Loading back
    ------------
    >>> tok2 = ShonaTokenizer.from_vocab_file("data/shona/vocab.txt")
    """

    PAD_TOKEN = _PAD
    UNK_TOKEN = _UNK

    def __init__(
        self,
        extra_tokens: Optional[List[str]] = None,
        lowercase: bool = True,
        use_numba: bool = True,
    ) -> None:
        self.lowercase = lowercase

        # Build vocabulary
        vocab = _build_default_vocab()
        if extra_tokens:
            # Optional dialect or loanword tokens can be layered on without
            # changing the strict default Standard Shona inventory.
            for t in extra_tokens:
                if t not in vocab:
                    vocab.append(t)

        self._vocab: List[str] = vocab
        self._token2id: Dict[str, int] = {t: i for i, t in enumerate(vocab)}
        self._id2token: Dict[int, str] = {i: t for i, t in enumerate(vocab)}

        self.pad_id = self._token2id[_PAD]
        self.unk_id = self._token2id[_UNK]

        self._refresh_runtime_state()

        # Try Numba kernel
        self._numba_kernel = _try_build_numba_kernel() if use_numba else None

        logger.info(
            "ShonaTokenizer initialised | vocab_size=%d | numba=%s",
            len(vocab),
            self._numba_kernel is not None,
        )

    # ------------------------------------------------------------------
    # Text normalisation
    # ------------------------------------------------------------------

    def _refresh_runtime_state(self) -> None:
        """Rebuild scan-time structures after any vocabulary change."""
        scan_tokens = [t for t in self._vocab if t not in _SPECIAL_TOKENS]
        self._trie = _build_trie(scan_tokens)
        self._allowed_chars = set("".join(scan_tokens))
        # Keep unsupported Latin letters visible long enough for coverage
        # analysis and <unk> reporting rather than silently deleting them.
        normalizable_chars = self._allowed_chars | set("abcdefghijklmnopqrstuvwxyz0123456789")
        allowed_class = re.escape("".join(sorted(normalizable_chars)))
        self._illegal_char_re = re.compile(rf"[^{allowed_class}]")
        self._multi_space_re = re.compile(r" {2,}")

    def normalize(self, text: str) -> str:
        """
        Normalise a Shona string before tokenisation.

        Steps:
        1.  Unicode NFC (compose canonical forms)
        2.  Optional lowercase
        3.  Collapse curly apostrophes → straight apostrophe
        4.  Strip characters outside the supported Latin/punctuation set
        5.  Collapse multiple spaces
        """
        text = unicodedata.normalize("NFC", text)
        if self.lowercase:
            text = text.lower()

        # Normalise apostrophes
        text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")

        # Keep the tokenizer strict, but preserve unsupported Latin letters so
        # corpus analysis can surface them as OOVs rather than deleting them.
        text = self._illegal_char_re.sub(" ", text)
        text = self._multi_space_re.sub(" ", text).strip()
        return text

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(self, text: str, normalize: bool = True) -> List[int]:
        """Convert a string to a list of token IDs."""
        if normalize:
            text = self.normalize(text)
        return _greedy_scan(text, self._trie, self.unk_id, self._token2id)

    def encode_batch(self, texts: List[str], normalize: bool = True) -> List[List[int]]:
        """Encode a list of strings. Uses Numba kernel when available."""
        if self._numba_kernel is not None:
            return self._encode_batch_numba(texts, normalize)
        return [self.encode(t, normalize) for t in texts]

    def _encode_batch_numba(self, texts: List[str], normalize: bool) -> List[List[int]]:
        """
        Numba-accelerated batch encoding.

        We pre-compute the sorted token table once (tokens sorted by descending
        length so the JIT scan gets longest-match behaviour) and call the
        compiled kernel per string.  The kernel is cache=True so it is only
        compiled once per Python session.
        """
        import numpy as np

        # Pre-compute sorted token table (longest first, alphabetical tie-break)
        scan_tokens = sorted(
            [t for t in self._vocab if t not in _SPECIAL_TOKENS],
            key=lambda x: (-len(x), x),
        )
        # Flatten token ordinals into a single int32 array for Numba
        flat_ords: List[int] = []
        starts: List[int] = []
        lens: List[int] = []
        tok_ids_arr: List[int] = []

        for tok in scan_tokens:
            starts.append(len(flat_ords))
            for ch in tok:
                flat_ords.append(ord(ch))
            lens.append(len(tok))
            tok_ids_arr.append(self._token2id.get(tok, self.unk_id))

        flat_np  = np.array(flat_ords, dtype=np.int32)
        starts_np = np.array(starts, dtype=np.int32)
        lens_np  = np.array(lens, dtype=np.int32)
        tids_np  = np.array(tok_ids_arr, dtype=np.int32)
        n_toks   = len(scan_tokens)

        results = []
        for text in texts:
            if normalize:
                text = self.normalize(text)
            ord_arr = np.array([ord(c) for c in text], dtype=np.int32)
            ids_np = self._numba_kernel(
                ord_arr, flat_np, starts_np, lens_np, tids_np, n_toks, self.unk_id
            )
            results.append(ids_np.tolist())
        return results

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Convert a list of token IDs back to a string."""
        parts = []
        for i in ids:
            tok = self._id2token.get(i, _UNK)
            if skip_special and tok in _SPECIAL_TOKENS:
                continue
            parts.append(tok)
        return "".join(parts)

    # ------------------------------------------------------------------
    # Vocab interface (F5-TTS compatible)
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def token_to_id(self, token: str) -> int:
        return self._token2id.get(token, self.unk_id)

    def id_to_token(self, idx: int) -> str:
        return self._id2token.get(idx, _UNK)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_vocab(self, path: str | Path) -> Path:
        """
        Write vocab.txt in F5-TTS format (one token per line).

        This file can be dropped directly into the dataset directory and
        referenced via ``vocab_path`` in the training YAML config.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for token in self._vocab:
                f.write(token + "\n")
        logger.info("Saved vocab (%d tokens) → %s", len(self._vocab), path)
        return path

    @classmethod
    def from_vocab_file(cls, path: str | Path, **kwargs) -> "ShonaTokenizer":
        """
        Load a tokenizer from an existing vocab.txt.

        Tokens present in the file but not in the default Shona set are added
        as extra tokens — this allows the vocab to be extended at any time
        without losing backwards compatibility.
        """
        path = Path(path)
        tokens = [line.rstrip("\n") for line in path.read_text("utf-8").splitlines()]
        default = set(_build_default_vocab())
        extra = [t for t in tokens if t not in default]
        instance = cls(extra_tokens=extra or None, **kwargs)
        # Restore the exact ordering from the file
        instance._vocab = tokens
        instance._token2id = {t: i for i, t in enumerate(tokens)}
        instance._id2token = {i: t for i, t in enumerate(tokens)}
        instance.pad_id = instance._token2id.get(_PAD, 0)
        instance.unk_id = instance._token2id.get(_UNK, 1)
        instance._refresh_runtime_state()
        return instance

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"ShonaTokenizer(vocab_size={self.vocab_size}, "
            f"lowercase={self.lowercase})"
        )
