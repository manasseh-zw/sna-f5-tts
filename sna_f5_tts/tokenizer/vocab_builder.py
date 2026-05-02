"""
VocabBuilder — corpus-driven vocabulary analysis and optional BPE extension.

This module handles two jobs:
  1. Scan the training corpus and verify every character/digraph is covered
     by ShonaTokenizer's default vocabulary (coverage analysis + OOV report).
  2. Optionally train a SentencePiece BPE model on the corpus text to discover
     high-frequency subword units that could extend the vocabulary beyond the
     hand-crafted digraph table.

Why BPE on top of the digraph table?
--------------------------------------
Shona is an agglutinative Bantu language with a rich prefix/suffix morphology.
Common morpheme prefixes (mu-, va-, chi-, ku-, …) and suffix patterns (-a, -wa,
-nga, …) repeat thousands of times across 78 h of speech.  Giving the model a
dedicated token for "musha" (home) or "musikana" (girl) rather than spelling it
character-by-character reduces the sequence length and creates a stronger
alignment signal with the mel spectrogram.

The BPE layer is *additive*: the final vocab is always a superset of the base
digraph vocab, so the tokeniser degrades gracefully to character-level for any
word outside the learned subword list.
"""

from __future__ import annotations

import csv
import json
import logging
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class VocabBuilder:
    """
    Analyse a Shona TTS corpus and optionally extend the base vocabulary.

    Parameters
    ----------
    tokenizer : ShonaTokenizer
        The base tokenizer whose vocabulary we are auditing / extending.

    Example
    -------
    >>> from sna_f5_tts.tokenizer import ShonaTokenizer
    >>> from sna_f5_tts.tokenizer.vocab_builder import VocabBuilder
    >>> tok = ShonaTokenizer()
    >>> vb = VocabBuilder(tok)
    >>> stats = vb.analyse_corpus("data/shona/metadata.csv", text_col="text")
    >>> vb.print_report(stats)
    >>> # Optionally train BPE and save extended vocab
    >>> vb.extend_with_bpe("data/shona/corpus.txt", vocab_size=256)
    >>> tok.save_vocab("data/shona/vocab.txt")
    """

    def __init__(self, tokenizer) -> None:  # avoid circular import with string hint
        self.tokenizer = tokenizer

    # ------------------------------------------------------------------
    # Corpus analysis
    # ------------------------------------------------------------------

    def analyse_corpus(
        self,
        metadata_path: str | Path,
        text_col: str = "text",
        delimiter: str = "|",
        max_rows: Optional[int] = None,
    ) -> Dict:
        """
        Read a pipe-delimited metadata CSV and compute coverage statistics.

        Returns a dict with keys:
          - n_utterances          : int
          - n_tokens              : int   (after ShonaTokenizer encoding)
          - unk_rate              : float (fraction of tokens that are <unk>)
          - oov_chars             : Counter  {char: count}
          - token_freq            : Counter  {token: count}
          - char_freq             : Counter  {char: count}
          - avg_utt_len_tokens    : float
        """
        metadata_path = Path(metadata_path)
        oov_chars: Counter = Counter()
        token_freq: Counter = Counter()
        char_freq: Counter = Counter()
        n_unk = 0
        n_total = 0
        n_utt = 0
        total_tok_len = 0

        with open(metadata_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for i, row in enumerate(reader):
                if max_rows and i >= max_rows:
                    break
                text = (row.get(text_col) or "").strip()
                if not text:
                    continue

                normalised = self.tokenizer.normalize(text)
                ids = self.tokenizer.encode(normalised, normalize=False)

                for ch in normalised:
                    char_freq[ch] += 1
                    if ch not in self.tokenizer._allowed_chars:
                        oov_chars[ch] += 1

                for tid in ids:
                    tok = self.tokenizer.id_to_token(tid)
                    token_freq[tok] += 1
                    if tid == self.tokenizer.unk_id:
                        n_unk += 1

                n_total += len(ids)
                total_tok_len += len(ids)
                n_utt += 1

        unk_rate = n_unk / n_total if n_total else 0.0
        return {
            "n_utterances": n_utt,
            "n_tokens": n_total,
            "unk_rate": unk_rate,
            "oov_chars": oov_chars,
            "token_freq": token_freq,
            "char_freq": char_freq,
            "avg_utt_len_tokens": total_tok_len / n_utt if n_utt else 0.0,
        }

    def print_report(self, stats: Dict) -> None:
        """Pretty-print the coverage report."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            console.print("\n[bold cyan]── Shona Vocab Coverage Report ──[/bold cyan]")
            console.print(f"  Utterances      : {stats['n_utterances']:,}")
            console.print(f"  Total tokens    : {stats['n_tokens']:,}")
            console.print(f"  Avg utt length  : {stats['avg_utt_len_tokens']:.1f} tokens")
            console.print(f"  UNK rate        : {stats['unk_rate']*100:.3f}%")

            if stats["oov_chars"]:
                console.print("\n[bold red]  OOV characters (not in vocab):[/bold red]")
                for ch, cnt in stats["oov_chars"].most_common(20):
                    console.print(f"    {repr(ch):<12} → {cnt:,} occurrences")
            else:
                console.print("\n[bold green]  ✓ Full coverage — zero OOV characters.[/bold green]")

            t = Table(title="Top-30 token frequencies", show_lines=False)
            t.add_column("Token", style="yellow")
            t.add_column("Count", justify="right")
            for tok, cnt in stats["token_freq"].most_common(30):
                t.add_row(repr(tok), f"{cnt:,}")
            console.print(t)
        except ImportError:
            print("\n── Shona Vocab Coverage Report ──")
            print(f"  Utterances   : {stats['n_utterances']:,}")
            print(f"  Total tokens : {stats['n_tokens']:,}")
            print(f"  UNK rate     : {stats['unk_rate']*100:.3f}%")
            if stats["oov_chars"]:
                print("  OOV chars:", dict(stats["oov_chars"].most_common(10)))
            else:
                print("  Full coverage — zero OOV.")

    def save_report(self, stats: Dict, path: str | Path) -> None:
        """Serialise the coverage report to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {
            k: dict(v) if isinstance(v, Counter) else v
            for k, v in stats.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, ensure_ascii=False, indent=2)
        logger.info("Coverage report saved → %s", path)

    # ------------------------------------------------------------------
    # BPE / SentencePiece extension
    # ------------------------------------------------------------------

    def extract_corpus_text(
        self,
        metadata_path: str | Path,
        output_txt: str | Path,
        text_col: str = "text",
        delimiter: str = "|",
    ) -> Path:
        """
        Dump normalised utterance text, one line per utterance, to a plain-text
        file suitable for SentencePiece training.
        """
        metadata_path = Path(metadata_path)
        output_txt = Path(output_txt)
        output_txt.parent.mkdir(parents=True, exist_ok=True)

        n = 0
        with (
            open(metadata_path, "r", encoding="utf-8") as fin,
            open(output_txt, "w", encoding="utf-8") as fout,
        ):
            reader = csv.DictReader(fin, delimiter=delimiter)
            for row in reader:
                text = (row.get(text_col) or "").strip()
                if not text:
                    continue
                fout.write(self.tokenizer.normalize(text) + "\n")
                n += 1

        logger.info("Wrote %d lines → %s", n, output_txt)
        return output_txt

    def train_bpe(
        self,
        corpus_txt: str | Path,
        model_prefix: str = "shona_bpe",
        vocab_size: int = 512,
        character_coverage: float = 1.0,
        model_type: str = "bpe",
        output_dir: str | Path = "tokenizer_artifacts",
    ) -> Path:
        """
        Train a SentencePiece BPE model on the Shona corpus.

        Parameters
        ----------
        corpus_txt      : plain text file (one utterance per line)
        model_prefix    : prefix for .model and .vocab output files
        vocab_size      : target vocab size (for 78 h Shona, 256–512 is good)
        character_coverage : 1.0 ensures all chars in the corpus are covered
        model_type      : "bpe" (deterministic) or "unigram" (probabilistic)
        output_dir      : where to save .model / .vocab files

        Returns the path to the trained .model file.
        """
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError(
                "SentencePiece is not installed. "
                "Run: pip install sentencepiece"
            ) from exc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_prefix_path = str(output_dir / model_prefix)

        # Define user-defined symbols: our hand-crafted Shona tokens so that
        # BPE never splits them (e.g. "sv" stays as one token, not "s"+"v")
        from sna_f5_tts.tokenizer.shona_tokenizer import (
            _SHONA_MULTI, _SPECIAL_TOKENS, _SPACE,
        )
        user_defined = list(_SHONA_MULTI)

        logger.info(
            "Training SentencePiece %s | vocab_size=%d | corpus=%s",
            model_type.upper(), vocab_size, corpus_txt,
        )

        spm.SentencePieceTrainer.train(
            input=str(corpus_txt),
            model_prefix=model_prefix_path,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            # Lock in special token IDs so they match ShonaTokenizer
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece=_SPECIAL_TOKENS[0],   # <pad>
            unk_piece=_SPECIAL_TOKENS[1],   # <unk>
            bos_piece=_SPECIAL_TOKENS[2],   # <bos>
            eos_piece=_SPECIAL_TOKENS[3],   # <eos>
            user_defined_symbols=",".join(user_defined),
            # Treat whitespace as a real character (critical for TTS)
            add_dummy_prefix=False,
            remove_extra_whitespaces=True,
            normalization_rule_name="nfkc",
        )

        model_path = Path(model_prefix_path + ".model")
        logger.info("SentencePiece model saved → %s", model_path)
        return model_path

    def extend_with_bpe(
        self,
        corpus_txt: str | Path,
        vocab_size: int = 512,
        model_type: str = "bpe",
        output_dir: str | Path = "tokenizer_artifacts",
    ) -> List[str]:
        """
        Train BPE and merge learned subwords into the tokenizer's vocabulary.

        New tokens are appended to the existing vocabulary, so all existing
        IDs remain stable.  Returns the list of newly added tokens.
        """
        model_path = self.train_bpe(
            corpus_txt=corpus_txt,
            vocab_size=vocab_size,
            model_type=model_type,
            output_dir=output_dir,
        )

        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.load(str(model_path))

        existing = set(self.tokenizer._vocab)
        new_tokens: List[str] = []

        for idx in range(sp.get_piece_size()):
            piece = sp.id_to_piece(idx)
            # SentencePiece uses ▁ for space-prefix; strip it
            piece = piece.replace("▁", " ").strip()
            if piece and piece not in existing and len(piece) > 1:
                new_tokens.append(piece)
                existing.add(piece)

        if new_tokens:
            self.tokenizer._vocab.extend(new_tokens)
            self.tokenizer._token2id = {
                t: i for i, t in enumerate(self.tokenizer._vocab)
            }
            self.tokenizer._id2token = {
                i: t for i, t in enumerate(self.tokenizer._vocab)
            }
            logger.info(
                "Added %d BPE subword tokens. New vocab size: %d",
                len(new_tokens), len(self.tokenizer._vocab),
            )
        else:
            logger.info("No new tokens added (all BPE pieces already in vocab).")

        return new_tokens
