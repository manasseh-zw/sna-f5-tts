# Tokenizer Engineering for Shona F5-TTS

## 1. Purpose

This note explains why a custom Shona tokenizer was needed for F5-TTS, how it
was designed from first principles, what linguistic and engineering knowledge
went into it, and what we can already demonstrate *before* training a TTS model.

The goal is not to claim that the model "understands" Shona in a human sense.
The goal is to give the model a better **text representation** so that it can
learn the mapping from Shona text to Shona speech more efficiently and more
faithfully.

## 2. The Problem From First Principles

### 2.1 The TTS pipeline

At a high level, the TTS pipeline is:

1. Text frontend
   - normalize raw text
   - tokenize text into discrete symbols
   - map symbols to integer IDs
2. Acoustic model
   - consume token IDs together with audio targets
   - learn how text units align with acoustic units such as mel frames or
     spectrogram structure
3. Vocoder
   - convert the predicted acoustic representation into waveform audio

In this pipeline, the tokenizer sits very early, but it influences everything
that comes after it.

### 2.2 Why the tokenizer matters

The acoustic model does not see "words" directly. It sees token sequences.
Therefore, the tokenizer determines:

- what the model treats as a basic text unit
- how long each text sequence becomes
- how often acoustically meaningful patterns are split apart
- how much alignment work the model must do during training

If the tokenization is poorly matched to the language, the model must learn too
many extra things at once. It has to learn both:

- the language-specific sound mapping
- the fact that certain groups of characters should really behave like one unit

That makes training harder, especially in a low-resource or medium-resource
setting.

## 3. Why a Custom Shona Tokenizer Was Needed

### 3.1 The default F5-TTS assumption

F5-TTS is designed to load a token vocabulary from `vocab.txt`. In our setup,
this is the cleanest integration point because we can change the text
representation without changing the downstream acoustic architecture.

However, the default pretrained tokenizer was not built for Shona. It does not
encode Shona orthography in a linguistically natural way.

### 3.2 The mismatch for Shona

Shona has several important orthographic combinations that correspond more
closely to single consonantal or consonant-like sound units than to independent
letter-by-letter pronunciation. Examples include:

- `sv`, `zv`
- `tsv`, `dzv`, `nzv`
- `bh`, `dh`, `mh`, `nh`, `sh`, `vh`, `zh`
- `mb`, `nd`, `ng`, `nj`, `ny`, `nz`
- `bv`, `dy`, `mv`, `pf`, `sw`, `ty`

If a tokenizer splits all of these into isolated characters, then:

- `tsvuku` is treated as `t + s + v + u + k + u`
- `nzvenga` is treated as `n + z + v + e + n + g + a`
- `bvudzi` is treated as `b + v + u + d + z + i`

But this is not the best representation for a Shona speech model. A better
representation is:

- `tsvuku -> [tsv, u, k, u]`
- `nzvenga -> [nzv, e, ng, a]`
- `bvudzi -> [bv, u, dz, i]`

This reduces the burden on the acoustic model because the text units are closer
to the sound structure that the model must align to audio.

## 4. What Problem the Tokenizer Solves

The custom tokenizer is solving three related problems.

### 4.1 Representation problem

It makes the text representation more faithful to Shona orthography by treating
standard multigraphs as atomic tokens.

### 4.2 Alignment problem

It increases the chance that one token corresponds more closely to one stable
acoustic event or articulatory unit. That should make text-to-audio alignment
easier to learn.

### 4.3 Efficiency problem

It shortens sequences compared with raw character tokenization, so the model
needs fewer text steps to represent the same utterance.

Shorter sequences usually mean:

- fewer decoding/encoding positions
- denser learning signal per token
- less fragmentation of language-specific sound patterns

## 5. Linguistic Knowledge We Leveraged

This tokenizer was not designed by guessing frequent character pairs. It was
designed using **Standard Shona orthographic knowledge**.

### 5.1 Core principle

The tokenizer inventory should reflect **standard orthographic units**, not
every character combination that merely appears in text.

### 5.2 Standard multigraph inventory used

The strict default inventory in
`f5_tts/tokenizer/shona_tokenizer.py` includes:

- 3-character clusters:
  - `dzv`, `mbw`, `nzv`, `tsv`
- breathy clusters:
  - `bh`, `ch`, `dh`, `mh`, `nh`, `sh`, `vh`, `zh`
- nasal/prenasalized clusters:
  - `mb`, `nd`, `ng`, `nj`, `ny`, `nz`
- whistled sibilants and affricates:
  - `sv`, `zv`, `ts`, `dz`
- other standard combinations:
  - `bv`, `dy`, `mv`, `pf`, `sw`, `ty`
- apostrophe form:
  - `n'`

### 5.3 Important correction

During review, some combinations were removed because they are not part of the
strict Standard Shona core we wanted the tokenizer to model. Examples include:

- `tsvw`, `dzvw`
- `tsh`, `dzh`
- `gh`, `kh`, `ph`, `rh`, `th`
- `bw`, `dw`, `fw`, `vw`, `yw`

This matters because the tokenizer should not encode non-standard combinations
as if they were official core units of the language.

### 5.4 Strict core plus extensibility

The tokenizer is intentionally strict by default, but it still supports
`extra_tokens` so dialectal, borrowed, or domain-specific forms can be layered
in later if needed.

## 6. Architectural Decisions

### 6.1 Minimal integration point

We chose to change the tokenizer through `vocab.txt` rather than redesign the
whole F5-TTS model. This is important architecturally because:

- the acoustic model can remain unchanged
- the vocoder can remain unchanged
- the text frontend becomes the main adaptation point for Shona

This is a low-risk way to make the model more language-aware.

### 6.2 Orthographic tokenizer, not BPE-first

We did **not** start with a purely statistical tokenizer such as BPE.

Instead, we started with a hand-crafted orthographic tokenizer because:

- the target language has known standard multigraphs
- TTS benefits from linguistically meaningful low-level units
- pronunciation is more important here than generic text compression

This makes the tokenizer easier to justify in a dissertation because the design
is interpretable, not just corpus-driven.

### 6.3 Longest-match scanning

The tokenizer uses greedy maximal-munch scanning:

- it always tries to match the longest valid token first
- this avoids splitting `tsv` into `ts + v`
- it ensures stable, deterministic behavior

This is especially important in a language where smaller tokens are prefixes of
larger orthographic units.

### 6.4 Keep the tokenizer text-side only

The tokenizer changes how text is represented. It does **not**:

- change the mel representation
- change the flow-matching acoustic model design
- change the vocoder architecture

Therefore, the research claim is narrowly scoped and clean:

> better Shona-aware text representation should improve the acoustic model's
> ability to learn the text-to-speech mapping.

## 7. Engineering Decisions in the Implementation

The implementation is in
`f5_tts/tokenizer/shona_tokenizer.py`.

### 7.1 Deterministic vocabulary

The vocabulary is constructed in a deterministic order:

- special tokens first
- space token
- multigraph tokens, sorted by descending length
- single-character tokens
- punctuation

This makes saved vocabularies stable and reproducible.

### 7.2 Explicit normalization

The tokenizer normalizes text by:

- applying Unicode NFC
- lowercasing
- normalizing apostrophes
- removing unsupported symbols
- collapsing repeated spaces

One subtle but important engineering choice is that unsupported Latin letters
are preserved long enough to become visible as OOV/UNK evidence rather than
being silently deleted. This helps corpus auditing.

### 7.3 Trie-based greedy scanning

The Python path builds a trie over valid tokens and scans the text using a
longest-match strategy. This gives readable and correct behavior.

### 7.4 Optional Numba acceleration

For scale, a Numba-accelerated batch path was also implemented. This matters for
large transcript corpora because tokenization becomes part of the data pipeline,
not just a one-off preprocessing step.

### 7.5 Runtime-state refresh

The tokenizer rebuilds its scan structures when loading a vocabulary from file.
This is an important engineering correctness detail because changing the saved
vocabulary should also change the actual scanning behavior.

## 8. Key Design Philosophy

The tokenizer is based on one central idea:

> The basic unit presented to the acoustic model should be closer to the
> language's real orthographic-to-phonetic structure than a raw character stream.

This does not mean every token is a perfect phoneme. It means the tokenizer is
trying to reduce unnecessary mismatch between writing and sound.

## 9. What We Can Demonstrate Before Training

Before training any model, we can already measure whether the tokenizer changes
the text representation in useful ways. We evaluated it on the transcript corpus
in `sna-metadata.csv`.

### 9.1 Corpus context

From `eval/results/metadata_summary.json`:

- utterances analyzed: `15,239`
- unique speakers: `46`
- mean utterance duration: `18.57 s`
- mean transcript length: `24.17` words

### 9.2 Intrinsic tokenizer comparison

From `eval/results/tokenizer_comparison/summary.json`:

- raw character baseline token count: `3,008,999`
- custom Shona tokenizer token count: `2,757,195`
- total reduction: `251,804` tokens
- percentage reduction: `8.37%`

This means the same corpus can be represented with fewer text steps when the
tokenizer respects Shona multigraph structure.

### 9.3 Alignment proxy

Using duration-based frame approximations:

- baseline mean frames per token: `9.27`
- custom tokenizer mean frames per token: `10.11`

This is important because each token now corresponds, on average, to a slightly
larger and more acoustically meaningful segment of speech. That is exactly what
we want for alignment learning.

### 9.4 OOV and UNK behavior

The custom tokenizer's UNK rate was:

- `0.0525%` of tokens
- `733` utterances containing at least one UNK

The most common unsupported characters were:

- `l` (`673` occurrences)
- `x` (`24`)
- `q` (`14`)
- digits from brand names, labels, and mixed-domain text

This is a useful finding. It shows that the strict Standard Shona core covers
the vast majority of the corpus, while the remaining misses are concentrated in
loanwords, names, labels, or non-core orthographic material rather than common
Shona patterns.

### 9.5 Multigraph usage evidence

The most frequent multigraph tokens in the corpus were:

- `dz` (`36,267`)
- `ch` (`35,529`)
- `zv` (`28,194`)
- `mb` (`25,669`)
- `ng` (`17,167`)
- `nd` (`14,302`)

This is evidence that the tokenizer is not modeling rare theoretical units only.
It is capturing patterns that occur heavily in real Shona transcripts.

## 10. Cluster-Level Evidence

From `eval/results/target_clusters/cluster_summary.csv` and
`eval/results/target_clusters/summary.json`, the target clusters are well
represented in the corpus.

Selected examples:

| Cluster | Utterances | Exact token occurrences | Mean token reduction | Mean frame gain |
|---|---:|---:|---:|---:|
| `zv` | 9,215 | 28,194 | 8.82% | 0.85 |
| `pf` | 3,807 | 5,612 | 8.52% | 0.83 |
| `ny` | 3,312 | 4,825 | 8.84% | 0.88 |
| `nzv` | 2,984 | 3,600 | 9.30% | 0.86 |
| `tsv` | 3,135 | 3,614 | 8.91% | 0.90 |

These numbers matter because they show that the tokenizer changes are not
isolated edge cases. They affect thousands of utterances across the corpus.

## 11. Qualitative Evidence

The evaluation outputs also show utterance-level examples where the custom
tokenizer provides a cleaner representation.

Examples from `eval/results/tokenizer_comparison/top_reduction_examples.csv`
show strong reductions in long, cluster-rich utterances:

- `sna_27019`: reduction of `61` tokens (`14.32%`)
- `sna_96930`: reduction of `60` tokens (`16.57%`)
- `sna_21292`: reduction of `54` tokens (`12.92%`)

This happens because words rich in clusters such as `zv`, `dz`, `tsv`, `pf`,
and `ch` are no longer fragmented into individual letters.

## 12. What This Means for Training

Before training, we cannot yet claim improved naturalness or pronunciation in
audio output. That requires TTS experiments and listening tests.

However, we *can* responsibly claim the following:

### 12.1 The model sees a better text representation

The custom tokenizer gives the acoustic model inputs that are more aligned with
Shona orthographic sound structure.

### 12.2 The sequence is shorter

An `8.37%` reduction in token count means fewer text positions to process and a
less fragmented supervision signal.

### 12.3 The alignment problem is easier

Higher frames-per-token suggests each token spans a more meaningful acoustic
segment on average, which should help the model learn text-audio correspondences.

### 12.4 The language-specific burden on the model is reduced

Instead of learning from scratch that `t + s + v` often behaves like a unit,
the model is directly shown `tsv` as a unit.

## 13. Limitations

This tokenizer is intentionally strict, so several limitations remain:

- loanwords and brand names may still generate UNKs
- some dialectal or non-standard forms are not included by default
- intrinsic text-side gains do not automatically prove better synthesized audio

Therefore, the tokenizer evaluation should be presented as:

- strong evidence for a better text representation
- not yet final evidence for better speech output

## 14. Recommended Dissertation Framing

A good dissertation framing is:

1. **Motivation**
   - default tokenization is not language-aware for Shona
2. **Linguistic design**
   - build the inventory from Standard Shona orthography
3. **Engineering design**
   - deterministic vocabulary, normalization, trie scan, optional acceleration
4. **Intrinsic evaluation**
   - show corpus coverage, token reduction, UNK rate, and frames-per-token gains
5. **Downstream hypothesis**
   - this representation should improve alignment and pronunciation learning
6. **Later validation**
   - confirm with TTS training curves, listening tests, and targeted cluster tests

## 15. Files to Cite Internally

- Tokenizer implementation:
  - `f5_tts/tokenizer/shona_tokenizer.py`
- Corpus audit:
  - `eval/results/metadata_summary.json`
- Overall tokenizer comparison:
  - `eval/results/tokenizer_comparison/summary.json`
  - `eval/results/tokenizer_comparison/top_reduction_examples.csv`
  - `eval/results/tokenizer_comparison/unk_examples.csv`
- Target cluster benchmark:
  - `eval/results/target_clusters/summary.json`
  - `eval/results/target_clusters/cluster_summary.csv`
  - `eval/results/target_clusters/cluster_examples.csv`
  - `eval/results/target_clusters/cluster_listening_set.csv`

## 16. Final Summary

From first principles, a custom tokenizer is important because the acoustic
model learns from token sequences, not from raw human-readable text. If those
sequences misrepresent the basic sound-bearing units of Shona, the model must
spend part of its capacity learning around the tokenizer.

Our tokenizer addresses that by encoding Standard Shona multigraphs as atomic
units, reducing sequence fragmentation, preserving core orthographic structure,
and improving alignment plausibility before training even begins. The intrinsic
corpus evidence already shows that this design is meaningful, measurable, and
worth carrying forward into the TTS experiments.

