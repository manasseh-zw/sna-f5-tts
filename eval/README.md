# Eval Workflow

This folder holds transcript-side evaluation scripts for the Shona tokenizer.

## Why this exists

Before running expensive TTS ablations, we want a reproducible way to answer:

- What does the metadata CSV actually look like?
- How clean is the transcript inventory?
- How often does the custom tokenizer emit `<unk>`?
- How much shorter are sequences with orthographic multigraph tokens than with
  a raw character baseline?
- Do we get a better frames-per-token alignment proxy for F5-TTS?

These are intrinsic text-side benchmarks. They do not replace listening tests,
but they give strong evidence for why the tokenizer design should help.

## Scripts

### `analyze_metadata.py`

Structural CSV and transcript audit.

Outputs:

- schema and column names
- row count
- speaker and gender distribution
- duration and quality-score summaries
- transcript length summaries
- character inventory
- top custom tokens and multigraph tokens
- unsupported-character examples

Example:

```bash
uv run python3 eval/analyze_metadata.py sna-metadata.csv
```

### `compare_tokenizers.py`

Intrinsic tokenizer comparison:

- baseline: raw character tokenization using the same normalization
- custom: `ShonaTokenizer`

Outputs:

- total token count before vs after
- average tokens per utterance
- tokens per second
- approximate frames per token
- `<unk>` rate
- multigraph-token usage
- top token-reduction examples

Example:

```bash
uv run python3 eval/compare_tokenizers.py sna-metadata.csv
```

### `analyze_target_clusters.py`

Targeted benchmark for dissertation-critical Shona clusters such as `sv`, `zv`,
`tsv`, `nzv`, `pf`, `ty`, `dy`, `bv`, `mv`, and `ny`.

Outputs:

- per-cluster frequency and utterance coverage
- per-cluster token-reduction summaries
- per-cluster frames-per-token alignment proxies
- qualitative example CSVs
- a targeted listening-set CSV for later synthesis evaluation
- dissertation-ready PNG bar charts

Example:

```bash
uv run python3 eval/analyze_target_clusters.py sna-metadata.csv
```

## Default report locations

- `eval/results/metadata_summary.json`
- `eval/results/tokenizer_comparison/summary.json`
- `eval/results/tokenizer_comparison/top_reduction_examples.csv`
- `eval/results/tokenizer_comparison/unk_examples.csv`
- `eval/results/target_clusters/summary.json`
- `eval/results/target_clusters/cluster_summary.csv`
- `eval/results/target_clusters/cluster_examples.csv`
- `eval/results/target_clusters/cluster_listening_set.csv`
- `eval/results/target_clusters/plots/*.png`

## Dissertation angle

The cleanest way to present these results is:

1. Corpus audit: show the dataset structure and transcript inventory.
2. Intrinsic tokenizer benchmark: compare raw characters vs custom Shona tokens.
3. Downstream TTS ablation: compare training behavior and pronunciation quality.

The intrinsic benchmark supports claims about representation efficiency and
alignment plausibility. The downstream ablation supports claims about audible
pronunciation and synthesis quality.
