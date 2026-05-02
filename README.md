# Shona F5-TTS

Fine-tuning [F5-TTS](https://github.com/SWivid/F5-TTS) for Shona (chiShona) speech synthesis. This repo implements a two-phase training pipeline, a custom Shona tokenizer, and production-ready inference tooling — all built around ~78 hours of Shona speech data.

## Approach

F5-TTS is a non-autoregressive, flow-matching TTS model that works at the character level. It takes text tokens and a reference audio clip, then generates natural speech that clones the reference speaker's voice. Our pipeline adapts it for Shona through two stages:

```
┌─────────────────────────────────────────────────────────────────┐
│  Pretrained F5-TTS v1 Base (English + Chinese, 1.25M steps)    │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                    Phase 1: Shona Base
                    ───────────────────
                    • Multi-speaker, ~78 h Shona data
                    • Full fine-tune (no LoRA)
                    • Custom Shona tokenizer vocab
                    • Learns Shona phonetics + prosody
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Shona Base Model                            │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                    Phase 2: Single Speaker
                    ────────────────────────
                    • Isolate one speaker's data
                    • LoRA fine-tune on top of Phase 1
                    • Learns speaker identity + timbre
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│               Speaker-Specific Shona TTS Model                 │
└─────────────────────────────────────────────────────────────────┘
```

**Phase 1 — Shona Base** uses the full multi-speaker dataset with a full parameter fine-tune to teach the model Shona phonology, intonation, and the relationship between Shona text and speech. The custom Shona tokenizer ensures every digraph and trigraph (like `sv`, `mh`, `tsv`) maps to a single token, giving the model clean text–audio alignment from step one.

**Phase 2 — Single Speaker** takes the Shona Base checkpoint and applies LoRA fine-tuning on a specific speaker's data. This is cheaper, faster, and gives the model a consistent voice identity while preserving the Shona pronunciation learned in Phase 1.

## Shona Tokenizer

F5-TTS uses a character-level text encoder where each token maps to a row in a learned embedding table. The pretrained vocab contains ~2,800 Chinese pinyin tokens that are useless for Shona and waste model capacity.

We built a **linguistically-grounded Shona tokenizer** (~80 tokens) that maps each Standard Shona orthographic phoneme to a single token:

| Category           | Tokens                                  | Examples                     |
| ------------------ | --------------------------------------- | ---------------------------- |
| Whistled sibilants | `sv` `zv` `tsv` `dzv`                   | _svika_, _zvino_, _tsvuku_   |
| Breathy consonants | `bh` `ch` `dh` `mh` `nh` `sh` `vh` `zh` | _bhodhoro_, _mhuri_, _nhasi_ |
| Prenasalised       | `mb` `nd` `ng` `nj` `ny` `nz`           | _mbwa_, _ndaenda_, _nguva_   |
| Apostrophe digraph | `n'`                                    | _n'anga_, _n'ombe_           |
| Affricates         | `ts` `dz`                               | _tsamba_, _dzimba_           |
| Other combinations | `bv` `dy` `mv` `pf` `sw` `ty`           | _bvuma_, _pfungwa_           |

**How it works:**

1. **Text normalisation** — Unicode NFC, lowercase, apostrophe normalisation
2. **Greedy maximal-munch scan** — a trie-based scanner that always emits the longest matching token at each position
3. **Token → ID mapping** — direct lookup into the vocab table

```python
from sna_f5_tts.tokenizer import ShonaTokenizer

tok = ShonaTokenizer()
tok.encode("mhuri yangu")
# Tokens: ['mh', 'u', 'r', 'i', ' ', 'y', 'a', 'n', 'g', 'u']

tok.encode("n'anga")
# Tokens: ["n'", 'a', 'ng', 'a']  — apostrophe digraph + prenasalised 'ng'

tok.encode("tsvuku")
# Tokens: ['tsv', 'u', 'k', 'u']  — trigraph correctly captured
```

The tokenizer also ships with an **optional Numba JIT kernel** that compiles the scan loop to native code for ~40× speed-up on large batches, and a **SentencePiece BPE extension** that can learn common Shona morpheme patterns (e.g. `musha`, `vana`) from the training corpus without ever splitting the hand-crafted digraph tokens.

### Build a Shona vocab

```bash
# Analyse corpus coverage and generate vocab.txt
python scripts/build_shona_vocab.py \
    --metadata data/shona/metadata.csv \
    --output_dir data/shona

# With BPE extension (optional)
python scripts/build_shona_vocab.py \
    --metadata data/shona/metadata.csv \
    --output_dir data/shona \
    --bpe --bpe_vocab_size 512
```

## Project Structure

```
sna-f5-tts/
├── sna_f5_tts/                        # Core Python package
│   ├── model.py                       # F5TTS model wrapper, LoRA injection, checkpoint loading
│   ├── trainer.py                     # Training loop: EMA, frame-based batching, flow-matching loss
│   ├── utils.py                       # Audio processing, Shona text normalisation
│   ├── prep.py                        # Dataset preparation (CSV → Arrow + duration.json)
│   └── tokenizer/
│       ├── shona_tokenizer.py         # ShonaTokenizer: trie scanner, Numba kernel, vocab I/O
│       └── vocab_builder.py           # Corpus analysis, OOV reporting, SentencePiece BPE extension
│
├── scripts/
│   ├── train.py                       # Local training entry-point (YAML config driven)
│   ├── inference.py                   # Inference engine: single, batch, long-form generation
│   ├── build_shona_vocab.py           # CLI: corpus analysis → vocab.txt
│   ├── run_f5_shona_base.py           # Modal launcher: Phase 1 multi-speaker training
│   ├── run_f5_single_speaker.py       # Modal launcher: Phase 2 single-speaker LoRA
│   ├── inference_f5_single_speaker.py # Modal inference for single-speaker models
│   ├── local_infer_hf_f5.py           # Quick local inference from HuggingFace checkpoint
│   └── upload_f5_tts_to_hf.py         # Upload trained model to HuggingFace Hub
│
├── eval/                              # Evaluation scripts (metadata analysis, tokenizer comparison)
│
├── configs/
│   ├── finetune_single_gpu.yaml       # Full fine-tune config (RTX 3090/4090)
│   ├── finetune_multi_gpu.yaml        # Multi-GPU config
│   ├── finetune_lora.yaml             # LoRA fine-tune config (12 GB VRAM)
│   └── inference.yaml                 # Inference config
│
├── modal_f5_job.py                    # Modal job orchestration
├── modal_f5_infer.py                  # Modal inference wrapper
├── modal_f5_benchmark.py              # Modal benchmark runner
└── requirements.txt
```

## Installation

```bash
# Clone
git clone https://github.com/manasseh-zw/sna-f5-tts.git
cd sna-f5-tts

# Create environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Install F5-TTS from source (required dependency)
git clone https://github.com/SWivid/F5-TTS.git
cd F5-TTS && pip install -e . && cd ..
```

## Training

### Phase 1 — Shona Base (multi-speaker)

Locally with a single GPU:

```bash
python scripts/train.py --config configs/finetune_single_gpu.yaml
```

On Modal (recommended for long runs):

```bash
modal run scripts/run_f5_shona_base.py::train \
    --dataset-subdir wav_normalised \
    --metadata-filename metadata_normalized.csv \
    --run-name shona_base_v1 \
    --epochs 3
```

### Phase 2 — Single Speaker (LoRA)

```bash
modal run scripts/run_f5_single_speaker.py::train \
    --speaker-id 1 \
    --speaker-gender Female \
    --base-model-run shona_base_v1 \
    --run-name speaker1_v1 \
    --epochs 30
```

### Key Training Config Options

| Parameter            | Default          | Notes                                                              |
| -------------------- | ---------------- | ------------------------------------------------------------------ |
| `learning_rate`      | `1e-5`           | Start conservative; increase to `7.5e-5` if loss plateaus          |
| `batch_size_per_gpu` | `1600`           | Frame count. `1600` ≈ 17s max sample. Increase for longer clips    |
| `use_ema`            | `true`           | EMA weights sound better. Disable for very short runs (<10k steps) |
| `use_lora`           | `false` / `true` | `false` for Phase 1, `true` for Phase 2                            |
| `mixed_precision`    | `fp16`           | Use `bf16` on Ampere+ GPUs                                         |

## Inference

### Local

```bash
python scripts/inference.py \
    --text "Mhoro, makadii henyu?" \
    --ref_audio reference.wav \
    --output outputs/generated.wav
```

### Long-form generation

The inference engine automatically chunks long text at sentence boundaries and stitches the audio with short pause bridges to avoid artifacts:

```python
from scripts.inference import F5Inference

engine = F5Inference(
    checkpoint_path="ckpts/f5_tts/model_last.pt",
    vocab_path="data/shona/vocab.txt",
)

engine.generate_long(
    text="Ndiri kuenda kumusika. Ndinoda kutenga michero nemiriwo.",
    ref_audio_path="reference.wav",
    output_path="outputs/long_output.wav",
)
```

## Model Architecture

The model is F5-TTS v1 Base — a Diffusion Transformer (DiT) trained with a flow-matching objective:

| Component            | Value                                      |
| -------------------- | ------------------------------------------ |
| Backbone             | DiT (22 layers, 1024 dim, 16 heads)        |
| Text encoder         | Character embedding (512 dim)              |
| Audio representation | 100-bin mel spectrogram (24 kHz, hop 256)  |
| Vocoder              | Vocos                                      |
| Training objective   | Flow-matching (MSE on velocity prediction) |
| Total parameters     | ~335M                                      |

## References

- [F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching](https://arxiv.org/abs/2410.06885)
- [F5-TTS GitHub](https://github.com/SWivid/F5-TTS)

## License

This repository contains training and inference wrappers. The F5-TTS model weights are subject to the [F5-TTS license](https://github.com/SWivid/F5-TTS/blob/main/LICENSE).
