#!/usr/bin/env python3
"""
scripts/build_shona_vocab.py
────────────────────────────
End-to-end pipeline for building a Shona tokenizer vocabulary for F5-TTS.

Steps
-----
1.  Instantiate ShonaTokenizer with the hand-crafted digraph table.
2.  Analyse the training corpus and print a coverage report.
3.  (Optional) Train SentencePiece BPE on the corpus and merge new subword
    tokens into the vocabulary.
4.  Save vocab.txt in the dataset directory — ready for use in training.

Usage
-----
    # Minimal — just analyse + dump digraph vocab
    python scripts/build_shona_vocab.py \\
        --metadata data/shona/metadata.csv \\
        --output_dir data/shona

    # Full — analyse + BPE extension
    python scripts/build_shona_vocab.py \\
        --metadata data/shona/metadata.csv \\
        --output_dir data/shona \\
        --bpe \\
        --bpe_vocab_size 512 \\
        --bpe_model_type bpe

    # Verify an existing vocab.txt
    python scripts/build_shona_vocab.py \\
        --metadata data/shona/metadata.csv \\
        --load_vocab data/shona/vocab.txt
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Make the project root importable regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sna_f5_tts.tokenizer import ShonaTokenizer
from sna_f5_tts.tokenizer.vocab_builder import VocabBuilder
from sna_f5_tts.utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build / audit a Shona vocabulary for F5-TTS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--metadata", type=str, required=True,
        help="Path to metadata CSV (pipe-delimited, columns: audio_file|text|duration)",
    )
    parser.add_argument(
        "--text_col", type=str, default="text",
        help="Name of the text column in the metadata CSV",
    )
    parser.add_argument(
        "--delimiter", type=str, default="|",
        help="CSV delimiter used by the metadata file, e.g. '|' or ','",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/shona",
        help="Directory where vocab.txt and reports will be saved",
    )
    parser.add_argument(
        "--load_vocab", type=str, default=None,
        help="Path to an existing vocab.txt to load instead of building from scratch",
    )
    # BPE options
    parser.add_argument(
        "--bpe", action="store_true",
        help="Extend vocabulary with SentencePiece BPE subwords",
    )
    parser.add_argument(
        "--bpe_vocab_size", type=int, default=512,
        help="Target vocab size for BPE model (base digraph tokens + BPE tokens)",
    )
    parser.add_argument(
        "--bpe_model_type", type=str, default="bpe",
        choices=["bpe", "unigram"],
        help="SentencePiece model type",
    )
    # Misc
    parser.add_argument(
        "--max_rows", type=int, default=None,
        help="Analyse only the first N rows of the metadata CSV (for quick testing)",
    )
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Initialise tokenizer ───────────────────────────────────
    if args.load_vocab:
        logger.info("Loading existing vocab from: %s", args.load_vocab)
        tok = ShonaTokenizer.from_vocab_file(args.load_vocab)
    else:
        tok = ShonaTokenizer()

    logger.info("Tokenizer: %r", tok)

    # ── Step 2: Corpus coverage analysis ──────────────────────────────
    logger.info("Analysing corpus: %s", args.metadata)
    vb = VocabBuilder(tok)
    stats = vb.analyse_corpus(
        metadata_path=args.metadata,
        text_col=args.text_col,
        delimiter=args.delimiter,
        max_rows=args.max_rows,
    )
    vb.print_report(stats)
    vb.save_report(stats, output_dir / "vocab_coverage_report.json")

    # ── Step 3: BPE extension (optional) ──────────────────────────────
    if args.bpe:
        logger.info("BPE extension requested.")
        corpus_txt = output_dir / "corpus.txt"
        vb.extract_corpus_text(
            metadata_path=args.metadata,
            output_txt=corpus_txt,
            text_col=args.text_col,
            delimiter=args.delimiter,
        )
        new_tokens = vb.extend_with_bpe(
            corpus_txt=corpus_txt,
            vocab_size=args.bpe_vocab_size,
            model_type=args.bpe_model_type,
            output_dir=output_dir / "bpe_artifacts",
        )
        logger.info("BPE added %d new tokens.", len(new_tokens))
        if new_tokens:
            logger.info("Sample new tokens: %s", new_tokens[:20])

    # ── Step 4: Save vocab.txt ─────────────────────────────────────────
    vocab_path = output_dir / "vocab.txt"
    tok.save_vocab(vocab_path)

    # ── Summary ────────────────────────────────────────────────────────
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║          Shona Vocab Build Complete                  ║")
    logger.info("╠══════════════════════════════════════════════════════╣")
    logger.info("║  Vocab size    : %-35d ║", tok.vocab_size)
    logger.info("║  Utterances    : %-35d ║", stats["n_utterances"])
    logger.info("║  UNK rate      : %-34.4f%% ║", stats["unk_rate"] * 100)
    logger.info("║  vocab.txt     : %-35s ║", str(vocab_path))
    logger.info("╚══════════════════════════════════════════════════════╝")
    logger.info("")
    logger.info("Next step — add to your training config:")
    logger.info("  model:")
    logger.info("    vocab_path: %s", str(vocab_path))


if __name__ == "__main__":
    main()
