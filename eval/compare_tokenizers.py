#!/usr/bin/env python3
"""
Compare a raw character baseline against the custom Shona tokenizer.

This is the intrinsic tokenizer benchmark for the dissertation. It does not
claim end-to-end speech quality on its own, but it quantifies the text-side
representation changes that should help TTS alignment and pronunciation.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.common import (  # noqa: E402
    infer_text_column,
    open_metadata_reader,
    safe_float,
    summarize_numeric,
    top_items,
    truncate_text,
    write_json,
)
from sna_f5_tts.tokenizer import ShonaTokenizer  # noqa: E402


class CharacterBaselineTokenizer:
    """A simple character-level baseline using the same normalization."""

    def __init__(self, normalizer: ShonaTokenizer) -> None:
        self.normalizer = normalizer

    def tokenize(self, text: str) -> tuple[str, list[str]]:
        normalised = self.normalizer.normalize(text)
        return normalised, list(normalised)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the metadata CSV to evaluate.",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default=None,
        help="Transcript column name. Defaults to auto-detection.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for quick dry-runs.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="Sample rate used for TTS feature extraction.",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=256,
        help="Hop length used for mel/frame extraction.",
    )
    parser.add_argument(
        "--example-count",
        type=int,
        default=12,
        help="How many examples to store for qualitative review.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results/tokenizer_comparison"),
        help="Directory where reports and example CSVs will be saved.",
    )
    return parser.parse_args()


def approx_frames(duration_s: float, sample_rate: int, hop_length: int) -> float:
    return duration_s * sample_rate / hop_length


def write_example_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def main() -> int:
    args = parse_args()
    tokenizer = ShonaTokenizer(use_numba=False)
    char_baseline = CharacterBaselineTokenizer(tokenizer)

    rows = 0
    total_chars = 0
    total_custom = 0
    total_unk = 0
    total_multigraph_tokens = 0
    utterances_with_unk = 0
    unsupported_char_counter = Counter()

    char_lengths: list[float] = []
    custom_lengths: list[float] = []
    reduction_abs: list[float] = []
    reduction_pct: list[float] = []
    char_tokens_per_second: list[float] = []
    custom_tokens_per_second: list[float] = []
    char_frames_per_token: list[float] = []
    custom_frames_per_token: list[float] = []

    char_token_counter = Counter()
    custom_token_counter = Counter()
    multigraph_counter = Counter()

    top_reduction_rows: list[dict[str, object]] = []
    unk_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []

    handle, reader = open_metadata_reader(args.csv_path)
    try:
        fieldnames = reader.fieldnames or []
        text_col = infer_text_column(fieldnames, args.text_col)

        for row in reader:
            if args.limit is not None and rows >= args.limit:
                break

            rows += 1
            text = (row.get(text_col) or "").strip()
            duration = safe_float(row.get("duration"))

            normalised, char_tokens = char_baseline.tokenize(text)
            custom_ids = tokenizer.encode(normalised, normalize=False)
            custom_tokens = [tokenizer.id_to_token(token_id) for token_id in custom_ids]

            char_len = len(char_tokens)
            custom_len = len(custom_tokens)
            unk_count = sum(1 for token in custom_tokens if token == "<unk>")
            token_gain = char_len - custom_len
            token_gain_pct = (token_gain / char_len) if char_len else 0.0

            total_chars += char_len
            total_custom += custom_len
            total_unk += unk_count
            if unk_count:
                utterances_with_unk += 1

            char_lengths.append(char_len)
            custom_lengths.append(custom_len)
            reduction_abs.append(token_gain)
            reduction_pct.append(token_gain_pct)

            for char in normalised:
                if char not in tokenizer._allowed_chars:
                    unsupported_char_counter[char] += 1

            for token in char_tokens:
                char_token_counter[token] += 1
            for token in custom_tokens:
                custom_token_counter[token] += 1
                if token not in {" ", "<unk>", "<pad>", "<bos>", "<eos>"} and len(token) > 1:
                    multigraph_counter[token] += 1
                    total_multigraph_tokens += 1

            if duration and duration > 0:
                frames = approx_frames(duration, args.sample_rate, args.hop_length)
                char_tokens_per_second.append(char_len / duration)
                custom_tokens_per_second.append(custom_len / duration)
                if char_len:
                    char_frames_per_token.append(frames / char_len)
                if custom_len:
                    custom_frames_per_token.append(frames / custom_len)

            preview = {
                "source_id": row.get("source_id"),
                "speaker_id": row.get("speaker_id"),
                "duration": duration,
                "token_reduction": token_gain,
                "token_reduction_pct": round(token_gain_pct * 100, 2),
                "unk_count": unk_count,
                "text_preview": truncate_text(text),
                "normalised_preview": truncate_text(normalised),
                "char_tokens_preview": " ".join(char_tokens[:30]),
                "custom_tokens_preview": " ".join(custom_tokens[:30]),
            }

            if len(sample_rows) < args.example_count:
                sample_rows.append(preview)
            if unk_count and len(unk_rows) < args.example_count:
                unk_rows.append(preview)
            top_reduction_rows.append(preview)
    finally:
        handle.close()

    top_reduction_rows.sort(
        key=lambda row: (
            row["token_reduction"],
            row["token_reduction_pct"],
        ),
        reverse=True,
    )
    top_reduction_rows = top_reduction_rows[: args.example_count]

    reduction_summary = summarize_numeric(reduction_abs)
    reduction_pct_summary = summarize_numeric(reduction_pct)
    char_frames_summary = summarize_numeric(char_frames_per_token)
    custom_frames_summary = summarize_numeric(custom_frames_per_token)

    report = {
        "csv_path": str(args.csv_path),
        "rows_analyzed": rows,
        "text_column": text_col,
        "baseline": {
            "name": "character_baseline",
            "total_tokens": total_chars,
            "tokens_per_utterance": summarize_numeric(char_lengths),
            "tokens_per_second": summarize_numeric(char_tokens_per_second),
            "frames_per_token": char_frames_summary,
            "top_tokens": top_items(char_token_counter, limit=30),
        },
        "custom": {
            "name": "shona_orthographic_tokenizer",
            "total_tokens": total_custom,
            "tokens_per_utterance": summarize_numeric(custom_lengths),
            "tokens_per_second": summarize_numeric(custom_tokens_per_second),
            "frames_per_token": custom_frames_summary,
            "unk_tokens": total_unk,
            "unk_rate": (total_unk / total_custom) if total_custom else 0.0,
            "utterances_with_unk": utterances_with_unk,
            "utterance_unk_rate": (utterances_with_unk / rows) if rows else 0.0,
            "multigraph_token_share": (
                total_multigraph_tokens / total_custom if total_custom else 0.0
            ),
            "top_tokens": top_items(custom_token_counter, limit=30),
            "top_multigraph_tokens": top_items(multigraph_counter, limit=20),
        },
        "delta": {
            "total_token_reduction": total_chars - total_custom,
            "token_reduction_pct": (
                (total_chars - total_custom) / total_chars if total_chars else 0.0
            ),
            "per_utterance_token_reduction": reduction_summary,
            "per_utterance_token_reduction_pct": reduction_pct_summary,
            "median_token_reduction_pct": median(reduction_pct) if reduction_pct else None,
            "frames_per_token_gain": (
                custom_frames_summary["mean"] - char_frames_summary["mean"]
                if custom_frames_summary["mean"] is not None
                and char_frames_summary["mean"] is not None
                else None
            ),
        },
        "unsupported_characters": top_items(unsupported_char_counter, limit=20),
        "sample_rows": sample_rows,
        "top_reduction_examples": top_reduction_rows,
        "unk_examples": unk_rows,
        "notes": [
            "Character baseline uses the same text normalization as the custom tokenizer.",
            "This benchmark is intrinsic: it measures representation changes, not audio quality.",
            "Frames-per-token is an alignment proxy derived from duration, sample rate, and hop length.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json(report, args.output_dir / "summary.json")
    write_example_csv(args.output_dir / "top_reduction_examples.csv", top_reduction_rows)
    write_example_csv(args.output_dir / "unk_examples.csv", unk_rows)
    write_example_csv(args.output_dir / "sample_rows.csv", sample_rows)

    print(f"CSV: {args.csv_path}")
    print(f"Rows analyzed: {rows:,}")
    print(f"Text column: {text_col}")
    print(
        "Token totals: "
        f"char={total_chars:,} | custom={total_custom:,} | "
        f"reduction={(total_chars - total_custom):,} "
        f"({report['delta']['token_reduction_pct'] * 100:.2f}%)"
    )
    print(
        "Avg tokens/utterance: "
        f"char={report['baseline']['tokens_per_utterance']['mean']:.2f} | "
        f"custom={report['custom']['tokens_per_utterance']['mean']:.2f}"
    )
    print(
        "Avg frames/token: "
        f"char={report['baseline']['frames_per_token']['mean']:.2f} | "
        f"custom={report['custom']['frames_per_token']['mean']:.2f}"
    )
    print(
        "Custom UNK rate: "
        f"{report['custom']['unk_rate'] * 100:.4f}% "
        f"| utterances with UNK={utterances_with_unk:,}"
    )
    print(
        "Top multigraph tokens: "
        + ", ".join(
            f"{item['item']}={item['count']}"
            for item in report["custom"]["top_multigraph_tokens"][:10]
        )
    )
    print(f"Saved report: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
