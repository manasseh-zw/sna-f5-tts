#!/usr/bin/env python3
"""
Stream a metadata CSV and produce a structural transcript report.

This is the first step in the dissertation workflow: understand what is in the
corpus before we compare tokenizer designs.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
import re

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

SENTENCE_RE = re.compile(r"[.!?]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the metadata CSV to inspect.",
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
        "--sample-count",
        type=int,
        default=8,
        help="How many sample rows to keep in the report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/metadata_summary.json"),
        help="Where to save the JSON report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = ShonaTokenizer(use_numba=False)
    fieldnames: list[str] = []
    text_col = args.text_col or ""

    rows = 0
    speakers = Counter()
    genders = Counter()
    missing = Counter()
    invalid_numeric = Counter()

    durations: list[float] = []
    quality_scores: list[float] = []
    char_lengths: list[float] = []
    word_counts: list[float] = []
    sentence_counts: list[float] = []

    character_counter = Counter()
    punctuation_counter = Counter()
    custom_token_counter = Counter()
    multigraph_counter = Counter()
    unsupported_char_counter = Counter()
    unk_examples: list[dict[str, object]] = []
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

            for key, value in row.items():
                if value in (None, ""):
                    missing[key] += 1

            speakers[row.get("speaker_id", "")] += 1
            genders[row.get("gender", "")] += 1

            duration = safe_float(row.get("duration"))
            if duration is not None:
                durations.append(duration)
            elif "duration" in row:
                invalid_numeric["duration"] += 1

            quality = safe_float(row.get("quality_score"))
            if quality is not None:
                quality_scores.append(quality)
            elif "quality_score" in row:
                invalid_numeric["quality_score"] += 1

            char_lengths.append(len(text))
            words = text.split()
            word_counts.append(len(words))
            sentence_counts.append(
                max(1, len([part for part in SENTENCE_RE.split(text) if part.strip()]))
            )

            normalised = tokenizer.normalize(text)
            encoded = tokenizer.encode(normalised, normalize=False)
            tokens = [tokenizer.id_to_token(token_id) for token_id in encoded]

            for ch in normalised:
                character_counter[ch] += 1
                if ch in ",.?!:;\"'":
                    punctuation_counter[ch] += 1
                if ch not in tokenizer._allowed_chars:
                    unsupported_char_counter[ch] += 1

            for token in tokens:
                custom_token_counter[token] += 1
                if token not in {" ", "<unk>", "<pad>", "<bos>", "<eos>"} and len(token) > 1:
                    multigraph_counter[token] += 1

            if len(sample_rows) < args.sample_count:
                sample_rows.append(
                    {
                        "source_id": row.get("source_id"),
                        "speaker_id": row.get("speaker_id"),
                        "gender": row.get("gender"),
                        "duration": duration,
                        "quality_score": quality,
                        "text_preview": truncate_text(text),
                    }
                )

            if "<unk>" in tokens and len(unk_examples) < args.sample_count:
                unk_examples.append(
                    {
                        "source_id": row.get("source_id"),
                        "speaker_id": row.get("speaker_id"),
                        "text_preview": truncate_text(text),
                        "normalised_preview": truncate_text(normalised),
                        "tokens_preview": tokens[:30],
                    }
                )
    finally:
        handle.close()

    non_space_char_counter = Counter(
        {char: count for char, count in character_counter.items() if char.strip()}
    )

    report = {
        "csv_path": str(args.csv_path),
        "rows_analyzed": rows,
        "columns": fieldnames,
        "text_column": text_col,
        "missing_values": dict(missing),
        "invalid_numeric_fields": dict(invalid_numeric),
        "speaker_distribution": {
            "unique_speakers": len(speakers),
            "top_speakers": top_items(speakers, limit=12),
        },
        "gender_distribution": dict(genders),
        "duration_seconds": summarize_numeric(durations),
        "quality_score": summarize_numeric(quality_scores),
        "transcription_shape": {
            "characters": summarize_numeric(char_lengths),
            "words": summarize_numeric(word_counts),
            "sentences": summarize_numeric(sentence_counts),
        },
        "transcription_inventory": {
            "unique_character_count": len(character_counter),
            "unique_characters": sorted(character_counter),
            "top_characters": top_items(non_space_char_counter, limit=30),
            "top_punctuation": top_items(punctuation_counter, limit=12),
            "top_custom_tokens": top_items(custom_token_counter, limit=30),
            "top_multigraph_tokens": top_items(multigraph_counter, limit=20),
            "unsupported_characters": top_items(unsupported_char_counter, limit=20),
        },
        "sample_rows": sample_rows,
        "unk_examples": unk_examples,
    }

    output_path = write_json(report, args.output)

    print(f"CSV: {args.csv_path}")
    print(f"Rows analyzed: {rows:,}")
    print(f"Text column: {text_col}")
    print(f"Columns: {', '.join(fieldnames)}")
    print(
        "Duration (s): "
        f"mean={report['duration_seconds']['mean']:.2f}, "
        f"median={report['duration_seconds']['median']:.2f}, "
        f"p95={report['duration_seconds']['p95']:.2f}"
    )
    print(
        "Transcript length (words): "
        f"mean={report['transcription_shape']['words']['mean']:.2f}, "
        f"median={report['transcription_shape']['words']['median']:.2f}, "
        f"p95={report['transcription_shape']['words']['p95']:.2f}"
    )
    print(
        "Unique speakers: "
        f"{report['speaker_distribution']['unique_speakers']} "
        f"| genders={report['gender_distribution']}"
    )
    print(
        "Top multigraph tokens: "
        + ", ".join(
            f"{item['item']}={item['count']}"
            for item in report["transcription_inventory"]["top_multigraph_tokens"][:10]
        )
    )
    print(f"Saved report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
