#!/usr/bin/env python3
"""
Build a dissertation-focused benchmark for key Shona orthographic clusters.

The script scans a metadata CSV, finds utterances containing target clusters
under the custom Shona tokenizer, and produces:

- per-cluster frequency and coverage summaries
- per-cluster token-length and frames-per-token comparisons
- a qualitative example set for write-ups
- a targeted listening-set CSV for later TTS evaluation
- simple plots for dissertation figures
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.common import (  # noqa: E402
    infer_text_column,
    open_metadata_reader,
    safe_float,
    summarize_numeric,
    truncate_text,
    write_json,
)
from sna_f5_tts.tokenizer import ShonaTokenizer  # noqa: E402

TARGET_CLUSTERS = ("sv", "zv", "tsv", "dzv", "nzv", "pf", "ty", "dy", "bv", "mv", "ny")


class CharacterBaselineTokenizer:
    """A simple character-level baseline using the same normalization."""

    def __init__(self, normalizer: ShonaTokenizer) -> None:
        self.normalizer = normalizer

    def tokenize(self, text: str) -> tuple[str, list[str]]:
        normalised = self.normalizer.normalize(text)
        return normalised, list(normalised)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the metadata CSV.")
    parser.add_argument(
        "--text-col",
        type=str,
        default=None,
        help="Transcript column name. Defaults to auto-detection.",
    )
    parser.add_argument(
        "--clusters",
        nargs="+",
        default=list(TARGET_CLUSTERS),
        help="Target clusters to analyze.",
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
        "--examples-per-cluster",
        type=int,
        default=5,
        help="How many qualitative examples to keep per cluster.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results/target_clusters"),
        help="Directory where reports, CSVs, and plots will be saved.",
    )
    return parser.parse_args()


def approx_frames(duration_s: float, sample_rate: int, hop_length: int) -> float:
    return duration_s * sample_rate / hop_length


def write_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def maybe_render_plots(summary_rows: list[dict[str, object]], output_dir: Path) -> list[str]:
    """Render simple dissertation-friendly bar charts when matplotlib exists."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    clusters = [row["cluster"] for row in summary_rows]
    exact_occ = [row["exact_token_occurrences"] for row in summary_rows]
    utt_counts = [row["utterance_count"] for row in summary_rows]
    reduction_pct = [
        row["mean_token_reduction_pct"] if row["mean_token_reduction_pct"] is not None else 0.0
        for row in summary_rows
    ]
    frame_gain = [
        row["mean_frames_per_token_gain"] if row["mean_frames_per_token_gain"] is not None else 0.0
        for row in summary_rows
    ]

    saved_paths: list[str] = []

    def save_bar(values: list[float], ylabel: str, title: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(clusters, values, color="#1f77b4")
        ax.set_xlabel("Cluster")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        saved_paths.append(str(out_path))

    save_bar(
        exact_occ,
        "Token occurrences",
        "Target Cluster Frequency in the Shona Corpus",
        "cluster_token_occurrences.png",
    )
    save_bar(
        utt_counts,
        "Utterance count",
        "Utterance Coverage for Target Shona Clusters",
        "cluster_utterance_coverage.png",
    )
    save_bar(
        reduction_pct,
        "Mean token reduction (%)",
        "Token-Length Reduction for Utterances Containing Each Cluster",
        "cluster_token_reduction_pct.png",
    )
    save_bar(
        frame_gain,
        "Mean frames-per-token gain",
        "Alignment Proxy Gain for Utterances Containing Each Cluster",
        "cluster_frames_per_token_gain.png",
    )

    return saved_paths


def main() -> int:
    args = parse_args()
    tokenizer = ShonaTokenizer(use_numba=False)
    char_baseline = CharacterBaselineTokenizer(tokenizer)
    clusters = tuple(dict.fromkeys(args.clusters))

    cluster_stats = {
        cluster: {
            "utterance_count": 0,
            "exact_token_occurrences": 0,
            "raw_substring_occurrences": 0,
            "theoretical_token_savings": 0,
            "unk_tokens": 0,
            "char_lengths": [],
            "custom_lengths": [],
            "token_reduction_pct": [],
            "char_frames_per_token": [],
            "custom_frames_per_token": [],
            "examples": [],
        }
        for cluster in clusters
    }

    rows_analyzed = 0
    unsupported_char_counter = defaultdict(int)
    handle, reader = open_metadata_reader(args.csv_path)
    try:
        fieldnames = reader.fieldnames or []
        text_col = infer_text_column(fieldnames, args.text_col)

        for row in reader:
            if args.limit is not None and rows_analyzed >= args.limit:
                break

            rows_analyzed += 1
            text = (row.get(text_col) or "").strip()
            duration = safe_float(row.get("duration"))

            normalised, char_tokens = char_baseline.tokenize(text)
            custom_ids = tokenizer.encode(normalised, normalize=False)
            custom_tokens = [tokenizer.id_to_token(token_id) for token_id in custom_ids]
            char_len = len(char_tokens)
            custom_len = len(custom_tokens)
            token_reduction = char_len - custom_len
            reduction_pct = (token_reduction / char_len) * 100 if char_len else 0.0
            unk_count = sum(1 for token in custom_tokens if token == "<unk>")
            word_count = len(normalised.split())

            for ch in normalised:
                if ch not in tokenizer._allowed_chars:
                    unsupported_char_counter[ch] += 1

            frames = None
            if duration and duration > 0:
                frames = approx_frames(duration, args.sample_rate, args.hop_length)

            for cluster in clusters:
                exact_occurrences = custom_tokens.count(cluster)
                if exact_occurrences == 0:
                    continue

                raw_occurrences = normalised.count(cluster)
                state = cluster_stats[cluster]
                state["utterance_count"] += 1
                state["exact_token_occurrences"] += exact_occurrences
                state["raw_substring_occurrences"] += raw_occurrences
                state["theoretical_token_savings"] += exact_occurrences * (len(cluster) - 1)
                state["unk_tokens"] += unk_count
                state["char_lengths"].append(char_len)
                state["custom_lengths"].append(custom_len)
                state["token_reduction_pct"].append(reduction_pct)
                if frames is not None:
                    if char_len:
                        state["char_frames_per_token"].append(frames / char_len)
                    if custom_len:
                        state["custom_frames_per_token"].append(frames / custom_len)

                state["examples"].append(
                    {
                        "cluster": cluster,
                        "source_id": row.get("source_id"),
                        "speaker_id": row.get("speaker_id"),
                        "gender": row.get("gender"),
                        "file_name": row.get("file_name"),
                        "duration": duration,
                        "quality_score": row.get("quality_score"),
                        "word_count": word_count,
                        "exact_token_occurrences": exact_occurrences,
                        "raw_substring_occurrences": raw_occurrences,
                        "token_reduction": token_reduction,
                        "token_reduction_pct": round(reduction_pct, 2),
                        "unk_count": unk_count,
                        "text": text,
                        "normalised_text": normalised,
                        "char_tokens_preview": " ".join(char_tokens[:40]),
                        "custom_tokens_preview": " ".join(custom_tokens[:40]),
                        "text_preview": truncate_text(text),
                    }
                )
    finally:
        handle.close()

    summary_rows: list[dict[str, object]] = []
    qualitative_rows: list[dict[str, object]] = []
    listening_rows: list[dict[str, object]] = []

    for cluster in clusters:
        state = cluster_stats[cluster]
        char_summary = summarize_numeric(state["char_lengths"])
        custom_summary = summarize_numeric(state["custom_lengths"])
        reduction_summary = summarize_numeric(state["token_reduction_pct"])
        char_frame_summary = summarize_numeric(state["char_frames_per_token"])
        custom_frame_summary = summarize_numeric(state["custom_frames_per_token"])
        frame_gain = None
        if (
            custom_frame_summary["mean"] is not None
            and char_frame_summary["mean"] is not None
        ):
            frame_gain = custom_frame_summary["mean"] - char_frame_summary["mean"]

        summary_rows.append(
            {
                "cluster": cluster,
                "utterance_count": state["utterance_count"],
                "exact_token_occurrences": state["exact_token_occurrences"],
                "raw_substring_occurrences": state["raw_substring_occurrences"],
                "theoretical_token_savings": state["theoretical_token_savings"],
                "unk_tokens": state["unk_tokens"],
                "mean_char_tokens": char_summary["mean"],
                "mean_custom_tokens": custom_summary["mean"],
                "mean_token_reduction_pct": reduction_summary["mean"],
                "median_token_reduction_pct": reduction_summary["median"],
                "mean_char_frames_per_token": char_frame_summary["mean"],
                "mean_custom_frames_per_token": custom_frame_summary["mean"],
                "mean_frames_per_token_gain": frame_gain,
            }
        )

        ranked_examples = sorted(
            state["examples"],
            key=lambda row: (
                row["unk_count"] == 0,
                row["exact_token_occurrences"],
                row["token_reduction"],
                -abs(row["word_count"] - 18),
            ),
            reverse=True,
        )
        selected_examples = ranked_examples[: args.examples_per_cluster]
        qualitative_rows.extend(selected_examples)
        listening_rows.extend(
            {
                "cluster": example["cluster"],
                "source_id": example["source_id"],
                "speaker_id": example["speaker_id"],
                "gender": example["gender"],
                "file_name": example["file_name"],
                "duration": example["duration"],
                "quality_score": example["quality_score"],
                "text": example["text"],
                "normalised_text": example["normalised_text"],
                "exact_token_occurrences": example["exact_token_occurrences"],
                "unk_count": example["unk_count"],
            }
            for example in selected_examples
        )

    summary_rows.sort(key=lambda row: row["cluster"])
    qualitative_rows.sort(
        key=lambda row: (row["cluster"], -row["exact_token_occurrences"], -row["token_reduction"])
    )
    listening_rows.sort(key=lambda row: (row["cluster"], row["source_id"]))

    plot_paths = maybe_render_plots(summary_rows, args.output_dir / "plots")
    report = {
        "csv_path": str(args.csv_path),
        "rows_analyzed": rows_analyzed,
        "text_column": text_col,
        "clusters": list(clusters),
        "unsupported_characters": [
            {"item": item, "count": count}
            for item, count in sorted(
                unsupported_char_counter.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:20]
        ],
        "cluster_summary": summary_rows,
        "plot_paths": plot_paths,
        "notes": [
            "Cluster presence is measured by exact token matches under the custom Shona tokenizer.",
            "Raw substring counts are included as a reference and may exceed token counts for nested strings such as 'zv' inside 'nzv'.",
            "Frames-per-token is an alignment proxy derived from duration, sample rate, and hop length.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = write_json(report, args.output_dir / "summary.json")
    write_rows_csv(args.output_dir / "cluster_summary.csv", summary_rows)
    write_rows_csv(args.output_dir / "cluster_examples.csv", qualitative_rows)
    write_rows_csv(args.output_dir / "cluster_listening_set.csv", listening_rows)

    print(f"CSV: {args.csv_path}")
    print(f"Rows analyzed: {rows_analyzed:,}")
    print(f"Text column: {text_col}")
    for row in summary_rows:
        mean_reduction = row["mean_token_reduction_pct"]
        frame_gain = row["mean_frames_per_token_gain"]
        line = (
            f"{row['cluster']}: "
            f"utterances={row['utterance_count']:,}, "
            f"occurrences={row['exact_token_occurrences']:,}, "
            f"mean_reduction={mean_reduction:.2f}%"
            if mean_reduction is not None
            else f"{row['cluster']}: "
            f"utterances={row['utterance_count']:,}, "
            f"occurrences={row['exact_token_occurrences']:,}, "
            "mean_reduction=n/a"
        )
        if frame_gain is not None:
            line += f", frame_gain={frame_gain:.2f}"
        print(line)
    print(f"Saved report: {summary_json}")
    if plot_paths:
        print(f"Saved plots: {len(plot_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
