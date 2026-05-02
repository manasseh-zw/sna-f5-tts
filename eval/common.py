"""
Shared helpers for transcript- and tokenizer-evaluation scripts.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

COMMON_TEXT_COLUMNS = (
    "transcription",
    "text",
    "transcript",
    "sentence",
    "utterance",
)


def sniff_csv_dialect(path: str | Path, sample_bytes: int = 8192) -> csv.Dialect:
    """Best-effort CSV dialect detection with a safe comma fallback."""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(sample_bytes)
    try:
        return csv.Sniffer().sniff(sample)
    except csv.Error:
        return csv.excel


def open_metadata_reader(path: str | Path) -> tuple[object, csv.DictReader]:
    """Open a CSV file and return a live handle plus DictReader."""
    path = Path(path)
    handle = path.open("r", encoding="utf-8", newline="")
    dialect = sniff_csv_dialect(path)
    return handle, csv.DictReader(handle, dialect=dialect)


def infer_text_column(
    fieldnames: Iterable[str] | None,
    preferred: Optional[str] = None,
) -> str:
    """Resolve the transcript column from common schema names."""
    names = list(fieldnames or [])
    if preferred:
        if preferred not in names:
            raise ValueError(
                f"Requested text column '{preferred}' was not found. "
                f"Available columns: {names}"
            )
        return preferred

    for candidate in COMMON_TEXT_COLUMNS:
        if candidate in names:
            return candidate

    raise ValueError(
        "Could not infer the transcript column automatically. "
        f"Available columns: {names}"
    )


def safe_float(value: object) -> Optional[float]:
    """Convert a value to float, returning None on blank or invalid input."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percentile(values: list[float], q: float) -> Optional[float]:
    """Simple linear-interpolated percentile for sorted numeric values."""
    if not values:
        return None
    if q <= 0:
        return values[0]
    if q >= 1:
        return values[-1]

    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_numeric(values: list[float]) -> dict[str, float | int | None]:
    """Return a compact summary suitable for JSON reports."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "p95": None,
        }

    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": median(ordered),
        "p95": percentile(ordered, 0.95),
    }


def top_items(counter, limit: int = 20) -> list[dict[str, object]]:
    """Convert a Counter into a JSON-friendly top-k list."""
    return [{"item": item, "count": count} for item, count in counter.most_common(limit)]


def truncate_text(text: str, limit: int = 180) -> str:
    """Clamp long strings for human-readable previews."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def write_json(data: dict, path: str | Path) -> Path:
    """Write a report dictionary to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

