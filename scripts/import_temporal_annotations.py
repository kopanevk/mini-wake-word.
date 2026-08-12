#!/usr/bin/env python3
"""Validate an exported Phase 1E CSV and create reproducible reports."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import math
from pathlib import Path
import statistics
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temporal_annotation_common import (  # noqa: E402
    AnnotationSample,
    load_annotation_samples,
    load_frozen_fa_negative_ids,
    load_frozen_test_positive_ids,
)


CSV_COLUMNS = [
    "utterance_id",
    "split",
    "transcription",
    "audio_filename",
    "audio_duration_sec",
    "keyword_start_sec",
    "keyword_end_sec",
    "keyword_duration_sec",
    "status",
    "comment",
]
STATUSES = ("UNREVIEWED", "LABELED", "UNCERTAIN", "INVALID")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="alisa_temporal_annotations.csv exported by the UI")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--require-complete-labeled",
        action="store_true",
        help="require exactly all 84 rows with status LABELED",
    )
    return parser.parse_args()


def optional_float(value: str, field: str, utterance_id: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"{utterance_id}: {field} is not numeric: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{utterance_id}: {field} must be finite")
    return number


def validate_row(row: dict[str, str], sample: AnnotationSample) -> dict[str, str]:
    utterance_id = sample.utterance_id
    if row["split"] != sample.split:
        raise ValueError(f"{utterance_id}: split {row['split']!r} != {sample.split!r}")
    if row["transcription"] != sample.transcription:
        raise ValueError(f"{utterance_id}: transcription differs from frozen metadata")
    if row["audio_filename"] != sample.audio_filename:
        raise ValueError(f"{utterance_id}: audio_filename differs from annotation manifest")
    audio_duration = optional_float(row["audio_duration_sec"], "audio_duration_sec", utterance_id)
    if audio_duration is None or abs(audio_duration - sample.audio_duration_sec) > 1e-6:
        raise ValueError(
            f"{utterance_id}: audio_duration_sec {row['audio_duration_sec']!r} "
            f"!= {sample.audio_duration_sec:.6f}"
        )
    status = row["status"].strip().upper()
    if status not in STATUSES:
        raise ValueError(f"{utterance_id}: unsupported status {row['status']!r}")

    start = optional_float(row["keyword_start_sec"], "keyword_start_sec", utterance_id)
    end = optional_float(row["keyword_end_sec"], "keyword_end_sec", utterance_id)
    supplied_duration = optional_float(row["keyword_duration_sec"], "keyword_duration_sec", utterance_id)
    if (start is None) != (end is None):
        raise ValueError(f"{utterance_id}: START and END must both be present or both be blank")
    if start is not None and end is not None:
        if not (0.0 <= start < end <= sample.audio_duration_sec):
            raise ValueError(
                f"{utterance_id}: requires 0 <= start < end <= {sample.audio_duration_sec:.6f}"
            )
        calculated_duration = end - start
        if supplied_duration is not None and abs(supplied_duration - calculated_duration) > 1e-5:
            raise ValueError(
                f"{utterance_id}: keyword_duration_sec differs from END - START "
                f"({supplied_duration} != {calculated_duration})"
            )
    else:
        calculated_duration = None
        if supplied_duration is not None:
            raise ValueError(f"{utterance_id}: keyword_duration_sec present without START/END")
    if status in {"LABELED", "UNCERTAIN"} and calculated_duration is None:
        raise ValueError(f"{utterance_id}: {status} requires valid START and END")

    return {
        "utterance_id": utterance_id,
        "split": sample.split,
        "transcription": sample.transcription,
        "audio_filename": sample.audio_filename,
        "audio_duration_sec": f"{sample.audio_duration_sec:.6f}",
        "keyword_start_sec": "" if start is None else f"{start:.6f}",
        "keyword_end_sec": "" if end is None else f"{end:.6f}",
        "keyword_duration_sec": "" if calculated_duration is None else f"{calculated_duration:.6f}",
        "status": status,
        "comment": row["comment"],
    }


def blank_row(sample: AnnotationSample) -> dict[str, str]:
    return {
        "utterance_id": sample.utterance_id,
        "split": sample.split,
        "transcription": sample.transcription,
        "audio_filename": sample.audio_filename,
        "audio_duration_sec": f"{sample.audio_duration_sec:.6f}",
        "keyword_start_sec": "",
        "keyword_end_sec": "",
        "keyword_duration_sec": "",
        "status": "UNREVIEWED",
        "comment": "",
    }


def read_and_validate(
    csv_path: Path,
    samples: list[AnnotationSample],
    excluded_test_ids: set[str],
    excluded_fa_ids: set[str] | None = None,
) -> tuple[list[dict[str, str]], set[str]]:
    excluded_fa_ids = excluded_fa_ids or set()
    expected = {sample.utterance_id: sample for sample in samples}
    imported: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(f"CSV columns must be exactly {CSV_COLUMNS}; got {reader.fieldnames}")
        for line_number, row in enumerate(reader, 2):
            utterance_id = row["utterance_id"].strip()
            if utterance_id in excluded_test_ids:
                raise ValueError(f"line {line_number}: final TEST ID is forbidden: {utterance_id}")
            if utterance_id in excluded_fa_ids:
                raise ValueError(f"line {line_number}: FA HOLDOUT ID is forbidden: {utterance_id}")
            if utterance_id not in expected:
                raise ValueError(f"line {line_number}: ID is not a frozen TRAIN/VALIDATION positive: {utterance_id}")
            if utterance_id in imported:
                raise ValueError(f"line {line_number}: duplicate utterance_id: {utterance_id}")
            imported[utterance_id] = validate_row(row, expected[utterance_id])

    missing_rows = set(expected) - set(imported)
    validated = [imported.get(sample.utterance_id, blank_row(sample)) for sample in samples]
    if set(imported) & excluded_test_ids:
        raise AssertionError("validated annotations intersect final TEST IDs")
    if set(imported) & excluded_fa_ids:
        raise AssertionError("validated annotations intersect FA HOLDOUT IDs")
    return validated, missing_rows


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def duration_stats(rows: list[dict[str, str]]) -> dict[str, float | int | None]:
    values = [
        float(row["keyword_duration_sec"])
        for row in rows
        if row["status"] in {"LABELED", "UNCERTAIN"} and row["keyword_duration_sec"]
    ]
    if not values:
        return {"n": 0, "mean": None, "median": None, "p5": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p5": percentile(values, 0.05),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def histogram_counts(rows: list[dict[str, str]]) -> tuple[list[str], dict[str, list[int]]]:
    edges = [0.2 + 0.1 * index for index in range(11)]
    labels = ["<0.2"] + [f"{edges[index]:.1f}–{edges[index + 1]:.1f}" for index in range(10)] + [">1.2"]
    counts = {"TRAIN": [0] * len(labels), "VALIDATION": [0] * len(labels)}
    for row in rows:
        if row["status"] not in {"LABELED", "UNCERTAIN"} or not row["keyword_duration_sec"]:
            continue
        value = float(row["keyword_duration_sec"])
        if value < 0.2:
            index = 0
        elif value > 1.2:
            index = len(labels) - 1
        else:
            index = min(10, int((value - 0.2) // 0.1) + 1)
        counts[row["split"]][index] += 1
    return labels, counts


def histogram_svg(rows: list[dict[str, str]]) -> str:
    labels, counts = histogram_counts(rows)
    width, height = 860, 360
    left, right, top, bottom = 52, 18, 30, 78
    plot_width, plot_height = width - left - right, height - top - bottom
    maximum = max([1] + counts["TRAIN"] + counts["VALIDATION"])
    group_width = plot_width / len(labels)
    bar_width = max(3.0, group_width * 0.32)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font:12px system-ui,sans-serif;fill:#344054}.title{font-weight:700;font-size:15px}.axis{stroke:#98a2b3;stroke-width:1}.train{fill:#2457d6}.validation{fill:#e6852f}</style>',
        '<text class="title" x="52" y="20">Keyword duration histogram (LABELED + UNCERTAIN)</text>',
        f'<line class="axis" x1="{left}" y1="{top + plot_height}" x2="{width-right}" y2="{top + plot_height}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>',
    ]
    for tick in range(5):
        value = maximum * tick / 4
        y = top + plot_height - plot_height * tick / 4
        elements.append(f'<text x="{left-7}" y="{y+4:.1f}" text-anchor="end">{value:.1f}</text>')
    for index, label in enumerate(labels):
        center = left + group_width * (index + 0.5)
        for offset, split, css in [(-bar_width, "TRAIN", "train"), (0, "VALIDATION", "validation")]:
            count = counts[split][index]
            bar_height = plot_height * count / maximum
            elements.append(
                f'<rect class="{css}" x="{center+offset:.1f}" y="{top+plot_height-bar_height:.1f}" '
                f'width="{bar_width:.1f}" height="{bar_height:.1f}"><title>{html.escape(split)}: {count}</title></rect>'
            )
        elements.append(
            f'<text x="{center:.1f}" y="{top+plot_height+17}" text-anchor="end" '
            f'transform="rotate(-40 {center:.1f} {top+plot_height+17})">{html.escape(label)}</text>'
        )
    elements.extend(
        [
            '<rect class="train" x="625" y="10" width="12" height="12"/><text x="642" y="20">TRAIN</text>',
            '<rect class="validation" x="710" y="10" width="12" height="12"/><text x="727" y="20">VALIDATION</text>',
            '</svg>',
        ]
    )
    return "\n".join(elements) + "\n"


def fmt_stat(value: float | int | None) -> str:
    return "—" if value is None else (str(value) if isinstance(value, int) else f"{value:.6f}")


def report_markdown(
    rows: list[dict[str, str]],
    missing_rows: set[str],
    input_path: Path,
) -> str:
    by_split = {split: [row for row in rows if row["split"] == split] for split in ("TRAIN", "VALIDATION")}
    suspicious = [
        row for row in rows
        if row["keyword_duration_sec"]
        and (float(row["keyword_duration_sec"]) < 0.2 or float(row["keyword_duration_sec"]) > 1.2)
    ]
    lines = [
        "# Phase 1E human temporal annotation report",
        "",
        f"Imported at: `{datetime.now(timezone.utc).isoformat()}`  ",
        f"Input CSV: `{input_path}`  ",
        f"Input SHA-256: `{hashlib.sha256(input_path.read_bytes()).hexdigest()}`",
        "",
        "This report validates human timestamps only. It does not generate frame targets or training labels.",
        "",
        "## Status summary",
        "",
        "| Split | Total | LABELED | UNCERTAIN | INVALID | UNREVIEWED | Missing CSV rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, split_rows in by_split.items():
        status_counts = Counter(row["status"] for row in split_rows)
        split_ids = {row["utterance_id"] for row in split_rows}
        lines.append(
            f"| {split} | {len(split_rows)} | {status_counts['LABELED']} | "
            f"{status_counts['UNCERTAIN']} | {status_counts['INVALID']} | "
            f"{status_counts['UNREVIEWED']} | {len(split_ids & missing_rows)} |"
        )
    missing_annotations = [row for row in rows if row["status"] == "UNREVIEWED"]
    lines.extend(
        [
            "",
            f"Missing annotations (UNREVIEWED, including absent CSV rows): **{len(missing_annotations)} / 84**.",
            "",
            "## Keyword duration statistics",
            "",
            "Statistics include valid `LABELED` and `UNCERTAIN` rows; `INVALID` and `UNREVIEWED` are excluded.",
            "",
            "| Split | N | Mean | Median | p5 | p95 | Min | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split, split_rows in by_split.items():
        stats = duration_stats(split_rows)
        lines.append(
            f"| {split} | {stats['n']} | {fmt_stat(stats['mean'])} | {fmt_stat(stats['median'])} | "
            f"{fmt_stat(stats['p5'])} | {fmt_stat(stats['p95'])} | {fmt_stat(stats['min'])} | "
            f"{fmt_stat(stats['max'])} |"
        )
    lines.extend(
        [
            "",
            "![Keyword duration histogram](figures/temporal_keyword_duration_histogram.svg)",
            "",
            "## Sanity warnings",
            "",
            "Durations below 0.2 s or above 1.2 s are reported but never corrected automatically.",
            "",
        ]
    )
    if suspicious:
        lines.extend(["| ID | Split | Duration, s | Status |", "|---|---|---:|---|"])
        for row in suspicious:
            lines.append(
                f"| `{row['utterance_id']}` | {row['split']} | {row['keyword_duration_sec']} | {row['status']} |"
            )
    else:
        lines.append("No suspicious keyword durations.")
    if missing_annotations:
        lines.extend(["", "## Missing annotation IDs", ""])
        lines.extend(f"- `{row['utterance_id']}` ({row['split']})" for row in missing_annotations)
    lines.extend(
        [
            "",
            "## Split-integrity result",
            "",
            "The imported IDs are a subset of the frozen TRAIN/VALIDATION positives and have zero intersection with the frozen final positive test and FA-holdout IDs. The FA manifest was read only as an ID-exclusion guard; no FA audio or metadata was loaded. The confusable manifest was not read.",
            "",
        ]
    )
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    temporary.replace(path)


def write_validated_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    csv_path = args.csv_path.resolve()
    samples = load_annotation_samples(root)
    excluded_test_ids = load_frozen_test_positive_ids(root)
    excluded_fa_ids = load_frozen_fa_negative_ids(root)
    annotation_ids = {sample.utterance_id for sample in samples}
    overlap = annotation_ids & excluded_test_ids
    if overlap:
        raise RuntimeError(f"annotation inventory intersects final TEST IDs: {sorted(overlap)[:3]}")
    fa_overlap = annotation_ids & excluded_fa_ids
    if fa_overlap:
        raise RuntimeError(f"annotation inventory intersects FA HOLDOUT IDs: {sorted(fa_overlap)[:3]}")

    rows, missing_rows = read_and_validate(csv_path, samples, excluded_test_ids, excluded_fa_ids)
    if args.require_complete_labeled:
        non_labeled = [row for row in rows if row["status"] != "LABELED"]
        if missing_rows or non_labeled:
            examples = [row["utterance_id"] for row in non_labeled[:5]]
            raise ValueError(
                "strict import requires all 84 CSV rows with status LABELED: "
                f"missing_rows={len(missing_rows)}, non_labeled={len(non_labeled)} {examples}"
            )
    report_dir = root / "reports"
    output_csv = report_dir / "alisa_temporal_annotations.csv"
    report_path = report_dir / "temporal_annotation.md"
    histogram_path = report_dir / "figures" / "temporal_keyword_duration_histogram.svg"
    write_validated_csv(output_csv, rows)
    atomic_write_text(histogram_path, histogram_svg(rows))
    atomic_write_text(report_path, report_markdown(rows, missing_rows, csv_path))

    status_counts = Counter(row["status"] for row in rows)
    print(f"Validated {len(rows)} frozen TRAIN/VALIDATION annotation rows")
    print(" ".join(f"{status}={status_counts[status]}" for status in STATUSES))
    print(f"Missing CSV rows={len(missing_rows)}")
    print(f"Wrote {output_csv}")
    print(f"Wrote {report_path}")
    print(f"Wrote {histogram_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
