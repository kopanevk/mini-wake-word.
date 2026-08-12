#!/usr/bin/env python3
"""Compare a blind endpoint re-annotation export with frozen human annotations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile


ROOT = Path(__file__).resolve().parents[1]
EXPORT_COLUMNS = (
    "audit_number",
    "utterance_id",
    "split",
    "transcription",
    "audio_filename",
    "new_keyword_end_sec",
    "status",
    "comment",
)
OLD_COLUMNS = (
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
)
ALLOWED_STATUSES = {"LABELED", "UNCERTAIN", "INVALID"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blind_csv", type=Path, help="alisa_annotation_audit_blind.csv")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "annotation_consistency_audit.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "annotation_audit",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            newline="",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        temporary.replace(path)
        path.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def finite_float(value: str, field: str, utterance_id: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{utterance_id}: {field} is not numeric: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{utterance_id}: {field} is not finite")
    return number


def percentile(values: list[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("percentile requires values and p in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def endpoint_summary(values_ms: list[float]) -> dict[str, float | int]:
    if len(values_ms) != 20:
        raise ValueError(f"criterion requires 20 endpoint deltas, got {len(values_ms)}")
    return {
        "count": len(values_ms),
        "median_ms": statistics.median(values_ms),
        "mean_ms": statistics.fmean(values_ms),
        "p75_ms": percentile(values_ms, 0.75),
        "p90_ms": percentile(values_ms, 0.90),
        "p95_ms": percentile(values_ms, 0.95),
        "max_ms": max(values_ms),
        "count_le_40_ms": sum(value <= 40.0 for value in values_ms),
        "count_le_60_ms": sum(value <= 60.0 for value in values_ms),
        "count_le_100_ms": sum(value <= 100.0 for value in values_ms),
        "count_gt_100_ms": sum(value > 100.0 for value in values_ms),
        "count_gt_150_ms": sum(value > 150.0 for value in values_ms),
    }


def apply_frozen_criterion(
    summary: dict[str, float | int], criterion: dict[str, object]
) -> str:
    ok = (
        float(summary["median_ms"])
        <= float(criterion["median_endpoint_disagreement_ms_max"])
        and float(summary["p90_ms"])
        <= float(criterion["p90_endpoint_disagreement_ms_max"])
        and int(summary["count_gt_150_ms"])
        <= int(criterion["count_endpoint_disagreement_gt_150_ms_max"])
    )
    return str(criterion["ok_verdict"] if ok else criterion["suspect_verdict"])


def load_manifest(root: Path) -> dict[str, object]:
    path = root / "artifacts" / "annotation_audit" / "selection.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != "annotation-consistency-audit-selection-v1":
        raise RuntimeError("unexpected or missing frozen audit selection")
    if manifest.get("selected_counts") != {"TRAIN": 10, "VALIDATION": 10, "total": 20}:
        raise RuntimeError("frozen audit selection counts changed")
    return manifest


def load_old_annotations(root: Path, manifest: dict[str, object]) -> dict[str, dict[str, str]]:
    path = root / str(manifest["source_annotations"])
    if sha256_file(path) != manifest["source_annotations_sha256"]:
        raise RuntimeError("source annotations changed after audit selection was frozen")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != OLD_COLUMNS:
            raise RuntimeError("source annotation columns changed")
        rows = {row["utterance_id"]: row for row in reader}
    if len(rows) != 84:
        raise RuntimeError("source annotation row count changed")
    return rows


def load_blind_export(
    path: Path,
    manifest: dict[str, object],
    old_rows: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    items = manifest["items"]
    expected = {str(item["utterance_id"]): item for item in items}
    imported: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != EXPORT_COLUMNS:
            raise ValueError(f"blind CSV columns must be exactly {list(EXPORT_COLUMNS)}")
        for line_number, row in enumerate(reader, 2):
            utterance_id = row["utterance_id"]
            if utterance_id not in expected:
                raise ValueError(f"line {line_number}: ID is outside frozen blind selection")
            if utterance_id in imported:
                raise ValueError(f"line {line_number}: duplicate ID {utterance_id}")
            item = expected[utterance_id]
            for field in ("split", "transcription", "audio_filename"):
                if row[field] != str(item[field]):
                    raise ValueError(f"line {line_number}: frozen {field} changed for {utterance_id}")
            if int(row["audit_number"]) != int(item["audit_number"]):
                raise ValueError(f"line {line_number}: audit_number changed for {utterance_id}")
            status = row["status"].strip().upper()
            if status not in ALLOWED_STATUSES:
                raise ValueError(f"line {line_number}: unsupported status {status!r}")
            imported[utterance_id] = {**row, "status": status}
    if set(imported) != set(expected):
        missing = sorted(set(expected) - set(imported))
        raise ValueError(f"blind export must contain exactly all 20 selected IDs; missing={missing[:3]}")

    compared: list[dict[str, object]] = []
    for item in items:
        utterance_id = str(item["utterance_id"])
        new = imported[utterance_id]
        old = old_rows[utterance_id]
        if not new["new_keyword_end_sec"].strip():
            raise ValueError(
                f"{utterance_id}: endpoint missing ({new['status']}); all 20 endpoints are required"
            )
        new_end = finite_float(new["new_keyword_end_sec"], "new_keyword_end_sec", utterance_id)
        old_start = finite_float(old["keyword_start_sec"], "old keyword_start_sec", utterance_id)
        old_end = finite_float(old["keyword_end_sec"], "old keyword_end_sec", utterance_id)
        old_duration = finite_float(
            old["keyword_duration_sec"], "old keyword_duration_sec", utterance_id
        )
        audio_duration = finite_float(old["audio_duration_sec"], "audio_duration_sec", utterance_id)
        if not 0.0 <= new_end <= audio_duration:
            raise ValueError(f"{utterance_id}: new endpoint is outside audio bounds")
        new_duration_sanity = new_end - old_start
        compared.append(
            {
                "audit_number": int(item["audit_number"]),
                "utterance_id": utterance_id,
                "split": item["split"],
                "transcription": item["transcription"],
                "status": new["status"],
                "comment": new["comment"],
                "old_keyword_start_sec": old_start,
                "old_keyword_end_sec": old_end,
                "new_keyword_end_sec": new_end,
                "abs_delta_end_ms": 1_000.0 * abs(old_end - new_end),
                "old_keyword_duration_sec": old_duration,
                "new_keyword_duration_sec_sanity": new_duration_sanity,
                "abs_delta_duration_ms_sanity": 1_000.0
                * abs(old_duration - new_duration_sanity),
            }
        )
    return compared


def duration_sanity(rows: list[dict[str, object]]) -> dict[str, float | int]:
    old = [float(row["old_keyword_duration_sec"]) for row in rows]
    new = [float(row["new_keyword_duration_sec_sanity"]) for row in rows]
    deltas = [float(row["abs_delta_duration_ms_sanity"]) for row in rows]
    return {
        "old_duration_mean_sec": statistics.fmean(old),
        "old_duration_median_sec": statistics.median(old),
        "new_derived_duration_mean_sec": statistics.fmean(new),
        "new_derived_duration_median_sec": statistics.median(new),
        "new_derived_duration_min_sec": min(new),
        "new_derived_duration_max_sec": max(new),
        "duration_abs_delta_median_ms": statistics.median(deltas),
        "duration_abs_delta_max_ms": max(deltas),
        "new_derived_duration_nonpositive_count": sum(value <= 0.0 for value in new),
        "new_derived_duration_outside_0_2_to_1_2_sec_count": sum(
            value < 0.2 or value > 1.2 for value in new
        ),
    }


def write_comparison_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            newline="",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        path.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def render_report(result: dict[str, object]) -> str:
    summary = result["endpoint_disagreement_summary"]
    sanity = result["keyword_duration_sanity"]
    criterion = result["criterion_frozen_before_result"]
    rows = result["items"]
    lines = [
        "# Human annotation consistency audit",
        "",
        f"**VERDICT: {result['verdict']}.**",
        "",
        "## Protocol and scope",
        "",
        f"Blind selection was frozen before re-annotation: 10 TRAIN + 10 VALIDATION; selection fingerprint `{result['selection_fingerprint_sha256']}`. Original annotations remained unchanged (SHA-256 `{result['source_annotations_sha256']}`). No model training or inference was performed.",
        "",
        f"Frozen criterion: `{criterion['logic']}`. Percentiles use linear interpolation at `(N−1)×p`.",
        "",
        "## Endpoint disagreement",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| N | {summary['count']} |",
        f"| Median | {summary['median_ms']:.1f} ms |",
        f"| Mean | {summary['mean_ms']:.1f} ms |",
        f"| p75 | {summary['p75_ms']:.1f} ms |",
        f"| p90 | {summary['p90_ms']:.1f} ms |",
        f"| p95 | {summary['p95_ms']:.1f} ms |",
        f"| Max | {summary['max_ms']:.1f} ms |",
        f"| Count ≤ 40 ms | {summary['count_le_40_ms']} / 20 |",
        f"| Count ≤ 60 ms | {summary['count_le_60_ms']} / 20 |",
        f"| Count ≤ 100 ms | {summary['count_le_100_ms']} / 20 |",
        f"| Count > 100 ms | {summary['count_gt_100_ms']} / 20 |",
        f"| Count > 150 ms | {summary['count_gt_150_ms']} / 20 |",
        "",
        "## Per-utterance comparison",
        "",
        "| # | Split | Utterance ID | Status | Old END | New END | abs Δ END | Old duration | New duration sanity | Comment |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        comment = str(row["comment"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['audit_number']} | {row['split']} | `{row['utterance_id']}` | {row['status']} | "
            f"{row['old_keyword_end_sec']:.3f} s | {row['new_keyword_end_sec']:.3f} s | "
            f"{row['abs_delta_end_ms']:.1f} ms | {row['old_keyword_duration_sec']:.3f} s | "
            f"{row['new_keyword_duration_sec_sanity']:.3f} s | {comment} |"
        )
    lines.extend(
        [
            "",
            "## Keyword-duration sanity check",
            "",
            "`New duration sanity = new END − old START`. START was not blindly re-annotated, so this check is derivative, its absolute delta is mathematically the endpoint delta, and it does not enter the verdict.",
            "",
            f"- Old duration mean / median: {sanity['old_duration_mean_sec']:.3f} / {sanity['old_duration_median_sec']:.3f} s.",
            f"- New derived duration mean / median: {sanity['new_derived_duration_mean_sec']:.3f} / {sanity['new_derived_duration_median_sec']:.3f} s.",
            f"- New derived duration range: {sanity['new_derived_duration_min_sec']:.3f}–{sanity['new_derived_duration_max_sec']:.3f} s.",
            f"- Nonpositive derived durations: {sanity['new_derived_duration_nonpositive_count']}; outside 0.2–1.2 s: {sanity['new_derived_duration_outside_0_2_to_1_2_sec_count']}.",
            "",
            "This is a small within-annotator/re-annotation consistency check, not an inter-annotator reliability estimate and not a model evaluation.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_manifest(root)
    old_rows = load_old_annotations(root, manifest)
    compared = load_blind_export(args.blind_csv.resolve(), manifest, old_rows)
    summary = endpoint_summary([float(row["abs_delta_end_ms"]) for row in compared])
    criterion = manifest["criterion_frozen_before_result"]
    verdict = apply_frozen_criterion(summary, criterion)
    result: dict[str, object] = {
        "format_version": "annotation-consistency-audit-result-v1",
        "selection_fingerprint_sha256": manifest["selection_fingerprint_sha256"],
        "source_annotations_sha256": manifest["source_annotations_sha256"],
        "blind_export": str(args.blind_csv.resolve()),
        "blind_export_sha256": sha256_file(args.blind_csv.resolve()),
        "criterion_frozen_before_result": criterion,
        "endpoint_disagreement_summary": summary,
        "keyword_duration_sanity": duration_sanity(compared),
        "status_counts": {
            status: sum(row["status"] == status for row in compared)
            for status in sorted(ALLOWED_STATUSES)
        },
        "items": compared,
        "verdict": verdict,
        "scope": "human annotation comparison only; no model training or inference",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_text(
        args.output_dir / "comparison.json",
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    write_comparison_csv(args.output_dir / "comparison.csv", compared)
    atomic_text(args.report, render_report(result))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"VERDICT={verdict}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
