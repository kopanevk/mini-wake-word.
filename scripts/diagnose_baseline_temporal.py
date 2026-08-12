#!/usr/bin/env python3
"""Diagnose temporal scores of the existing Phase 1C checkpoints on VALIDATION only."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.evaluation import (  # noqa: E402
    PostprocessConfig,
    binary_roc_auc,
    infer_records,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.training import (  # noqa: E402
    TrainingConfig,
    assert_frozen_phase1c_inputs,
    cache_audio_for_ids,
    load_feature_examples,
    load_frozen_frontend,
    load_metadata,
    load_phase1c_ids,
    make_validation_loader,
    write_json,
)


SEEDS = (17, 29, 43)
FRAME_THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)
FROZEN_BASELINE_MODEL_SHA256 = "c6b89bccd12438e08e4c2582892acef263ddfae2ab7a4755a1c41b037daa8bb1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sigmoid(values: np.ndarray) -> np.ndarray:
    logits = np.asarray(values, dtype=np.float64)
    probabilities = np.empty_like(logits)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponent = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponent / (1.0 + exponent)
    return probabilities


def distribution_summary(values: list[float]) -> dict[str, float | int]:
    samples = np.asarray(values, dtype=np.float64)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("distribution must be finite and non-empty")
    return {
        "count": int(samples.size),
        "mean": float(samples.mean()),
        "sample_std": float(samples.std(ddof=1)) if samples.size > 1 else 0.0,
        "minimum": float(samples.min()),
        "p05": float(np.quantile(samples, 0.05)),
        "p25": float(np.quantile(samples, 0.25)),
        "median": float(np.quantile(samples, 0.50)),
        "p75": float(np.quantile(samples, 0.75)),
        "p95": float(np.quantile(samples, 0.95)),
        "maximum": float(samples.max()),
    }


def atomic_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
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


def diagnostic_row(record: object, transcription: str, seed: int) -> dict[str, object]:
    logits = np.asarray(record.temporal_logits, dtype=np.float64)
    probabilities = stable_sigmoid(logits)
    sorted_probabilities = np.sort(probabilities)[::-1]
    top3 = sorted_probabilities[: min(3, sorted_probabilities.size)]
    top5 = sorted_probabilities[: min(5, sorted_probabilities.size)]
    row: dict[str, object] = {
        "seed": seed,
        "utterance_id": record.utterance_id,
        "label": record.label,
        "class_name": "positive" if record.label == 1 else "negative",
        "transcription": transcription,
        "duration_seconds": record.duration_seconds,
        "output_frames": int(logits.size),
        "clip_pooled_logit": record.pooled_logit,
        "max_frame_logit": float(logits.max()),
        "max_frame_probability": float(probabilities.max()),
        "mean_frame_probability": float(probabilities.mean()),
        "top3_mean_probability": float(top3.mean()),
        "top5_mean_probability": float(top5.mean()),
        "top3_frame_probabilities": json.dumps(top3.tolist(), separators=(",", ":")),
        "top5_frame_probabilities": json.dumps(top5.tolist(), separators=(",", ":")),
    }
    for threshold in FRAME_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")
        row[f"frames_ge_{suffix}"] = int(np.count_nonzero(probabilities >= threshold))
    return row


def class_metric_summary(rows: list[dict[str, object]], metric: str) -> dict[str, object]:
    positives = [float(row[metric]) for row in rows if row["label"] == 1]
    negatives = [float(row[metric]) for row in rows if row["label"] == 0]
    labels = [int(row["label"]) for row in rows]
    scores = [float(row[metric]) for row in rows]
    positive_summary = distribution_summary(positives)
    negative_summary = distribution_summary(negatives)
    return {
        "positive": positive_summary,
        "negative": negative_summary,
        "positive_minus_negative_mean": positive_summary["mean"] - negative_summary["mean"],
        "positive_minus_negative_median": positive_summary["median"] - negative_summary["median"],
        "roc_auc": binary_roc_auc(labels, scores),
    }


def polyline_points(values: list[float], x_min: float, x_max: float, box: tuple[float, float, float, float]) -> str:
    left, top, width, height = box
    samples = np.sort(np.asarray(values, dtype=np.float64))
    denominator = max(x_max - x_min, 1e-12)
    points = []
    for index, value in enumerate(samples, 1):
        x = left + (float(value) - x_min) / denominator * width
        y = top + (1.0 - index / samples.size) * height
        points.append(f"{x:.2f},{y:.2f}")
    return " ".join(points)


def write_distribution_svg(rows_by_seed: dict[int, list[dict[str, object]]], destination: Path) -> None:
    width, height = 1_240, 1_030
    panel_width, panel_height = 530, 250
    x_origins = (90, 700)
    y_origins = (120, 425, 730)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        '<text x="70" y="42" font-family="sans-serif" font-size="24" fill="#17241c">Current Phase 1C validation score distributions</text>',
        '<text x="70" y="72" font-family="sans-serif" font-size="14" fill="#48574d">ECDF: positive (orange, N=19) vs negative (green, N=925); raw frame probabilities, no alignment</text>',
    ]
    metrics = (("clip_pooled_logit", "clip pooled logit"), ("max_frame_probability", "maximum frame probability"))
    for row_index, seed in enumerate(SEEDS):
        rows = rows_by_seed[seed]
        for column_index, (metric, label) in enumerate(metrics):
            left, top = x_origins[column_index], y_origins[row_index]
            positives = [float(row[metric]) for row in rows if row["label"] == 1]
            negatives = [float(row[metric]) for row in rows if row["label"] == 0]
            all_values = positives + negatives
            x_min, x_max = min(all_values), max(all_values)
            if metric == "max_frame_probability":
                padding = max((1.0 - x_min) * 0.03, 1e-6)
                x_min = max(0.0, x_min - padding)
                x_max = 1.0
            else:
                padding = max((x_max - x_min) * 0.03, 1e-6)
                x_min -= padding
                x_max += padding
            box = (left, top, panel_width, panel_height)
            elements.extend(
                [
                    f'<text x="{left}" y="{top - 24}" font-family="sans-serif" font-size="17" fill="#17241c">seed {seed}: {html.escape(label)}</text>',
                    f'<rect x="{left}" y="{top}" width="{panel_width}" height="{panel_height}" fill="#ffffff" stroke="#aeb8b1"/>',
                    f'<line x1="{left}" y1="{top + panel_height / 2}" x2="{left + panel_width}" y2="{top + panel_height / 2}" stroke="#e1e6e2"/>',
                    f'<text x="{left - 12}" y="{top + 5}" text-anchor="end" font-family="sans-serif" font-size="12">1.0</text>',
                    f'<text x="{left - 12}" y="{top + panel_height / 2 + 5}" text-anchor="end" font-family="sans-serif" font-size="12">0.5</text>',
                    f'<text x="{left - 12}" y="{top + panel_height + 5}" text-anchor="end" font-family="sans-serif" font-size="12">0.0</text>',
                    f'<text x="{left}" y="{top + panel_height + 20}" font-family="sans-serif" font-size="12">{x_min:.4g}</text>',
                    f'<text x="{left + panel_width}" y="{top + panel_height + 20}" text-anchor="end" font-family="sans-serif" font-size="12">{x_max:.4g}</text>',
                    f'<polyline points="{polyline_points(negatives, x_min, x_max, box)}" fill="none" stroke="#187454" stroke-width="2"/>',
                    f'<polyline points="{polyline_points(positives, x_min, x_max, box)}" fill="none" stroke="#d16b38" stroke-width="3"/>',
                ]
            )
    elements.append('</svg>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(elements) + "\n", encoding="utf-8")


def write_positive_trace_svg(
    utterance_id: str,
    transcription: str,
    duration_seconds: float,
    traces: dict[int, np.ndarray],
    destination: Path,
) -> None:
    width, height = 1_100, 420
    left, right, top, bottom = 75, 30, 100, 55
    plot_width, plot_height = width - left - right, height - top - bottom
    maximum_frames = max(trace.size for trace in traces.values())
    maximum_time = 0.025 + max(0, maximum_frames - 1) * 0.020
    colors = {17: "#2468a2", 29: "#d16b38", 43: "#187454"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        f'<text x="{left}" y="28" font-family="sans-serif" font-size="18" fill="#17241c">{html.escape(transcription[:125])}</text>',
        f'<text x="{left}" y="53" font-family="sans-serif" font-size="13" fill="#48574d">{html.escape(utterance_id)} · duration {duration_seconds:.3f} s · raw sigmoid frame scores · no target alignment</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#ffffff" stroke="#aeb8b1"/>',
    ]
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + (1.0 - fraction) * plot_height
        elements.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e1e6e2"/>')
        elements.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{fraction:.2f}</text>')
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + fraction * plot_width
        elements.append(f'<text x="{x:.2f}" y="{top + plot_height + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{maximum_time * fraction:.2f}</text>')
    for legend_index, seed in enumerate(SEEDS):
        trace = traces[seed]
        points = []
        for index, probability in enumerate(trace):
            time_seconds = 0.025 + index * 0.020
            x = left + time_seconds / maximum_time * plot_width
            y = top + (1.0 - float(probability)) * plot_height
            points.append(f"{x:.2f},{y:.2f}")
        elements.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[seed]}" stroke-width="1.6" opacity="0.9"/>')
        legend_x = left + legend_index * 115
        elements.append(f'<line x1="{legend_x}" y1="76" x2="{legend_x + 24}" y2="76" stroke="{colors[seed]}" stroke-width="3"/>')
        elements.append(f'<text x="{legend_x + 30}" y="81" font-family="sans-serif" font-size="13">seed {seed}</text>')
    elements.extend(
        [
            f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="13">causal score availability time (s)</text>',
            f'<text x="18" y="{top + plot_height / 2}" transform="rotate(-90 18 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="13">frame probability</text>',
            '</svg>',
        ]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(elements) + "\n", encoding="utf-8")


def main() -> None:
    frozen_hashes = assert_frozen_phase1c_inputs(ROOT)
    model_path = ROOT / "src" / "miniwakeword" / "models" / "baseline.py"
    if sha256_file(model_path) != FROZEN_BASELINE_MODEL_SHA256:
        raise RuntimeError("frozen Phase 1C model architecture changed")
    _, validation_ids = load_phase1c_ids(ROOT)
    metadata = load_metadata(ROOT)
    cached_paths = cache_audio_for_ids(
        validation_ids,
        metadata,
        ROOT / "cache" / "frontend_audio",
        allow_download=False,
        progress=lambda message: print(message, flush=True),
    )
    frontend = load_frozen_frontend(ROOT)
    validation_examples = load_feature_examples(
        validation_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    training_config = TrainingConfig()
    validation_loader = make_validation_loader(validation_examples, training_config)
    postprocess = PostprocessConfig()
    rows_by_seed: dict[int, list[dict[str, object]]] = {}
    traces_by_id: dict[str, dict[int, np.ndarray]] = {}
    checkpoint_hashes = {}
    summaries = {}
    output_root = ROOT / "artifacts" / "pooling_ablation"
    metrics_root = output_root / "metrics" / "current_temporal_diagnosis"
    figures_root = output_root / "figures"

    for seed in SEEDS:
        checkpoint_path = ROOT / "artifacts" / "baseline" / "checkpoints" / f"seed_{seed}.pt"
        checkpoint_hashes[str(checkpoint_path.relative_to(ROOT))] = sha256_file(checkpoint_path)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload["seed"] != seed or payload["model_config"] != BaselineConfig().as_dict():
            raise RuntimeError(f"unexpected checkpoint configuration for seed {seed}")
        if payload["frozen_input_sha256"] != frozen_hashes:
            raise RuntimeError(f"checkpoint seed {seed} does not match frozen Phase 1C inputs")
        model = CausalKWSBaseline(BaselineConfig(**payload["model_config"]))
        model.load_state_dict(payload["model_state_dict"])
        records = infer_records(
            model,
            validation_loader,
            tau=float(payload["training_config"]["tau"]),
            postprocess=postprocess,
            device=torch.device("cpu"),
        )
        rows = [
            diagnostic_row(record, str(metadata[record.utterance_id]["transcription"]), seed)
            for record in records
        ]
        rows_by_seed[seed] = rows
        fieldnames = list(rows[0])
        atomic_csv(metrics_root / f"seed_{seed}_utterances.csv", rows, fieldnames)
        summaries[str(seed)] = {
            "clip_pooled_logit": class_metric_summary(rows, "clip_pooled_logit"),
            "max_frame_logit": class_metric_summary(rows, "max_frame_logit"),
            "max_frame_probability": class_metric_summary(rows, "max_frame_probability"),
            "mean_frame_probability": class_metric_summary(rows, "mean_frame_probability"),
            "top3_mean_probability": class_metric_summary(rows, "top3_mean_probability"),
            "top5_mean_probability": class_metric_summary(rows, "top5_mean_probability"),
        }
        for record in records:
            if record.label == 1:
                traces_by_id.setdefault(record.utterance_id, {})[seed] = stable_sigmoid(record.temporal_logits)

    write_distribution_svg(rows_by_seed, figures_root / "current_checkpoint_distributions.svg")
    trace_index = []
    for index, utterance_id in enumerate(validation_ids):
        if utterance_id not in traces_by_id:
            continue
        row = metadata[utterance_id]
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", utterance_id)
        relative_path = Path("current_positive_traces") / f"{len(trace_index) + 1:02d}_{safe_id}.svg"
        write_positive_trace_svg(
            utterance_id,
            str(row["transcription"]),
            float(row["duration"]),
            traces_by_id[utterance_id],
            figures_root / relative_path,
        )
        trace_index.append(
            {
                "utterance_id": utterance_id,
                "transcription": str(row["transcription"]),
                "duration_seconds": float(row["duration"]),
                "figure": str((Path("artifacts/pooling_ablation/figures") / relative_path).as_posix()),
            }
        )
    if len(trace_index) != 19:
        raise RuntimeError(f"expected 19 positive validation traces, got {len(trace_index)}")
    write_json(metrics_root / "positive_trace_index.json", trace_index)
    write_json(
        metrics_root / "summary.json",
        {
            "scope": "existing Phase 1C checkpoints; VALIDATION only; computed before Phase 1D training",
            "frame_probability_thresholds": list(FRAME_THRESHOLDS),
            "frozen_input_sha256": frozen_hashes,
            "frozen_model_sha256": FROZEN_BASELINE_MODEL_SHA256,
            "checkpoint_sha256": checkpoint_hashes,
            "validation_count": len(validation_ids),
            "positive_trace_count": len(trace_index),
            "seed_summaries": summaries,
        },
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
