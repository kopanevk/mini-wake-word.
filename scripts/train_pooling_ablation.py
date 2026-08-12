#!/usr/bin/env python3
"""Run the frozen Phase 1D pooling-only ablation on TRAIN/VALIDATION."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.evaluation import (  # noqa: E402
    PostprocessConfig,
    binary_roc_auc,
    det_curve,
    event_metrics,
    select_zero_validation_fa_threshold,
    validation_inventory,
    write_det_svg,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.pooling import PHASE1D_POOLING_CONFIGS, PoolingConfig  # noqa: E402
from miniwakeword.pooling_training import (  # noqa: E402
    clip_metrics_for_pooling,
    infer_pooling_records,
    train_pooling_one_seed,
)
from miniwakeword.training import (  # noqa: E402
    PHASE1C_SEEDS,
    TrainingConfig,
    assert_frozen_phase1c_inputs,
    cache_audio_for_ids,
    examples_inventory,
    load_feature_examples,
    load_frozen_frontend,
    load_metadata,
    load_phase1c_ids,
    make_validation_loader,
    write_json,
)


FROZEN_BASELINE_MODEL_SHA256 = "c6b89bccd12438e08e4c2582892acef263ddfae2ab7a4755a1c41b037daa8bb1"
THRESHOLD_SELECTION_RULE = "nextafter(max validation-negative causal-smoothed probability, +inf)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-cache",
        type=Path,
        default=ROOT / "cache" / "frontend_audio",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "pooling_ablation",
    )
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--download-workers", type=int, default=4)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_sample_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def stable_sigmoid_scalar(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def distribution_summary(values: list[float]) -> dict[str, float | int]:
    samples = np.asarray(values, dtype=np.float64)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("expected a finite non-empty distribution")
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


def class_distribution(
    labels: list[int],
    values: list[float],
) -> dict[str, object]:
    positives = [value for label, value in zip(labels, values, strict=True) if label == 1]
    negatives = [value for label, value in zip(labels, values, strict=True) if label == 0]
    positive_summary = distribution_summary(positives)
    negative_summary = distribution_summary(negatives)
    return {
        "positive": positive_summary,
        "negative": negative_summary,
        "positive_minus_negative_mean": positive_summary["mean"] - negative_summary["mean"],
        "positive_minus_negative_median": positive_summary["median"] - negative_summary["median"],
        "roc_auc": binary_roc_auc(labels, values),
    }


def validation_temporal_diagnostics(records: list[object]) -> dict[str, object]:
    labels: list[int] = []
    pooled_logits: list[float] = []
    max_frame_logits: list[float] = []
    max_frame_probabilities: list[float] = []
    max_smoothed_probabilities: list[float] = []
    for record in records:
        labels.append(int(record.label))
        pooled_logits.append(float(record.pooled_logit))
        maximum_logit = float(np.max(record.temporal_logits))
        max_frame_logits.append(maximum_logit)
        max_frame_probabilities.append(stable_sigmoid_scalar(maximum_logit))
        max_smoothed_probabilities.append(float(np.max(record.smoothed_probabilities)))
    return {
        "pooled_logit": class_distribution(labels, pooled_logits),
        "max_frame_logit": class_distribution(labels, max_frame_logits),
        "max_frame_probability": class_distribution(labels, max_frame_probabilities),
        "max_smoothed_probability": class_distribution(labels, max_smoothed_probabilities),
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


def score_rows(
    train_metrics: dict[str, object],
    validation_records: list[object],
) -> list[dict[str, object]]:
    rows = []
    for utterance_id, label, pooled_logit in zip(
        train_metrics["utterance_ids"],
        train_metrics["labels"],
        train_metrics["pooled_logits"],
        strict=True,
    ):
        value = float(pooled_logit)
        rows.append(
            {
                "split": "train",
                "utterance_id": utterance_id,
                "label": int(label),
                "pooled_logit": value,
                "pooled_probability": stable_sigmoid_scalar(value),
                "max_frame_logit": "",
                "max_frame_probability": "",
                "max_smoothed_probability": "",
            }
        )
    for record in validation_records:
        maximum_logit = float(np.max(record.temporal_logits))
        rows.append(
            {
                "split": "validation",
                "utterance_id": record.utterance_id,
                "label": int(record.label),
                "pooled_logit": float(record.pooled_logit),
                "pooled_probability": stable_sigmoid_scalar(float(record.pooled_logit)),
                "max_frame_logit": maximum_logit,
                "max_frame_probability": stable_sigmoid_scalar(maximum_logit),
                "max_smoothed_probability": float(np.max(record.smoothed_probabilities)),
            }
        )
    return rows


def state_dict_exact_match(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def line_points(
    values: list[float],
    total_epochs: int,
    x_left: float,
    x_width: float,
    y_top: float,
    y_height: float,
    y_min: float,
    y_max: float,
) -> str:
    denominator_x = max(total_epochs - 1, 1)
    denominator_y = max(y_max - y_min, 1e-12)
    return " ".join(
        f"{x_left + index / denominator_x * x_width:.2f},{y_top + (1.0 - (value - y_min) / denominator_y) * y_height:.2f}"
        for index, value in enumerate(values)
    )


def write_learning_curves_svg(
    histories: dict[str, dict[int, list[dict[str, object]]]],
    destination: Path,
) -> None:
    width, height = 1_330, 1_220
    panel_width, panel_height = 520, 205
    x_origins = (95, 735)
    y_origins = (155, 420, 685, 950)
    colors = {17: "#2468a2", 29: "#d16b38", 43: "#187454"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        '<text x="65" y="42" font-family="sans-serif" font-size="24" fill="#17241c">Phase 1D learning curves</text>',
        '<text x="65" y="70" font-family="sans-serif" font-size="14" fill="#48574d">solid = validation; dashed = full TRAIN; color = deterministic seed</text>',
    ]
    for legend_index, seed in enumerate(PHASE1C_SEEDS):
        x = 65 + legend_index * 120
        elements.append(f'<line x1="{x}" y1="95" x2="{x + 25}" y2="95" stroke="{colors[seed]}" stroke-width="3"/>')
        elements.append(f'<text x="{x + 32}" y="100" font-family="sans-serif" font-size="13">seed {seed}</text>')
    for row_index, pooling_config in enumerate(PHASE1D_POOLING_CONFIGS):
        variant_histories = histories[pooling_config.key]
        maximum_epoch = max(len(history) for history in variant_histories.values())
        loss_values = [
            float(epoch[key])
            for history in variant_histories.values()
            for epoch in history
            for key in ("train_balanced_loss", "validation_balanced_loss")
        ]
        loss_max = max(loss_values) * 1.05
        for column_index, metric in enumerate(("loss", "auc")):
            left, top = x_origins[column_index], y_origins[row_index]
            y_min, y_max = (0.0, max(0.75, loss_max)) if metric == "loss" else (0.0, 1.0)
            title = "balanced BCE" if metric == "loss" else "ROC AUC"
            elements.extend(
                [
                    f'<text x="{left}" y="{top - 25}" font-family="sans-serif" font-size="16" fill="#17241c">{html.escape(pooling_config.label)} — {title}</text>',
                    f'<rect x="{left}" y="{top}" width="{panel_width}" height="{panel_height}" fill="#fff" stroke="#aeb8b1"/>',
                    f'<text x="{left - 10}" y="{top + 5}" text-anchor="end" font-family="sans-serif" font-size="12">{y_max:.2f}</text>',
                    f'<text x="{left - 10}" y="{top + panel_height + 5}" text-anchor="end" font-family="sans-serif" font-size="12">{y_min:.2f}</text>',
                    f'<text x="{left}" y="{top + panel_height + 20}" font-family="sans-serif" font-size="12">epoch 1</text>',
                    f'<text x="{left + panel_width}" y="{top + panel_height + 20}" text-anchor="end" font-family="sans-serif" font-size="12">epoch {maximum_epoch}</text>',
                ]
            )
            for seed in PHASE1C_SEEDS:
                history = variant_histories[seed]
                train_key = "train_balanced_loss" if metric == "loss" else "train_roc_auc"
                validation_key = (
                    "validation_balanced_loss" if metric == "loss" else "validation_roc_auc"
                )
                train_values = [float(epoch[train_key]) for epoch in history]
                validation_values = [float(epoch[validation_key]) for epoch in history]
                elements.append(
                    f'<polyline points="{line_points(train_values, maximum_epoch, left, panel_width, top, panel_height, y_min, y_max)}" fill="none" stroke="{colors[seed]}" stroke-width="1.6" stroke-dasharray="6 4" opacity="0.8"/>'
                )
                elements.append(
                    f'<polyline points="{line_points(validation_values, maximum_epoch, left, panel_width, top, panel_height, y_min, y_max)}" fill="none" stroke="{colors[seed]}" stroke-width="2.2"/>'
                )
    elements.append('</svg>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(elements) + "\n", encoding="utf-8")


def ecdf_points(
    values: list[float],
    x_min: float,
    x_max: float,
    left: float,
    top: float,
    width: float,
    height: float,
) -> str:
    samples = np.sort(np.asarray(values, dtype=np.float64))
    denominator = max(x_max - x_min, 1e-12)
    return " ".join(
        f"{left + (float(value) - x_min) / denominator * width:.2f},{top + (1.0 - index / samples.size) * height:.2f}"
        for index, value in enumerate(samples, 1)
    )


def write_validation_distributions_svg(
    selected_score_rows: dict[str, tuple[int, list[dict[str, object]]]],
    destination: Path,
) -> None:
    width, height = 1_250, 1_260
    panel_width, panel_height = 525, 210
    x_origins = (90, 705)
    y_origins = (150, 430, 710, 990)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        '<text x="65" y="42" font-family="sans-serif" font-size="24" fill="#17241c">Phase 1D selected-checkpoint VALIDATION distributions</text>',
        '<text x="65" y="70" font-family="sans-serif" font-size="14" fill="#48574d">ECDF: positive (orange, N=19) vs negative (green, N=925); seed selected by minimum balanced validation BCE</text>',
    ]
    metrics = (("pooled_logit", "pooled logit"), ("max_frame_probability", "maximum frame probability"))
    for row_index, pooling_config in enumerate(PHASE1D_POOLING_CONFIGS):
        selected_seed, rows = selected_score_rows[pooling_config.key]
        validation_rows = [row for row in rows if row["split"] == "validation"]
        for column_index, (metric, label) in enumerate(metrics):
            left, top = x_origins[column_index], y_origins[row_index]
            positives = [float(row[metric]) for row in validation_rows if row["label"] == 1]
            negatives = [float(row[metric]) for row in validation_rows if row["label"] == 0]
            all_values = positives + negatives
            if metric == "max_frame_probability":
                x_min, x_max = max(0.0, min(all_values) - 0.02), 1.0
            else:
                x_min, x_max = min(all_values), max(all_values)
                padding = max((x_max - x_min) * 0.03, 1e-6)
                x_min, x_max = x_min - padding, x_max + padding
            elements.extend(
                [
                    f'<text x="{left}" y="{top - 25}" font-family="sans-serif" font-size="16">{html.escape(pooling_config.label)} · seed {selected_seed} · {label}</text>',
                    f'<rect x="{left}" y="{top}" width="{panel_width}" height="{panel_height}" fill="#fff" stroke="#aeb8b1"/>',
                    f'<line x1="{left}" y1="{top + panel_height / 2}" x2="{left + panel_width}" y2="{top + panel_height / 2}" stroke="#e1e6e2"/>',
                    f'<text x="{left - 10}" y="{top + 5}" text-anchor="end" font-family="sans-serif" font-size="12">1.0</text>',
                    f'<text x="{left - 10}" y="{top + panel_height + 5}" text-anchor="end" font-family="sans-serif" font-size="12">0.0</text>',
                    f'<text x="{left}" y="{top + panel_height + 20}" font-family="sans-serif" font-size="12">{x_min:.4g}</text>',
                    f'<text x="{left + panel_width}" y="{top + panel_height + 20}" text-anchor="end" font-family="sans-serif" font-size="12">{x_max:.4g}</text>',
                    f'<polyline points="{ecdf_points(negatives, x_min, x_max, left, top, panel_width, panel_height)}" fill="none" stroke="#187454" stroke-width="2"/>',
                    f'<polyline points="{ecdf_points(positives, x_min, x_max, left, top, panel_width, panel_height)}" fill="none" stroke="#d16b38" stroke-width="3"/>',
                ]
            )
    elements.append('</svg>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(elements) + "\n", encoding="utf-8")


def write_det_comparison_svg(
    selected_curves: dict[str, tuple[int, list[dict[str, float | int]], dict[str, object]]],
    destination: Path,
) -> None:
    width, height = 1_000, 620
    left, right, top, bottom = 95, 35, 105, 75
    plot_width, plot_height = width - left - right, height - top - bottom
    x_floor = 0.05
    maximum_fa = max(
        float(point["fa_per_hour"])
        for _, curve, _ in selected_curves.values()
        for point in curve
    )
    x_min, x_max = math.log10(x_floor), math.log10(maximum_fa)
    colors = {
        "current_lse_tau_0_5": "#2468a2",
        "sharper_lse_tau_0_1": "#8b55a5",
        "topk_k3": "#d16b38",
        "max": "#187454",
    }

    def x_position(value: float) -> float:
        return left + (math.log10(max(x_floor, value)) - x_min) / (x_max - x_min) * plot_width

    def y_position(value: float) -> float:
        return top + (1.0 - value) * plot_height

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        '<text x="65" y="32" font-family="sans-serif" font-size="24" fill="#17241c">Phase 1D VALIDATION DET comparison</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#fff" stroke="#aeb8b1"/>',
    ]
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_position(fraction)
        elements.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e1e6e2"/>')
        elements.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{fraction:.2f}</text>')
    for tick in (0.05, 0.1, 1.0, 10.0, 100.0, 1_000.0):
        if tick > maximum_fa:
            continue
        x = x_position(tick)
        elements.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#e1e6e2"/>')
        elements.append(f'<text x="{x:.2f}" y="{top + plot_height + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{tick:g}</text>')
    for legend_index, pooling_config in enumerate(PHASE1D_POOLING_CONFIGS):
        seed, curve, selected_metrics = selected_curves[pooling_config.key]
        color = colors[pooling_config.key]
        points = " ".join(
            f"{x_position(float(point['fa_per_hour'])):.2f},{y_position(float(point['frr'])):.2f}"
            for point in curve
        )
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        elements.append(f'<circle cx="{x_position(float(selected_metrics["fa_per_hour"])):.2f}" cy="{y_position(float(selected_metrics["frr"])):.2f}" r="5" fill="{color}"/>')
        legend_x = 420 + (legend_index % 2) * 280
        legend_y = 58 + (legend_index // 2) * 24
        elements.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 24}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        elements.append(f'<text x="{legend_x + 31}" y="{legend_y + 5}" font-family="sans-serif" font-size="12">{html.escape(pooling_config.key)} · seed {seed}</text>')
    elements.extend(
        [
            f'<text x="{width / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="14">FA/hour (log axis; 0 shown at floor 0.05)</text>',
            f'<text x="22" y="{top + plot_height / 2}" transform="rotate(-90 22 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">clip FRR</text>',
            '</svg>',
        ]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(elements) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    frozen_hashes = assert_frozen_phase1c_inputs(ROOT)
    model_source = ROOT / "src" / "miniwakeword" / "models" / "baseline.py"
    observed_model_hash = sha256_file(model_source)
    if observed_model_hash != FROZEN_BASELINE_MODEL_SHA256:
        raise RuntimeError("frozen Phase 1C architecture source changed")
    frozen_hashes = {**frozen_hashes, "src/miniwakeword/models/baseline.py": observed_model_hash}
    diagnosis_path = (
        args.output / "metrics" / "current_temporal_diagnosis" / "summary.json"
    )
    if not diagnosis_path.exists():
        raise RuntimeError("run diagnose_baseline_temporal.py before any Phase 1D training")
    diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    if "computed before Phase 1D training" not in diagnosis["scope"]:
        raise RuntimeError("pre-training diagnosis artifact has unexpected scope")

    train_ids, validation_ids = load_phase1c_ids(ROOT)
    if len(train_ids) != 4_770 or len(validation_ids) != 944:
        raise RuntimeError("unexpected frozen TRAIN/VALIDATION sizes")
    metadata = load_metadata(ROOT)
    required_ids = train_ids + validation_ids
    cached_paths = cache_audio_for_ids(
        required_ids,
        metadata,
        args.audio_cache,
        allow_download=args.download_missing,
        workers=args.download_workers,
        progress=lambda message: print(message, flush=True),
    )
    frontend = load_frozen_frontend(ROOT)
    print("materializing frozen TRAIN features", flush=True)
    train_examples = load_feature_examples(
        train_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    print("materializing frozen VALIDATION features", flush=True)
    validation_examples = load_feature_examples(
        validation_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    train_inventory = examples_inventory(train_examples)
    validation_pre_model_inventory = examples_inventory(validation_examples)
    if (train_inventory["positive_count"], train_inventory["negative_count"]) != (65, 4_705):
        raise RuntimeError(f"unexpected TRAIN labels: {train_inventory}")
    if (
        validation_pre_model_inventory["positive_count"],
        validation_pre_model_inventory["negative_count"],
    ) != (19, 925):
        raise RuntimeError(f"unexpected VALIDATION labels: {validation_pre_model_inventory}")

    model_config = BaselineConfig()
    training_config = TrainingConfig()
    postprocess = PostprocessConfig()
    protocol = {
        "experiment": "phase1d-pooling-only-ablation-v1",
        "protocol": "full 4 pooling variants x 3 deterministic seeds",
        "pooling_variants_frozen_before_training": [
            config.as_dict() for config in PHASE1D_POOLING_CONFIGS
        ],
        "seeds": list(PHASE1C_SEEDS),
        "model_config": model_config.as_dict(),
        "model_source_sha256": observed_model_hash,
        "training_config": training_config.as_dict(),
        "postprocess": postprocess.as_dict(),
        "threshold_selection_rule": THRESHOLD_SELECTION_RULE,
        "threshold_selection_scope": "VALIDATION only",
        "current_diagnosis_sha256": sha256_file(diagnosis_path),
        "frozen_input_sha256": frozen_hashes,
        "scope_guarantee": "Only TRAIN and VALIDATION manifests/audio are loaded; no TEST, FA holdout, or confusable evaluation.",
    }
    write_json(args.output / "metrics" / "protocol.json", protocol)

    train_evaluation_loader = make_validation_loader(train_examples, training_config)
    validation_loader = make_validation_loader(validation_examples, training_config)
    all_results: dict[str, list[dict[str, object]]] = {}
    histories: dict[str, dict[int, list[dict[str, object]]]] = {}
    curves: dict[str, dict[int, list[dict[str, float | int]]]] = {}
    score_rows_by_run: dict[tuple[str, int], list[dict[str, object]]] = {}

    for pooling_config in PHASE1D_POOLING_CONFIGS:
        variant_results = []
        histories[pooling_config.key] = {}
        curves[pooling_config.key] = {}
        for seed in PHASE1C_SEEDS:
            print(f"starting {pooling_config.key} deterministic seed {seed}", flush=True)
            checkpoint_path = (
                args.output / "checkpoints" / pooling_config.key / f"seed_{seed}.pt"
            )

            def report_epoch(metrics: dict[str, object]) -> None:
                compact = {
                    "pooling": pooling_config.key,
                    "seed": seed,
                    "epoch": metrics["epoch"],
                    "train_balanced_loss": metrics["train_balanced_loss"],
                    "validation_balanced_loss": metrics["validation_balanced_loss"],
                    "train_roc_auc": metrics["train_roc_auc"],
                    "validation_roc_auc": metrics["validation_roc_auc"],
                    "best": metrics["best"],
                }
                print(json.dumps(compact, ensure_ascii=False), flush=True)

            model, training_result = train_pooling_one_seed(
                train_examples=train_examples,
                validation_examples=validation_examples,
                pooling_config=pooling_config,
                seed=seed,
                checkpoint_path=checkpoint_path,
                frozen_hashes=frozen_hashes,
                model_config=model_config,
                training_config=training_config,
                progress=report_epoch,
            )
            checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            control_exact_match: bool | None = None
            if pooling_config.key == "current_lse_tau_0_5":
                phase1c_payload = torch.load(
                    ROOT / "artifacts" / "baseline" / "checkpoints" / f"seed_{seed}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                control_exact_match = state_dict_exact_match(
                    checkpoint_payload["model_state_dict"],
                    phase1c_payload["model_state_dict"],
                )
                if not control_exact_match:
                    raise RuntimeError(f"CURRENT control failed exact Phase 1C reproduction for seed {seed}")

            train_metrics = clip_metrics_for_pooling(
                model,
                train_evaluation_loader,
                pooling_config,
                torch.device("cpu"),
            )
            validation_metrics = clip_metrics_for_pooling(
                model,
                validation_loader,
                pooling_config,
                torch.device("cpu"),
            )
            validation_records = infer_pooling_records(
                model,
                validation_loader,
                pooling_config,
                postprocess,
                torch.device("cpu"),
            )
            record_logits = [float(record.pooled_logit) for record in validation_records]
            if not np.allclose(
                np.asarray(record_logits),
                np.asarray(validation_metrics["pooled_logits"]),
                rtol=0,
                atol=1e-6,
            ):
                raise RuntimeError("clip and temporal inference pooled scores disagree")
            threshold = select_zero_validation_fa_threshold(validation_records)
            selected_event_metrics = event_metrics(
                validation_records,
                threshold,
                postprocess,
            )
            if selected_event_metrics["false_activations"] != 0:
                raise RuntimeError("fixed zero-validation-FA threshold rule was violated")
            curve = det_curve(validation_records, postprocess, threshold)
            temporal_diagnostics = validation_temporal_diagnostics(validation_records)
            rows = score_rows(train_metrics, validation_records)
            score_rows_by_run[(pooling_config.key, seed)] = rows
            variant_metrics_dir = args.output / "metrics" / pooling_config.key
            atomic_csv(
                variant_metrics_dir / f"seed_{seed}_scores.csv",
                rows,
                list(rows[0]),
            )
            write_json(variant_metrics_dir / f"det_seed_{seed}.json", curve)
            histories[pooling_config.key][seed] = training_result["history"]
            curves[pooling_config.key][seed] = curve
            final_epoch = training_result["history"][-1]
            result = {
                "pooling_config": pooling_config.as_dict(),
                "seed": seed,
                "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "checkpoint_size_bytes": checkpoint_path.stat().st_size,
                "best_epoch": training_result["best_epoch"],
                "epochs_ran": training_result["epochs_ran"],
                "current_control_phase1c_state_dict_exact_match": control_exact_match,
                "train_clip_metrics": {
                    key: value
                    for key, value in train_metrics.items()
                    if key not in {"utterance_ids", "labels", "pooled_logits"}
                },
                "validation_clip_metrics": {
                    key: value
                    for key, value in validation_metrics.items()
                    if key not in {"utterance_ids", "labels", "pooled_logits"}
                },
                "validation_temporal_diagnostics": temporal_diagnostics,
                "validation_inventory": validation_inventory(validation_records),
                "threshold_selection_rule": THRESHOLD_SELECTION_RULE,
                "selected_event_metrics": selected_event_metrics,
                "overfit_diagnostics": {
                    "checkpoint_train_minus_validation_roc_auc": float(train_metrics["roc_auc"])
                    - float(validation_metrics["roc_auc"]),
                    "checkpoint_train_minus_validation_balanced_loss": float(
                        train_metrics["balanced_loss"]
                    )
                    - float(validation_metrics["balanced_loss"]),
                    "final_epoch_train_balanced_loss": final_epoch["train_balanced_loss"],
                    "final_epoch_validation_balanced_loss": final_epoch[
                        "validation_balanced_loss"
                    ],
                    "best_to_final_validation_balanced_loss_increase": float(
                        final_epoch["validation_balanced_loss"]
                    )
                    - float(training_result["best_validation_balanced_loss"]),
                    "final_epoch_train_roc_auc": final_epoch["train_roc_auc"],
                    "final_epoch_validation_roc_auc": final_epoch["validation_roc_auc"],
                },
            }
            write_json(variant_metrics_dir / f"seed_{seed}.json", result)
            write_json(
                variant_metrics_dir / f"history_seed_{seed}.json",
                {
                    "pooling_config": pooling_config.as_dict(),
                    "seed": seed,
                    "history": training_result["history"],
                },
            )
            variant_results.append(result)
        all_results[pooling_config.key] = variant_results

    aggregate = {}
    selected_by_variant: dict[str, dict[str, object]] = {}
    selected_score_rows: dict[str, tuple[int, list[dict[str, object]]]] = {}
    selected_curves: dict[
        str,
        tuple[int, list[dict[str, float | int]], dict[str, object]],
    ] = {}
    for pooling_config in PHASE1D_POOLING_CONFIGS:
        results = all_results[pooling_config.key]
        selected = min(
            results,
            key=lambda item: float(item["validation_clip_metrics"]["balanced_loss"]),
        )
        selected_by_variant[pooling_config.key] = selected
        selected_seed = int(selected["seed"])
        selected_score_rows[pooling_config.key] = (
            selected_seed,
            score_rows_by_run[(pooling_config.key, selected_seed)],
        )
        selected_curves[pooling_config.key] = (
            selected_seed,
            curves[pooling_config.key][selected_seed],
            selected["selected_event_metrics"],
        )
        fields = {
            "train_balanced_loss": [
                float(result["train_clip_metrics"]["balanced_loss"]) for result in results
            ],
            "train_roc_auc": [float(result["train_clip_metrics"]["roc_auc"]) for result in results],
            "validation_balanced_loss": [
                float(result["validation_clip_metrics"]["balanced_loss"]) for result in results
            ],
            "validation_roc_auc": [
                float(result["validation_clip_metrics"]["roc_auc"]) for result in results
            ],
            "validation_average_precision": [
                float(result["validation_clip_metrics"]["average_precision"]) for result in results
            ],
            "train_minus_validation_roc_auc": [
                float(result["overfit_diagnostics"]["checkpoint_train_minus_validation_roc_auc"])
                for result in results
            ],
            "validation_max_frame_roc_auc": [
                float(result["validation_temporal_diagnostics"]["max_frame_probability"]["roc_auc"])
                for result in results
            ],
            "validation_max_frame_positive_minus_negative_mean": [
                float(
                    result["validation_temporal_diagnostics"]["max_frame_probability"][
                        "positive_minus_negative_mean"
                    ]
                )
                for result in results
            ],
            "validation_frr": [
                float(result["selected_event_metrics"]["frr"]) for result in results
            ],
            "validation_fa_per_hour": [
                float(result["selected_event_metrics"]["fa_per_hour"]) for result in results
            ],
            "selected_threshold": [
                float(result["selected_event_metrics"]["threshold"]) for result in results
            ],
        }
        aggregate[pooling_config.key] = {
            "pooling_config": pooling_config.as_dict(),
            "mean_and_sample_std_across_seeds": {
                key: mean_sample_std(values) for key, values in fields.items()
            },
            "selected_seed_by_min_validation_balanced_loss": selected_seed,
            "selected_seed_result": selected,
        }
        write_det_svg(
            curves[pooling_config.key][selected_seed],
            selected["selected_event_metrics"],
            args.output / "figures" / f"det_{pooling_config.key}.svg",
        )

    summary = {
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "train_inventory": train_inventory,
        "validation_inventory": validation_pre_model_inventory,
        "variants": aggregate,
        "all_seed_results": all_results,
        "selection_scope": "Within each pooling variant, seed/checkpoint selected by minimum balanced VALIDATION BCE; no cross-variant final-set selection.",
        "scope_guarantee": protocol["scope_guarantee"],
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    write_learning_curves_svg(histories, args.output / "figures" / "learning_curves.svg")
    write_validation_distributions_svg(
        selected_score_rows,
        args.output / "figures" / "validation_score_distributions.svg",
    )
    write_det_comparison_svg(
        selected_curves,
        args.output / "figures" / "det_by_pooling.svg",
    )
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
