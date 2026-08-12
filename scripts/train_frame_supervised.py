#!/usr/bin/env python3
"""Run the single frozen Phase 1E frame-supervised Standard Causal Conv1D experiment."""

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
    benchmark_cpu_model,
    det_curve,
    event_indices,
    event_metrics,
    infer_records,
    select_zero_validation_fa_threshold,
    validation_inventory,
    write_det_svg,
)
from miniwakeword.frame_supervised import (  # noqa: E402
    TemporalAlignmentConfig,
    build_frame_supervised_examples,
    endpoint_target,
    evaluate_frame_model,
    load_human_annotations,
    load_train_validation_metadata,
    make_frame_evaluation_loader,
    model_output_score_time,
    train_frame_supervised_seed,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.training import (  # noqa: E402
    PHASE1C_SEEDS,
    TrainingConfig,
    assert_frozen_phase1c_inputs,
    cache_audio_for_ids,
    examples_inventory,
    load_feature_examples,
    load_frozen_frontend,
    load_phase1c_ids,
    write_json,
)


FROZEN_BASELINE_MODEL_SHA256 = "c6b89bccd12438e08e4c2582892acef263ddfae2ab7a4755a1c41b037daa8bb1"
FROZEN_ANNOTATION_SHA256 = "324cdec0fca687054d4197494f4bd2b66dd80dc82b7b635b2c22e14c56a75339"
THRESHOLD_SELECTION_RULE = "nextafter(max validation-negative causal-smoothed probability, +inf)"
PHASE1D_TOPK_MEAN_FRR = 0.8245614035087719
VERDICT_RULE = {
    "A_TEMPORAL_SUPERVISION_WORKS": (
        "mean validation FRR <= 0.50, absolute FRR improvement vs Phase 1D TOP-K >= 0.30, "
        "and mean fraction of positive raw-score peaks inside the fixed endpoint window >= 0.75"
    ),
    "B_PARTIAL_IMPROVEMENT": (
        "A is not met, but absolute mean FRR improvement vs Phase 1D TOP-K >= 0.10"
    ),
    "C_TEMPORAL_SUPERVISION_FAILED": "absolute mean FRR improvement vs Phase 1D TOP-K < 0.10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-cache",
        type=Path,
        default=ROOT / "cache" / "frontend_audio",
        help="existing TRAIN/VALIDATION WAV cache",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "frame_supervised",
        help="checkpoint/metrics/figure directory",
    )
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="validate inputs and freeze protocol.json without training",
    )
    parser.add_argument(
        "--reuse-existing-checkpoints",
        action="store_true",
        help="skip gradient updates and recompute outputs from the three existing best checkpoints",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_sample_std(values: list[float]) -> dict[str, float]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("aggregate values must be non-empty and finite")
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def stable_sigmoid(values: np.ndarray) -> np.ndarray:
    logits = np.asarray(values, dtype=np.float64)
    probabilities = np.empty_like(logits)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponent = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponent / (1.0 + exponent)
    return probabilities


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


def target_inventory(examples: list[object]) -> dict[str, float | int]:
    positives = [example for example in examples if example.label == 1]
    negatives = [example for example in examples if example.label == 0]
    positive_target_counts = [int(example.frame_targets.sum()) for example in positives]
    return {
        "utterance_count": len(examples),
        "positive_utterance_count": len(positives),
        "negative_utterance_count": len(negatives),
        "positive_target_frame_count": sum(positive_target_counts),
        "positive_target_frames_min": min(positive_target_counts),
        "positive_target_frames_median": statistics.median(positive_target_counts),
        "positive_target_frames_max": max(positive_target_counts),
        "valid_background_frame_count": sum(
            int(example.frame_targets.size - example.frame_targets.sum()) for example in examples
        ),
    }


def endpoint_timing_rows(
    records: list[object],
    annotations: dict[str, object],
    threshold: float,
    postprocess: PostprocessConfig,
    alignment: TemporalAlignmentConfig,
    seed: int,
) -> tuple[list[dict[str, object]], dict[str, float | int | None]]:
    rows: list[dict[str, object]] = []
    for record in records:
        if int(record.label) != 1:
            continue
        annotation = annotations[record.utterance_id]
        probabilities = stable_sigmoid(record.temporal_logits)
        peak_index = int(np.argmax(probabilities))
        peak_time = model_output_score_time(peak_index, alignment)
        events = event_indices(
            record.smoothed_probabilities, threshold, postprocess.refractory_frames
        )
        event_times = [model_output_score_time(index, alignment) for index in events]
        closest_event_time = (
            min(event_times, key=lambda value: abs(value - annotation.keyword_end_sec))
            if event_times
            else None
        )
        endpoint_error = (
            None if closest_event_time is None else closest_event_time - annotation.keyword_end_sec
        )
        target_low = annotation.keyword_end_sec - alignment.endpoint_window_ms_each_side / 1_000
        target_high = annotation.keyword_end_sec + alignment.endpoint_window_ms_each_side / 1_000
        rows.append(
            {
                "seed": seed,
                "utterance_id": record.utterance_id,
                "keyword_start_sec": annotation.keyword_start_sec,
                "keyword_end_sec": annotation.keyword_end_sec,
                "peak_output_index": peak_index,
                "peak_time_sec": peak_time,
                "peak_probability": float(probabilities[peak_index]),
                "peak_minus_endpoint_sec": peak_time - annotation.keyword_end_sec,
                "peak_within_keyword_interval": int(
                    annotation.keyword_start_sec <= peak_time <= annotation.keyword_end_sec
                ),
                "peak_within_endpoint_window": int(target_low <= peak_time <= target_high),
                "event_count": len(events),
                "closest_event_time_sec": "" if closest_event_time is None else closest_event_time,
                "closest_event_minus_endpoint_sec": "" if endpoint_error is None else endpoint_error,
                "closest_event_absolute_endpoint_error_sec": ""
                if endpoint_error is None
                else abs(endpoint_error),
            }
        )
    endpoint_errors = [
        float(row["closest_event_minus_endpoint_sec"])
        for row in rows
        if row["closest_event_minus_endpoint_sec"] != ""
    ]
    return rows, {
        "positive_count": len(rows),
        "positives_with_event": len(endpoint_errors),
        "event_detection_rate": len(endpoint_errors) / len(rows),
        "median_signed_endpoint_error_sec": statistics.median(endpoint_errors)
        if endpoint_errors
        else None,
        "median_absolute_endpoint_error_sec": statistics.median(map(abs, endpoint_errors))
        if endpoint_errors
        else None,
        "mean_absolute_endpoint_error_sec": statistics.fmean(map(abs, endpoint_errors))
        if endpoint_errors
        else None,
        "peak_within_keyword_interval_count": sum(
            int(row["peak_within_keyword_interval"]) for row in rows
        ),
        "peak_within_keyword_interval_rate": statistics.fmean(
            int(row["peak_within_keyword_interval"]) for row in rows
        ),
        "peak_within_endpoint_window_count": sum(
            int(row["peak_within_endpoint_window"]) for row in rows
        ),
        "peak_within_endpoint_window_rate": statistics.fmean(
            int(row["peak_within_endpoint_window"]) for row in rows
        ),
    }


def line_points(
    values: list[float], left: float, top: float, width: float, height: float, y_max: float
) -> str:
    denominator = max(len(values) - 1, 1)
    return " ".join(
        f"{left + index / denominator * width:.2f},{top + (1 - value / y_max) * height:.2f}"
        for index, value in enumerate(values)
    )


def write_learning_curves(histories: dict[int, list[dict[str, object]]], path: Path) -> None:
    width, height = 1_180, 650
    lefts = (80, 650)
    top, panel_width, panel_height = 150, 465, 380
    colors = {17: "#2457d6", 29: "#d16b38", 43: "#187454"}
    loss_values = [
        float(epoch[key])
        for history in histories.values()
        for epoch in history
        for key in ("train_batch_balanced_frame_loss", "validation_balanced_frame_loss")
    ]
    loss_max = max(0.75, max(loss_values) * 1.05)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        '<text x="55" y="35" font-family="sans-serif" font-size="23">Phase 1E frame-supervised learning curves</text>',
        '<text x="55" y="63" font-family="sans-serif" font-size="13" fill="#475467">loss: dashed TRAIN batch / solid VALIDATION; AUC: VALIDATION target-frame discrimination</text>',
    ]
    for legend_index, seed in enumerate(PHASE1C_SEEDS):
        x = 55 + legend_index * 120
        elements.append(f'<line x1="{x}" y1="85" x2="{x+25}" y2="85" stroke="{colors[seed]}" stroke-width="3"/>')
        elements.append(f'<text x="{x+31}" y="90" font-family="sans-serif" font-size="13">seed {seed}</text>')
    for panel_index, title in enumerate(("Balanced frame BCE", "Frame ROC AUC")):
        left = lefts[panel_index]
        y_max = loss_max if panel_index == 0 else 1.0
        elements.extend(
            [
                f'<text x="{left}" y="{top-18}" font-family="sans-serif" font-size="17">{title}</text>',
                f'<rect x="{left}" y="{top}" width="{panel_width}" height="{panel_height}" fill="white" stroke="#aeb8b1"/>',
                f'<text x="{left-10}" y="{top+5}" text-anchor="end" font-family="sans-serif" font-size="12">{y_max:.2f}</text>',
                f'<text x="{left-10}" y="{top+panel_height+5}" text-anchor="end" font-family="sans-serif" font-size="12">0</text>',
            ]
        )
        for seed in PHASE1C_SEEDS:
            history = histories[seed]
            if panel_index == 0:
                train = [float(epoch["train_batch_balanced_frame_loss"]) for epoch in history]
                validation = [float(epoch["validation_balanced_frame_loss"]) for epoch in history]
                elements.append(f'<polyline points="{line_points(train,left,top,panel_width,panel_height,y_max)}" fill="none" stroke="{colors[seed]}" stroke-width="1.5" stroke-dasharray="6 4"/>')
                values = validation
            else:
                values = [float(epoch["validation_frame_roc_auc"]) for epoch in history]
            elements.append(f'<polyline points="{line_points(values,left,top,panel_width,panel_height,y_max)}" fill="none" stroke="{colors[seed]}" stroke-width="2.2"/>')
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def write_positive_trace(
    annotation: object,
    transcription: str,
    records_by_seed: dict[int, object],
    alignment: TemporalAlignmentConfig,
    path: Path,
) -> None:
    width, height = 1_120, 430
    left, right, top, bottom = 75, 30, 105, 58
    plot_width, plot_height = width - left - right, height - top - bottom
    maximum_time = max(
        model_output_score_time(len(record.temporal_logits) - 1, alignment)
        for record in records_by_seed.values()
    )
    colors = {17: "#2457d6", 29: "#d16b38", 43: "#187454"}
    target_low = max(0.0, annotation.keyword_end_sec - 0.100)
    target_high = annotation.keyword_end_sec + 0.100

    def xpos(value: float) -> float:
        return left + value / maximum_time * plot_width

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8faf8"/>',
        f'<text x="{left}" y="27" font-family="sans-serif" font-size="17">{html.escape(transcription[:125])}</text>',
        f'<text x="{left}" y="51" font-family="sans-serif" font-size="12" fill="#475467">{html.escape(annotation.utterance_id)} · raw sigmoid score · exact causal availability-time grid</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="white" stroke="#aeb8b1"/>',
        f'<rect x="{xpos(target_low):.2f}" y="{top}" width="{max(0,xpos(target_high)-xpos(target_low)):.2f}" height="{plot_height}" fill="#f3c96b" opacity="0.28"/>',
    ]
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + (1 - fraction) * plot_height
        elements.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+plot_width}" y2="{y:.2f}" stroke="#e1e6e2"/>')
        elements.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{fraction:.2f}</text>')
    for value, color, label, label_offset in (
        (annotation.keyword_start_sec, "#187454", "human start", 14),
        (annotation.keyword_end_sec, "#b42318", "human end", 31),
    ):
        x = xpos(value)
        elements.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_height}" stroke="{color}" stroke-width="2"/>')
        elements.append(f'<text x="{x+4:.2f}" y="{top+label_offset}" font-family="sans-serif" font-size="11" fill="{color}">{label}</text>')
    for legend_index, seed in enumerate(PHASE1C_SEEDS):
        record = records_by_seed[seed]
        probabilities = stable_sigmoid(record.temporal_logits)
        points = " ".join(
            f"{xpos(model_output_score_time(index,alignment)):.2f},{top+(1-float(value))*plot_height:.2f}"
            for index, value in enumerate(probabilities)
        )
        elements.append(f'<polyline points="{points}" fill="none" stroke="{colors[seed]}" stroke-width="1.7"/>')
        lx = left + legend_index * 115
        elements.append(f'<line x1="{lx}" y1="76" x2="{lx+24}" y2="76" stroke="{colors[seed]}" stroke-width="3"/>')
        elements.append(f'<text x="{lx+30}" y="81" font-family="sans-serif" font-size="12">seed {seed}</text>')
    elements.extend(
        [
            f'<text x="{width/2}" y="{height-13}" text-anchor="middle" font-family="sans-serif" font-size="13">causal score availability time (s); gold shading = endpoint ±100 ms</text>',
            f'<text x="18" y="{top+plot_height/2}" transform="rotate(-90 18 {top+plot_height/2})" text-anchor="middle" font-family="sans-serif" font-size="13">probability</text>',
            "</svg>",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def fmt_mean_std(value: dict[str, float], percent: bool = False) -> str:
    if value.get("mean") is None:
        return f"undefined (0/{value.get('total_seed_count', 3)} seeds had events)"
    factor = 100 if percent else 1
    suffix = "%" if percent else ""
    seed_suffix = ""
    if value.get("seed_count") not in (None, value.get("total_seed_count")):
        seed_suffix = f" (defined for {value['seed_count']}/{value['total_seed_count']} seeds)"
    return f"{value['mean']*factor:.4f}{suffix} ± {value['sample_std']*factor:.4f}{suffix}{seed_suffix}"


def write_report(summary: dict[str, object], path: Path) -> None:
    seed_results = summary["seed_results"]
    aggregate = summary["mean_and_sample_std_across_seeds"]
    baseline = summary["phase1d_topk_comparison"]
    selected = next(
        result for result in seed_results if result["seed"] == summary["selected_seed_by_min_validation_frame_loss"]
    )
    selected_median_error = selected["endpoint_timing"][
        "median_absolute_endpoint_error_sec"
    ]
    selected_timing_text = (
        "undefined because the selected zero-FA checkpoint produced no positive events"
        if selected_median_error is None
        else f"{selected_median_error:.3f} seconds"
    )
    lines = [
        "# Phase 1E frame-supervised Standard Causal Conv1D",
        "",
        "## Verdict",
        "",
        f"**{summary['verdict']}**",
        "",
        str(summary["verdict_explanation"]),
        "",
        "## Human annotation input",
        "",
        "The experiment uses the validated manual boundaries in `alisa_temporal_annotations.csv`: 65 TRAIN and 19 VALIDATION positives, all `LABELED`. No timestamp was corrected automatically. One VALIDATION interval (`farfield:train:8`, 0.170 s) remains flagged as a sanity warning but satisfies all bounds.",
        "",
        "## Frozen endpoint target and exact alignment",
        "",
        "- Frontend: 16 kHz, 400-sample/25 ms window, 160-sample/10 ms hop, `center=False`.",
        "- Model stem: causal kernel 3, stride 2. Model output `j` has current frontend frame `2j`.",
        "- Output score availability/right-edge sample: `400 + 320*j`; score time: `0.025 + 0.020*j` seconds.",
        "- Frozen model receptive field: 59 frontend frames = 9,680 waveform samples = 605 ms, ending at the score availability time; early negative-time context is causal zero padding.",
        "- Endpoint target: score is 1 iff its exact availability sample is within ±1,600 samples (±100 ms) of the human `keyword_end_sec`; all other valid frames are 0. No sweep was performed.",
        "- Negative utterances have all-zero targets. Padding is excluded by the model-derived output-length mask.",
        "",
        "## Loss and training protocol",
        "",
        "`BCEWithLogitsLoss(reduction=none)` is reduced as `0.5 × mean(target-frame BCE) + 0.5 × mean(valid background-frame BCE)`. This is the only frame-imbalance correction: no `pos_weight` and no window sampling. The existing controlled 32-positive/32-negative clip batches, AdamW configuration, gradient clipping, maximum 30 epochs, patience 6, and deterministic CPU seeds 17/29/43 are unchanged.",
        "",
        "Checkpoint selection uses minimum balanced VALIDATION frame BCE. Threshold selection uses only VALIDATION and the frozen rule `nextafter(max validation-negative causal-smoothed probability, +∞)`. Postprocessing remains sigmoid → five-output-frame (100 ms) causal moving average → threshold → 50-output-frame (1 s) refractory period.",
        "",
        "## Validation results",
        "",
        "| Seed | Best/run epochs | Val balanced frame BCE | Frame ROC AUC | Threshold | False rejects / FRR | Wilson 95% CI | FA/h | Poisson 95% CI | Median abs endpoint error | Peak in endpoint window |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for result in seed_results:
        event = result["selected_event_metrics"]
        timing = result["endpoint_timing"]
        frr_ci = event["frr_wilson_95"]
        fa_ci = event["fa_per_hour_poisson_exact_95"]
        median_error = timing["median_absolute_endpoint_error_sec"]
        lines.append(
            f"| {result['seed']} | {result['best_epoch']}/{result['epochs_ran']} | "
            f"{result['validation_frame_metrics']['balanced_frame_loss']:.6f} | "
            f"{result['validation_frame_metrics']['frame_roc_auc']:.6f} | {event['threshold']:.6f} | "
            f"{event['false_rejects']}/19 = {100*event['frr']:.2f}% | "
            f"[{100*frr_ci[0]:.2f}%, {100*frr_ci[1]:.2f}%] | {event['fa_per_hour']:.6f} | "
            f"[{fa_ci[0]:.6f}, {fa_ci[1]:.6f}] | "
            f"{'—' if median_error is None else f'{median_error:.3f} s'} | "
            f"{timing['peak_within_endpoint_window_count']}/19 |"
        )
    lines.extend(
        [
            "",
            "Mean ± sample standard deviation across three seeds:",
            "",
            f"- Event FRR: **{fmt_mean_std(aggregate['validation_frr'], percent=True)}**.",
            f"- Validation FA/hour: {fmt_mean_std(aggregate['validation_fa_per_hour'])}.",
            f"- Validation frame ROC AUC: {fmt_mean_std(aggregate['validation_frame_roc_auc'])}.",
            f"- Validation balanced frame BCE: {fmt_mean_std(aggregate['validation_balanced_frame_loss'])}.",
            f"- Selected threshold: {fmt_mean_std(aggregate['selected_threshold'])}.",
            f"- Median absolute endpoint error: {fmt_mean_std(aggregate['median_absolute_endpoint_error_sec'])} s.",
            f"- Raw-score peak inside endpoint ±100 ms: {fmt_mean_std(aggregate['peak_within_endpoint_window_rate'], percent=True)}.",
            "",
            "VALIDATION negatives remain 925 utterances / 1.007021 h. With zero observed events, the point estimate is 0 FA/h but the exact two-sided 95% upper limit remains about 3.663 FA/h; this is not production evidence of zero FA.",
            "",
            "## Comparison with Phase 1D TOP-K",
            "",
            f"Phase 1D TOP-K mean clip AUC was {baseline['clip_roc_auc']:.4f}, mean max-frame AUC {baseline['max_frame_roc_auc']:.4f}, and mean event FRR {100*baseline['event_frr']:.2f}%. The frame-supervised experiment has target-frame AUC {aggregate['validation_frame_roc_auc']['mean']:.4f}, clip max-frame AUC {aggregate['validation_clip_max_frame_roc_auc']['mean']:.4f}, and event FRR {100*aggregate['validation_frr']['mean']:.2f}%. Mean FRR changes by {summary['mean_frr_improvement_percentage_points']:.2f} percentage points (positive means better). Target-frame AUC is a different task from the Phase 1D clip/max-frame AUCs; all values are VALIDATION-only and are not final-set estimates.",
            "",
            "## Temporal trace analysis",
            "",
            "Nineteen per-utterance plots in `artifacts/frame_supervised/figures/validation_positive_traces/` show raw sigmoid probabilities for all three seeds, human keyword start/end, and the fixed endpoint window. The selected checkpoint is seed "
            f"{summary['selected_seed_by_min_validation_frame_loss']}; its median absolute endpoint error among detected positives is "
            f"{selected_timing_text}.",
            "",
            "![Learning curves](../artifacts/frame_supervised/figures/learning_curves.svg)",
            "",
            "![Validation DET](../artifacts/frame_supervised/figures/validation_det.svg)",
            "",
            "## Efficiency",
            "",
            f"The frozen architecture has {summary['architecture']['parameters']:,} parameters, {summary['architecture']['raw_fp32_parameter_bytes']:,} raw FP32 bytes, and {summary['architecture']['macs_per_second']:,} MAC/s. No architecture or receptive-field change was made.",
            "",
            "| Seed | Parameters | Raw FP32 bytes | Serialized state-dict bytes | Checkpoint bytes | MAC/s |",
            "|---:|---:|---:|---:|---:|---:|",
            *[
                f"| {result['seed']} | {result['efficiency']['parameters']:,} | "
                f"{result['efficiency']['raw_fp32_parameter_bytes']:,} | "
                f"{result['efficiency']['serialized_state_dict_bytes']:,} | "
                f"{result['checkpoint_size_bytes']:,} | "
                f"{result['efficiency']['macs_per_second']:,} |"
                for result in seed_results
            ],
            "",
            "## Leakage and limitations",
            "",
            "- Training/evaluation loaded only frozen TRAIN and VALIDATION manifests, metadata and audio. Final TEST and FA manifests were read earlier only as annotation-ID exclusion guards; their metadata/audio were not opened. CONFUSABLE was not read.",
            "- VALIDATION has only 19 real positives, so FRR steps are 5.26 percentage points and Wilson intervals remain wide.",
            "- The same VALIDATION drives early stopping, checkpoint/seed selection, threshold selection, and this diagnostic verdict; repeated Phase 1C/1D/1E use can overfit scientific decisions to it.",
            "- Speaker/session/device IDs are unavailable; speaker-disjointness remains unverifiable.",
            "- Equal frame-class reduction and controlled clip batches are a deliberate single experiment, not a claim that the loss is optimal.",
            "- Timing is reported on the exact causal score-availability grid; five-frame causal smoothing can delay threshold crossings.",
            "",
            "No TEST/FA/CONFUSABLE evaluation, DSConv, augmentation, forced alignment, architecture sweep, or further automatic repair was performed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    frozen_hashes = assert_frozen_phase1c_inputs(ROOT)
    model_path = ROOT / "src" / "miniwakeword" / "models" / "baseline.py"
    model_hash = sha256_file(model_path)
    if model_hash != FROZEN_BASELINE_MODEL_SHA256:
        raise RuntimeError("frozen Standard Causal Conv1D source changed")
    annotation_path = ROOT / "reports" / "alisa_temporal_annotations.csv"
    annotation_hash = sha256_file(annotation_path)
    if annotation_hash != FROZEN_ANNOTATION_SHA256:
        raise RuntimeError("validated human annotation CSV changed after protocol freeze")
    frozen_hashes = {
        **frozen_hashes,
        "src/miniwakeword/models/baseline.py": model_hash,
        "reports/alisa_temporal_annotations.csv": annotation_hash,
    }

    train_ids, validation_ids = load_phase1c_ids(ROOT)
    if (len(train_ids), len(validation_ids)) != (4_770, 944):
        raise RuntimeError("frozen TRAIN/VALIDATION manifest size changed")
    required_ids = train_ids + validation_ids
    metadata = load_train_validation_metadata(ROOT, required_ids)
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
    train_features = load_feature_examples(
        train_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    print("materializing frozen VALIDATION features", flush=True)
    validation_features = load_feature_examples(
        validation_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    if (
        examples_inventory(train_features)["positive_count"],
        examples_inventory(validation_features)["positive_count"],
    ) != (65, 19):
        raise RuntimeError("frozen positive counts changed")

    annotations = load_human_annotations(annotation_path)
    feature_positive_ids = {
        example.utterance_id
        for example in train_features + validation_features
        if example.label == 1
    }
    if set(annotations) != feature_positive_ids:
        raise RuntimeError("human annotations are not exactly the 84 TRAIN/VALIDATION positives")
    alignment = TemporalAlignmentConfig()
    train_examples = build_frame_supervised_examples(
        train_features, annotations, "TRAIN", alignment
    )
    validation_examples = build_frame_supervised_examples(
        validation_features, annotations, "VALIDATION", alignment
    )
    model_config = BaselineConfig()
    training_config = TrainingConfig()
    postprocess = PostprocessConfig()

    phase1d_summary_path = ROOT / "artifacts" / "pooling_ablation" / "metrics" / "summary.json"
    phase1d_summary = json.loads(phase1d_summary_path.read_text(encoding="utf-8"))
    topk = phase1d_summary["variants"]["topk_k3"]["mean_and_sample_std_across_seeds"]
    phase1d_comparison = {
        "clip_roc_auc": float(topk["validation_roc_auc"]["mean"]),
        "max_frame_roc_auc": float(topk["validation_max_frame_roc_auc"]["mean"]),
        "event_frr": float(topk["validation_frr"]["mean"]),
        "source_sha256": sha256_file(phase1d_summary_path),
    }
    if not math.isclose(phase1d_comparison["event_frr"], PHASE1D_TOPK_MEAN_FRR, abs_tol=1e-15):
        raise RuntimeError("Phase 1D TOP-K comparison artifact changed")

    protocol = {
        "experiment": "phase1e-frame-supervised-standard-conv-v1",
        "scope": "single predeclared endpoint-supervision experiment; TRAIN/VALIDATION only",
        "seeds": list(PHASE1C_SEEDS),
        "model_config": model_config.as_dict(),
        "model_source_sha256": model_hash,
        "alignment": alignment.as_dict(),
        "target_definition": "1 iff abs((400 + 320*j) - ceil(keyword_end_sec*16000)) <= 1600 samples; 0 otherwise",
        "loss": {
            "criterion": "BCEWithLogitsLoss(reduction=none)",
            "reduction": "0.5*mean(target frames) + 0.5*mean(valid background frames)",
            "pos_weight": None,
            "balanced_window_sampling": None,
            "existing_clip_batch_sampler": "32 positive utterances + 32 negative utterances",
        },
        "training_config": training_config.as_dict(),
        "checkpoint_selection": "minimum balanced VALIDATION frame BCE",
        "postprocess": postprocess.as_dict(),
        "threshold_selection_rule": THRESHOLD_SELECTION_RULE,
        "threshold_selection_scope": "VALIDATION only",
        "verdict_rule_frozen_before_training": VERDICT_RULE,
        "phase1d_topk_comparison": phase1d_comparison,
        "train_target_inventory": target_inventory(train_examples),
        "validation_target_inventory": target_inventory(validation_examples),
        "frozen_input_sha256": frozen_hashes,
        "scope_guarantee": "Only train_ids.txt, val_ids.txt, farfield_train/validation metadata, and their cached audio are loaded; final TEST, FA audio, and CONFUSABLE are not read.",
    }
    write_json(args.output / "metrics" / "protocol.json", protocol)
    if args.prepare_only:
        print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)
        return

    train_loader = make_frame_evaluation_loader(train_examples, training_config)
    validation_loader = make_frame_evaluation_loader(validation_examples, training_config)
    seed_results: list[dict[str, object]] = []
    histories: dict[int, list[dict[str, object]]] = {}
    validation_records_by_seed: dict[int, list[object]] = {}
    curves: dict[int, list[dict[str, float | int]]] = {}

    for seed in PHASE1C_SEEDS:
        print(f"starting frame-supervised deterministic seed {seed}", flush=True)
        checkpoint_path = args.output / "checkpoints" / f"seed_{seed}.pt"

        def progress(metrics: dict[str, object]) -> None:
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "epoch": metrics["epoch"],
                        "train_frame_bce": metrics["train_batch_balanced_frame_loss"],
                        "validation_frame_bce": metrics["validation_balanced_frame_loss"],
                        "validation_frame_auc": metrics["validation_frame_roc_auc"],
                        "best": metrics["best"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        if args.reuse_existing_checkpoints:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"missing existing checkpoint: {checkpoint_path}")
            checkpoint_payload = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            if checkpoint_payload.get("format_version") != "phase1e-frame-supervised-standard-conv-v1":
                raise RuntimeError(f"unexpected checkpoint format: {checkpoint_path}")
            if checkpoint_payload.get("seed") != seed or checkpoint_payload.get(
                "frozen_input_sha256"
            ) != frozen_hashes:
                raise RuntimeError(f"checkpoint is not tied to the frozen Phase 1E inputs: {checkpoint_path}")
            model = CausalKWSBaseline(model_config)
            model.load_state_dict(checkpoint_payload["model_state_dict"])
            history_path = args.output / "metrics" / f"history_seed_{seed}.json"
            history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
            training_result = {
                "history": history,
                "best_epoch": int(checkpoint_payload["best_epoch"]),
                "epochs_ran": len(history),
            }
        else:
            model, training_result = train_frame_supervised_seed(
                train_examples=train_examples,
                validation_examples=validation_examples,
                seed=seed,
                checkpoint_path=checkpoint_path,
                frozen_hashes=frozen_hashes,
                alignment_config=alignment,
                model_config=model_config,
                training_config=training_config,
                progress=progress,
            )
        histories[seed] = training_result["history"]
        train_frame_metrics = evaluate_frame_model(model, train_loader, torch.device("cpu"))
        validation_frame_metrics = evaluate_frame_model(
            model, validation_loader, torch.device("cpu")
        )
        records = infer_records(
            model,
            validation_loader,
            tau=training_config.tau,
            postprocess=postprocess,
            device=torch.device("cpu"),
        )
        validation_records_by_seed[seed] = records
        threshold = select_zero_validation_fa_threshold(records)
        selected_events = event_metrics(records, threshold, postprocess)
        if selected_events["false_activations"] != 0:
            raise RuntimeError("frozen zero-validation-FA threshold rule was violated")
        curve = det_curve(records, postprocess, threshold)
        curves[seed] = curve
        timing_rows, timing_summary = endpoint_timing_rows(
            records, annotations, threshold, postprocess, alignment, seed
        )
        atomic_csv(
            args.output / "metrics" / f"seed_{seed}_endpoint_timing.csv",
            timing_rows,
            list(timing_rows[0]),
        )
        write_json(
            args.output / "metrics" / f"history_seed_{seed}.json",
            {"seed": seed, "history": training_result["history"]},
        )
        write_json(args.output / "metrics" / f"det_seed_{seed}.json", curve)
        final_epoch = training_result["history"][-1]
        result = {
            "seed": seed,
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_size_bytes": checkpoint_path.stat().st_size,
            "efficiency": {
                "parameters": model.parameter_count(),
                "raw_fp32_parameter_bytes": model.raw_fp32_parameter_bytes(),
                "serialized_state_dict_bytes": model.serialized_state_dict_bytes(),
                "macs_per_second": model.macs_per_second(),
            },
            "best_epoch": training_result["best_epoch"],
            "epochs_ran": training_result["epochs_ran"],
            "train_frame_metrics": train_frame_metrics,
            "validation_frame_metrics": validation_frame_metrics,
            "validation_inventory": validation_inventory(records),
            "threshold_selection_rule": THRESHOLD_SELECTION_RULE,
            "selected_event_metrics": selected_events,
            "endpoint_timing": timing_summary,
            "overfit_diagnostics": {
                "train_minus_validation_frame_roc_auc": float(
                    train_frame_metrics["frame_roc_auc"]
                )
                - float(validation_frame_metrics["frame_roc_auc"]),
                "validation_minus_train_balanced_frame_loss": float(
                    validation_frame_metrics["balanced_frame_loss"]
                )
                - float(train_frame_metrics["balanced_frame_loss"]),
                "final_epoch_train_batch_balanced_frame_loss": final_epoch[
                    "train_batch_balanced_frame_loss"
                ],
                "final_epoch_validation_balanced_frame_loss": final_epoch[
                    "validation_balanced_frame_loss"
                ],
            },
        }
        write_json(args.output / "metrics" / f"seed_{seed}.json", result)
        seed_results.append(result)

    selected = min(
        seed_results,
        key=lambda result: float(result["validation_frame_metrics"]["balanced_frame_loss"]),
    )
    selected_seed = int(selected["seed"])
    fields = {
        "validation_balanced_frame_loss": [
            float(result["validation_frame_metrics"]["balanced_frame_loss"])
            for result in seed_results
        ],
        "validation_frame_roc_auc": [
            float(result["validation_frame_metrics"]["frame_roc_auc"])
            for result in seed_results
        ],
        "validation_clip_max_frame_roc_auc": [
            float(result["validation_frame_metrics"]["clip_max_frame_roc_auc"])
            for result in seed_results
        ],
        "validation_frr": [
            float(result["selected_event_metrics"]["frr"]) for result in seed_results
        ],
        "validation_fa_per_hour": [
            float(result["selected_event_metrics"]["fa_per_hour"]) for result in seed_results
        ],
        "selected_threshold": [
            float(result["selected_event_metrics"]["threshold"]) for result in seed_results
        ],
        "peak_within_endpoint_window_rate": [
            float(result["endpoint_timing"]["peak_within_endpoint_window_rate"])
            for result in seed_results
        ],
    }
    aggregate = {key: mean_sample_std(values) for key, values in fields.items()}
    endpoint_error_values = [
        float(result["endpoint_timing"]["median_absolute_endpoint_error_sec"])
        for result in seed_results
        if result["endpoint_timing"]["median_absolute_endpoint_error_sec"] is not None
    ]
    aggregate["median_absolute_endpoint_error_sec"] = (
        {
            **mean_sample_std(endpoint_error_values),
            "seed_count": len(endpoint_error_values),
            "total_seed_count": len(seed_results),
        }
        if endpoint_error_values
        else {
            "mean": None,
            "sample_std": None,
            "seed_count": 0,
            "total_seed_count": len(seed_results),
        }
    )
    mean_frr = aggregate["validation_frr"]["mean"]
    improvement = PHASE1D_TOPK_MEAN_FRR - mean_frr
    localization = aggregate["peak_within_endpoint_window_rate"]["mean"]
    if mean_frr <= 0.50 and improvement >= 0.30 and localization >= 0.75:
        verdict = "A. TEMPORAL SUPERVISION WORKS"
        verdict_explanation = "The predeclared FRR and temporal-localization criteria are all met."
    elif improvement >= 0.10:
        verdict = "B. PARTIAL IMPROVEMENT"
        verdict_explanation = "Mean event FRR improves by at least 10 percentage points, but the full WORKS criteria are not met."
    else:
        verdict = "C. TEMPORAL SUPERVISION FAILED"
        verdict_explanation = "Mean event FRR does not improve by the predeclared 10-percentage-point minimum."

    selected_checkpoint = ROOT / str(selected["checkpoint"])
    payload = torch.load(selected_checkpoint, map_location="cpu", weights_only=False)
    selected_model = CausalKWSBaseline(BaselineConfig(**payload["model_config"]))
    selected_model.load_state_dict(payload["model_state_dict"])
    architecture = {
        "config": model_config.as_dict(),
        "parameters": selected_model.parameter_count(),
        "raw_fp32_parameter_bytes": selected_model.raw_fp32_parameter_bytes(),
        "serialized_state_dict_bytes": selected_model.serialized_state_dict_bytes(),
        "macs_per_second": selected_model.macs_per_second(),
        "receptive_field": selected_model.receptive_field(),
    }
    summary = {
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "architecture": architecture,
        "train_inventory": examples_inventory(train_features),
        "validation_inventory": examples_inventory(validation_features),
        "seed_results": seed_results,
        "mean_and_sample_std_across_seeds": aggregate,
        "selected_seed_by_min_validation_frame_loss": selected_seed,
        "selected_checkpoint": selected["checkpoint"],
        "cpu_benchmark": benchmark_cpu_model(selected_model),
        "phase1d_topk_comparison": phase1d_comparison,
        "mean_frr_improvement_percentage_points": improvement * 100,
        "verdict": verdict,
        "verdict_explanation": verdict_explanation,
        "scope_guarantee": protocol["scope_guarantee"],
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    write_learning_curves(histories, args.output / "figures" / "learning_curves.svg")
    write_json(args.output / "metrics" / "validation_det_curve.json", curves[selected_seed])
    write_det_svg(
        curves[selected_seed],
        selected["selected_event_metrics"],
        args.output / "figures" / "validation_det.svg",
    )

    validation_positive_ids = [
        example.utterance_id for example in validation_examples if example.label == 1
    ]
    trace_index = []
    for number, utterance_id in enumerate(validation_positive_ids, 1):
        records_by_seed = {
            seed: next(
                record
                for record in validation_records_by_seed[seed]
                if record.utterance_id == utterance_id
            )
            for seed in PHASE1C_SEEDS
        }
        safe_id = utterance_id.replace(":", "_")
        filename = f"{number:02d}_{safe_id}.svg"
        write_positive_trace(
            annotations[utterance_id],
            metadata[utterance_id]["transcription"],
            records_by_seed,
            alignment,
            args.output / "figures" / "validation_positive_traces" / filename,
        )
        trace_index.append({"sample_number": number, "utterance_id": utterance_id, "figure": filename})
    write_json(args.output / "metrics" / "validation_positive_trace_index.json", trace_index)
    write_report(summary, ROOT / "reports" / "frame_supervised_baseline.md")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
