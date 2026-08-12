#!/usr/bin/env python3
"""Run exactly the six frozen TRAIN/DEV Mobvoi RF-controlled jobs."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path
import statistics

import torch

from miniwakeword.data import sha256_file
from miniwakeword.frontend import FrontendConfig, FrontendStats
from miniwakeword.kanal_controlled import atomic_write_text, write_json
from miniwakeword.mobvoi_cache import FeatureCache
from miniwakeword.mobvoi_rf_controlled import (
    EXPERIMENT_ID,
    TRAINING_SEEDS,
    predeclared_verdict,
)
from miniwakeword.mobvoi_training import train_one_run


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "mobvoi_rf_controlled"


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _read(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def verify_frozen_cache_artifacts(
    *,
    output: Path,
    cache_root: Path,
    stats_path: Path,
    protocol: dict[str, object],
) -> None:
    provenance = protocol["feature_cache_provenance"]
    if sha256_file(stats_path) != provenance["frontend_stats_sha256"]:
        raise RuntimeError("frontend statistics disagree with the compute-frozen protocol")
    for split in ("train", "dev"):
        summary_path = cache_root / split / "summary.json"
        summary = _read(summary_path)
        if sha256_file(summary_path) != provenance[f"{split}_summary_sha256"]:
            raise RuntimeError(f"{split} cache summary disagrees with the frozen protocol")
        if summary.get("test_materialized") is not False:
            raise RuntimeError(f"{split} cache does not preserve the sealed-TEST invariant")
        index_path = cache_root / split / "index.jsonl"
        if sha256_file(index_path) != summary["index_sha256"]:
            raise RuntimeError(f"{split} cache index hash mismatch")
        manifest_path = output / "manifests" / f"{split}.jsonl"
        if sha256_file(manifest_path) != summary["manifest_sha256"]:
            raise RuntimeError(f"{split} manifest hash mismatch")
        for shard in summary["shards"]:
            filename = str(shard["filename"])
            if Path(filename).name != filename:
                raise RuntimeError(f"unsafe {split} cache shard name")
            if sha256_file(cache_root / split / filename) != shard["sha256"]:
                raise RuntimeError(f"{split} cache shard hash mismatch: {filename}")


def aggregate_results(output: Path) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    metrics_by_key: dict[tuple[str, int], dict[str, object]] = {}
    for arm in ("ORIGINAL_RF", "LONG_RF"):
        for seed in TRAINING_SEEDS:
            result = _read(output / "metrics" / arm.lower() / f"seed_{seed}_result.json")
            metrics = _read(output / "metrics" / arm.lower() / f"seed_{seed}.json")
            if result["arm"] != arm or int(result["seed"]) != seed:
                raise RuntimeError("result identity disagrees with the frozen six-run grid")
            metrics_by_key[(arm, seed)] = metrics
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "health": result["run_health"]["status"],
                    "selected_step": result["selected_step"],
                    "max_frame_roc_auc": metrics["max_frame_roc_auc"],
                    "canonical_frr_at_0_5_fa_per_hour": metrics["canonical_primary"]["frr"],
                    "canonical_observed_fa_per_hour": metrics["canonical_primary"]["fa_per_hour"],
                    "canonical_false_positives": metrics["canonical_primary"]["false_positives"],
                    "project_frr_at_1_event_fa_per_hour": metrics["project_primary"]["frr"],
                    "project_observed_event_fa_per_hour": metrics["project_primary"]["fa_per_hour"],
                    "project_false_activations": metrics["project_primary"]["false_activations"],
                }
            )

    arm_a_frr = [
        float(metrics_by_key[("ORIGINAL_RF", seed)]["canonical_primary"]["frr"])
        for seed in TRAINING_SEEDS
    ]
    arm_b_frr = [
        float(metrics_by_key[("LONG_RF", seed)]["canonical_primary"]["frr"])
        for seed in TRAINING_SEEDS
    ]
    arm_a_healthy = [
        metrics_by_key[("ORIGINAL_RF", seed)]["run_health"]["status"] == "HEALTHY"
        for seed in TRAINING_SEEDS
    ]
    arm_b_healthy = [
        metrics_by_key[("LONG_RF", seed)]["run_health"]["status"] == "HEALTHY"
        for seed in TRAINING_SEEDS
    ]
    verdict = predeclared_verdict(arm_a_frr, arm_b_frr, arm_a_healthy, arm_b_healthy)
    exposure_values = {
        float(metrics["canonical_primary"]["negative_hours"])
        for metrics in metrics_by_key.values()
    }
    if len(exposure_values) != 1:
        raise RuntimeError("DEV negative exposure changed across the six runs")
    aggregate = {
        "experiment_id": EXPERIMENT_ID,
        "runs": rows,
        "all_six_runs_present": len(rows) == 6,
        "canonical_frr_summary_all_registered_runs": {
            "ORIGINAL_RF": _mean_std(arm_a_frr),
            "LONG_RF": _mean_std(arm_b_frr),
        },
        "healthy_only_score_distribution_aggregation": {
            arm: (
                {
                    "seeds": healthy_seeds,
                    "canonical_frr": _mean_std(
                        [
                            float(
                                metrics_by_key[(arm, seed)]["canonical_primary"]["frr"]
                            )
                            for seed in healthy_seeds
                        ]
                    ),
                    "note": (
                        "degenerate runs are excluded here but remain in headline "
                        "robustness rows and all-registered-run means"
                    ),
                }
                if healthy_seeds
                else {
                    "seeds": [],
                    "canonical_frr": None,
                    "note": "no healthy run; no healthy-only mean is reported",
                }
            )
            for arm in ("ORIGINAL_RF", "LONG_RF")
            for healthy_seeds in [
                [
                    seed
                    for seed in TRAINING_SEEDS
                    if metrics_by_key[(arm, seed)]["run_health"]["status"] == "HEALTHY"
                ]
            ]
        },
        "predeclared_verdict": verdict,
        "dev_negative_hours": exposure_values.pop(),
        "segmented_metric_label": "SEGMENTED-UTTERANCE SURROGATE",
        "dev_quality_is_optimistic": True,
        "test_sealed": True,
    }
    write_json(output / "metrics" / "aggregate.json", aggregate)
    return aggregate


def write_validation_report(output: Path, aggregate: dict[str, object]) -> None:
    run_lines = []
    canonical_det_lines = []
    project_det_lines = []
    slice_lines = []
    timing_lines = []
    for row in aggregate["runs"]:
        run_lines.append(
            "| {arm} | {seed} | {health} | {selected_step} | {max_frame_roc_auc:.4f} | "
            "{canonical_frr_at_0_5_fa_per_hour:.2%} | {canonical_observed_fa_per_hour:.3f} | "
            "{project_frr_at_1_event_fa_per_hour:.2%} | {project_observed_event_fa_per_hour:.3f} |".format(
                **row
            )
        )
        arm = str(row["arm"])
        seed = int(row["seed"])
        metrics = _read(output / "metrics" / arm.lower() / f"seed_{seed}.json")
        slices = _read(output / "slices" / arm.lower() / f"seed_{seed}.json")
        for point in metrics["canonical_det"]:
            canonical_det_lines.append(
                "| {} | {} | {:.1f} | {:.3f} | {} | {:.2%} |".format(
                    arm,
                    seed,
                    float(point["requested_fa_budget_per_hour"]),
                    float(point["fa_per_hour"]),
                    int(point["false_positives"]),
                    float(point["frr"]),
                )
            )
        for point in metrics["project_det"]:
            project_det_lines.append(
                "| {} | {} | {:.1f} | {:.3f} | {} | {:.2%} |".format(
                    arm,
                    seed,
                    float(point["requested_fa_budget_per_hour"]),
                    float(point["fa_per_hour"]),
                    int(point["false_activations"]),
                    float(point["frr"]),
                )
            )
        for field in ("keyword", "distance", "noise_volume", "gender", "age_group"):
            for value, result in slices[field].items():
                slice_lines.append(
                    "| {} | {} | {} | {} | {} | {:.2%} |".format(
                        arm,
                        seed,
                        field,
                        value,
                        int(result["count"]),
                        float(result["frr"]),
                    )
                )
        timing = metrics["canonical_trigger_timing"]

        def timing_p50(field: str) -> str:
            value = timing[field]
            return "NA" if value is None else f"{float(value['p50']):.3f}"

        timing_lines.append(
            "| {} | {} | {}/{} | {} | {} | {} | {} |".format(
                arm,
                seed,
                int(timing["detected_count"]),
                int(timing["positive_count"]),
                timing_p50("trigger_seconds_from_clip_start"),
                timing_p50("peak_seconds_from_clip_start"),
                timing_p50("trigger_seconds_before_clip_end"),
                timing_p50("peak_seconds_before_clip_end"),
            )
        )
    verdict = aggregate["predeclared_verdict"]
    inventory = _read(output / "manifests" / "dev_inventory.json")
    report = f"""# Mobvoi RF-controlled DEV validation

Experiment: **`{EXPERIMENT_ID}`**  
Purpose-built MobvoiHotwords benchmark with official speaker-disjoint positive
TRAIN/DEV splits. Both `HiXiaowen` and `NihaoWenwen` are positive; `FREETEXT` is
negative. Negative speaker IDs are incomplete in the publisher metadata.

| Arm | Seed | Health | Selected step | DEV max-frame AUC | Canonical FRR @0.5 FA/h | Canonical observed FA/h | Project FRR @~1 event FA/h | Project observed event FA/h |
|---|---:|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(run_lines)}

DEV FREETEXT exposure is **{float(inventory['negative_hours']):.6f} h**.
Its one-count resolution is
**{float(inventory['one_false_positive_resolution_fa_per_hour']):.6f} FA/h** and
the zero-event `3/T` approximation is
**{float(inventory['zero_event_three_over_t_approximation']):.6f} FA/h**.

## Canonical Mobvoi-style DET

| Arm | Seed | Requested FA/h | Observed FA/h | FP utterances | FRR |
|---|---:|---:|---:|---:|---:|
{chr(10).join(canonical_det_lines)}

## Project event DET

| Arm | Seed | Requested event FA/h | Observed event FA/h | Events | FRR |
|---|---:|---:|---:|---:|---:|
{chr(10).join(project_det_lines)}

## Canonical FRR slices at each seed's 0.5 FA/h threshold

| Arm | Seed | Field | Value | n | FRR |
|---|---:|---|---|---:|---:|
{chr(10).join(slice_lines)}

Age/gender slices use official row-level fields; the release audit found 21/788
positive speaker IDs with inconsistent demographic combinations.

## DEV clip-relative trigger timing

| Arm | Seed | Detected | Trigger p50 from start (s) | Peak p50 from start (s) | Trigger p50 before end (s) | Peak p50 before end (s) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(timing_lines)}

SLR87 has no phrase-end alignment, so these are clip-relative empirical timings.

## Predeclared verdict

- Primary RF verdict: **{verdict['primary_verdict']}**.
- `PIPELINE_VALIDATED`: **{verdict['pipeline_validated']}**.
- ORIGINAL_RF mean canonical FRR: **{float(verdict['arm_a_mean_frr']):.2%}**.
- LONG_RF mean canonical FRR: **{float(verdict['arm_b_mean_frr']):.2%}**.

Canonical Mobvoi semantics permits at most one FP per negative utterance. The
secondary project metric uses causal smoothing=5/refractory=50 and permits multiple
temporal events. Both are **SEGMENTED-UTTERANCE SURROGATE** metrics, not continuous
always-on production FA/hour.

The corpus is child-skewed (72.1% of audited positive speakers age <=12), so this is
not an adult deployment benchmark. DEV selected checkpoints, thresholds, and the
verdict; final DEV quality is therefore optimistic.

No TEST feature cache or model score was created. **TEST SEALED = YES.**
"""
    atomic_write_text(ROOT / "reports" / "mobvoi_validation.md", report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--frontend-stats", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    cache_root = (
        args.cache_root.resolve() if args.cache_root is not None else output / "feature_cache"
    )
    stats_path = (
        args.frontend_stats.resolve()
        if args.frontend_stats is not None
        else output / "frontend_stats" / "train_logmel_stats.npz"
    )
    protocol_path = output / "protocol.json"
    protocol = _read(protocol_path)
    if protocol.get("status") != "READY_FOR_EXACTLY_SIX_RUNS":
        raise RuntimeError("protocol is not ready for the exact six-run suite")
    protocol_sha256 = sha256_file(protocol_path)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if str(device) != str(protocol["compute_freeze"]["device"]):
        raise RuntimeError("runtime device disagrees with the pre-gradient compute freeze")

    verify_frozen_cache_artifacts(
        output=output,
        cache_root=cache_root,
        stats_path=stats_path,
        protocol=protocol,
    )
    stats = FrontendStats.load(stats_path, FrontendConfig())
    train_cache = FeatureCache(cache_root, "train", stats)
    dev_cache = FeatureCache(cache_root, "dev", stats)
    expected_order = [
        {"arm": arm, "seed": seed}
        for arm in ("ORIGINAL_RF", "LONG_RF")
        for seed in TRAINING_SEEDS
    ]
    if protocol["training"]["run_order"] != expected_order:
        raise RuntimeError("protocol run order is not the exact registered 2x3 grid")

    for item in expected_order:
        arm = str(item["arm"])
        seed = int(item["seed"])
        result_path = output / "metrics" / arm.lower() / f"seed_{seed}_result.json"
        if result_path.exists():
            existing = _read(result_path)
            if existing.get("arm") != arm or int(existing.get("seed", -1)) != seed:
                raise RuntimeError("existing completed run has the wrong identity")
            if existing.get("protocol_sha256") != protocol_sha256:
                raise RuntimeError("existing completed run belongs to another protocol")
            print(f"registered run already complete: {arm} seed={seed}", flush=True)
            continue
        dilations = tuple(int(value) for value in protocol["arms"][arm]["dilations"])
        result = train_one_run(
            arm=arm,
            seed=seed,
            dilations=dilations,
            train_cache=train_cache,
            dev_cache=dev_cache,
            output=output,
            protocol_path=protocol_path,
            device=device,
            resume=not args.no_resume,
        )
        print(json.dumps(result), flush=True)

    aggregate = aggregate_results(output)
    write_validation_report(output, aggregate)
    print(json.dumps(aggregate["predeclared_verdict"]), flush=True)


if __name__ == "__main__":
    main()
