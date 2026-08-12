#!/usr/bin/env python3
"""Train the one frozen Phase 1C standard causal Conv1D baseline for three seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.evaluation import (  # noqa: E402
    PostprocessConfig,
    benchmark_cpu_model,
    det_curve,
    event_metrics,
    infer_records,
    select_zero_validation_fa_threshold,
    validation_inventory,
    write_det_svg,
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
    load_metadata,
    load_phase1c_ids,
    make_validation_loader,
    train_one_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-cache",
        type=Path,
        default=ROOT / "cache" / "frontend_audio",
        help="ignored original-WAV cache",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "baseline",
        help="checkpoint/metrics/figure root",
    )
    parser.add_argument("--download-missing", action="store_true", help="download only missing TRAIN/VALIDATION WAVs")
    parser.add_argument("--download-workers", type=int, default=4)
    return parser.parse_args()


def mean_sample_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> None:
    args = parse_args()
    frozen_hashes = assert_frozen_phase1c_inputs(ROOT)
    train_ids, validation_ids = load_phase1c_ids(ROOT)
    if len(train_ids) != 4_770 or len(validation_ids) != 944:
        raise RuntimeError("unexpected frozen TRAIN/VALIDATION manifest sizes")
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
    if (validation_pre_model_inventory["positive_count"], validation_pre_model_inventory["negative_count"]) != (
        19,
        925,
    ):
        raise RuntimeError(f"unexpected VALIDATION labels: {validation_pre_model_inventory}")

    model_config = BaselineConfig()
    training_config = TrainingConfig()
    postprocess = PostprocessConfig()
    reference_model = CausalKWSBaseline(model_config)
    architecture = {
        "model_config": model_config.as_dict(),
        "receptive_field": reference_model.receptive_field(),
        "parameter_count": reference_model.parameter_count(),
        "raw_fp32_parameter_bytes": reference_model.raw_fp32_parameter_bytes(),
        "serialized_fp32_state_dict_bytes": reference_model.serialized_state_dict_bytes(),
        "macs_per_second": reference_model.macs_per_second(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "metrics" / "validation_inventory.json",
        {
            "computed_before_threshold_selection": True,
            "train": train_inventory,
            "validation": validation_pre_model_inventory,
            "threshold_resolution_warning": (
                "One validation negative event is the minimum non-zero empirical step; "
                "zero observed events must be reported with its Poisson upper bound."
            ),
        },
    )

    seed_results = []
    curves_by_seed = {}
    for seed in PHASE1C_SEEDS:
        print(f"starting deterministic seed {seed}", flush=True)
        checkpoint_path = args.output / "checkpoints" / f"seed_{seed}.pt"

        def report_epoch(metrics: dict[str, object]) -> None:
            print(json.dumps({"seed": seed, **metrics}, ensure_ascii=False), flush=True)

        model, training_result = train_one_seed(
            train_examples=train_examples,
            validation_examples=validation_examples,
            seed=seed,
            checkpoint_path=checkpoint_path,
            frozen_hashes=frozen_hashes,
            model_config=model_config,
            training_config=training_config,
            progress=report_epoch,
        )
        validation_loader = make_validation_loader(validation_examples, training_config)
        records = infer_records(
            model,
            validation_loader,
            tau=training_config.tau,
            postprocess=postprocess,
            device=torch.device("cpu"),
        )
        threshold = select_zero_validation_fa_threshold(records)
        selected_metrics = event_metrics(records, threshold, postprocess)
        inventory_after_inference = validation_inventory(records)
        if selected_metrics["false_activations"] != 0:
            raise RuntimeError("zero-validation-FA threshold rule was violated")
        curve = det_curve(records, postprocess, threshold)
        checkpoint_metrics = training_result["checkpoint_validation_metrics"]
        seed_metrics = {
            "seed": seed,
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_size_bytes": checkpoint_path.stat().st_size,
            "best_epoch": training_result["best_epoch"],
            "epochs_ran": training_result["epochs_ran"],
            "best_validation_balanced_loss": training_result["best_validation_balanced_loss"],
            "validation_clip_metrics": checkpoint_metrics,
            "validation_inventory": inventory_after_inference,
            "threshold_selection_rule": "nextafter(max validation-negative causal-smoothed probability, +inf)",
            "selected_event_metrics": selected_metrics,
        }
        write_json(args.output / "metrics" / f"seed_{seed}.json", seed_metrics)
        write_json(
            args.output / "metrics" / f"history_seed_{seed}.json",
            {"seed": seed, "history": training_result["history"]},
        )
        seed_results.append(seed_metrics)
        curves_by_seed[seed] = curve

    best_seed_result = min(seed_results, key=lambda item: float(item["best_validation_balanced_loss"]))
    best_seed = int(best_seed_result["seed"])
    best_checkpoint = ROOT / str(best_seed_result["checkpoint"])
    best_payload = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    best_model = CausalKWSBaseline(BaselineConfig(**best_payload["model_config"]))
    best_model.load_state_dict(best_payload["model_state_dict"])
    cpu_benchmark = benchmark_cpu_model(best_model)
    selected_curve = curves_by_seed[best_seed]
    selected_metrics = best_seed_result["selected_event_metrics"]
    write_json(args.output / "metrics" / "validation_det_curve.json", selected_curve)
    write_det_svg(selected_curve, selected_metrics, args.output / "figures" / "validation_det.svg")

    aggregate_fields = {
        "validation_balanced_loss": [float(result["best_validation_balanced_loss"]) for result in seed_results],
        "validation_roc_auc": [
            float(result["validation_clip_metrics"]["roc_auc"]) for result in seed_results
        ],
        "validation_average_precision": [
            float(result["validation_clip_metrics"]["average_precision"]) for result in seed_results
        ],
        "validation_frr": [float(result["selected_event_metrics"]["frr"]) for result in seed_results],
        "validation_fa_per_hour": [
            float(result["selected_event_metrics"]["fa_per_hour"]) for result in seed_results
        ],
        "selected_threshold": [
            float(result["selected_event_metrics"]["threshold"]) for result in seed_results
        ],
    }
    summary = {
        "experiment": "phase1c-standard-causal-conv1d-v1",
        "architecture": architecture,
        "training_config": training_config.as_dict(),
        "class_balance": {
            "strategy": "controlled batches",
            "positives_per_batch": training_config.positives_per_batch,
            "negatives_per_batch": training_config.negatives_per_batch,
            "pos_weight": None,
        },
        "seeds": list(PHASE1C_SEEDS),
        "postprocess": postprocess.as_dict(),
        "threshold_selection_scope": "VALIDATION only",
        "validation_inventory": validation_pre_model_inventory,
        "seed_results": seed_results,
        "mean_and_sample_std_across_seeds": {
            key: mean_sample_std(values) for key, values in aggregate_fields.items()
        },
        "selected_seed_by_min_validation_balanced_loss": best_seed,
        "selected_checkpoint": str(best_checkpoint.relative_to(ROOT)),
        "cpu_benchmark": cpu_benchmark,
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "scope_guarantee": "No TEST, FA holdout, or confusable manifest is read by this script.",
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
