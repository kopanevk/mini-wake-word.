#!/usr/bin/env python3
"""Re-evaluate one checkpoint on frozen VALIDATION only; no TEST/FA access exists here."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.evaluation import (  # noqa: E402
    PostprocessConfig,
    det_curve,
    event_metrics,
    infer_records,
    select_zero_validation_fa_threshold,
    validation_inventory,
    write_det_svg,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="defaults to selected checkpoint in summary.json")
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "baseline" / "metrics" / "evaluation_validation.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assert_frozen_phase1c_inputs(ROOT)
    _, validation_ids = load_phase1c_ids(ROOT)
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        summary_path = ROOT / "artifacts" / "baseline" / "metrics" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint_path = ROOT / summary["selected_checkpoint"]
    metadata = load_metadata(ROOT)
    cached_paths = cache_audio_for_ids(
        validation_ids,
        metadata,
        args.audio_cache,
        allow_download=args.download_missing,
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
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CausalKWSBaseline(BaselineConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state_dict"])
    training_config = TrainingConfig(**payload["training_config"])
    postprocess = PostprocessConfig()
    records = infer_records(
        model,
        make_validation_loader(validation_examples, training_config),
        tau=training_config.tau,
        postprocess=postprocess,
        device=torch.device("cpu"),
    )
    threshold = select_zero_validation_fa_threshold(records)
    curve = det_curve(records, postprocess, threshold)
    selected_metrics = event_metrics(records, threshold, postprocess)
    resolved_checkpoint = checkpoint_path.resolve()
    try:
        checkpoint_display = str(resolved_checkpoint.relative_to(ROOT.resolve()))
    except ValueError:
        checkpoint_display = str(resolved_checkpoint)
    metrics = {
        "scope": "VALIDATION only",
        "checkpoint": checkpoint_display,
        "inventory": validation_inventory(records),
        "postprocess": postprocess.as_dict(),
        "threshold_selection_rule": "nextafter(max validation-negative causal-smoothed probability, +inf)",
        "selected_metrics": selected_metrics,
        "det_curve": curve,
    }
    write_json(args.output, metrics)
    write_json(ROOT / "artifacts" / "baseline" / "metrics" / "validation_det_curve.json", curve)
    write_det_svg(
        curve,
        selected_metrics,
        ROOT / "artifacts" / "baseline" / "figures" / "validation_det.svg",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
