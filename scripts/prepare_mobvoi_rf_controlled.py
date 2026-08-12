#!/usr/bin/env python3
"""Prepare and freeze the pre-registered Mobvoi RF-controlled experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend
from miniwakeword.kanal_controlled import atomic_write_text, write_json, write_jsonl
from miniwakeword.mobvoi_cache import (
    FeatureCache,
    RepresentationConfig,
    build_feature_cache,
    read_jsonl,
    represent_waveform,
)
from miniwakeword.mobvoi_data import (
    _read_pcm16_mono,
    audit_train_audio,
    development_manifest_rows,
)
from miniwakeword.mobvoi_phase0 import (
    audit_metadata,
    load_official_metadata,
    sorted_id_sha256,
)
from miniwakeword.mobvoi_rf_controlled import (
    BoundaryAuditConfig,
    EXPERIMENT_ID,
    MobvoiModelConfig,
    MobvoiTrainingConfig,
    ORIGINAL_DILATIONS,
    PROTOCOL_VERSION,
    RFControlledCausalKWS,
    TRAINING_SEEDS,
    amend_v1_protocol,
    benchmark_streaming_steps,
    causal_perturbation_checks,
    empirical_input_support,
    input_lag_support,
    model_arm_summary,
    protocol_amendment_metadata,
)
from miniwakeword.data import sha256_file
from miniwakeword.mobvoi_training import collate_cache_batch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "mobvoi_rf_controlled"
KALDI_COMMIT = "e02e35f0254bb033fab73d1df99fc34123e31d56"
KALDI_COMPUTE_METRICS_BLOB = "695a2ca5f6d6dbfdda6df358d8871844891c8a8d"
KALDI_SCORE_ONLINE_BLOB = "c3a7c60eb467e8cc04247362c321d30f45c63b6b"
SILERO_COMMIT = "76e3dc408eb2a5c655c34e230d2d5459b4439daa"
PROTOCOL_SOURCE_FILES = (
    "src/miniwakeword/frontend.py",
    "src/miniwakeword/models/baseline.py",
    "src/miniwakeword/mobvoi_rf_controlled.py",
    "src/miniwakeword/mobvoi_data.py",
    "src/miniwakeword/mobvoi_metrics.py",
    "src/miniwakeword/mobvoi_cache.py",
    "src/miniwakeword/mobvoi_training.py",
    "scripts/download_mobvoi_archive.py",
    "scripts/extract_mobvoi_development_audio.py",
    "scripts/prepare_mobvoi_rf_controlled.py",
    "scripts/run_mobvoi_rf_controlled.py",
)
AMENDMENT_MUTABLE_SOURCE_FILES = frozenset(
    {
        "src/miniwakeword/mobvoi_rf_controlled.py",
        "scripts/prepare_mobvoi_rf_controlled.py",
    }
)


def _load_rows(path: Path) -> list[dict[str, object]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise RuntimeError(f"invalid official JSON list: {path}")
    return value


def _manifest_from_train_audit(records: list[dict[str, object]]) -> list[dict[str, object]]:
    fields = (
        "utterance_id",
        "label",
        "keyword_id",
        "keyword",
        "speaker_id",
        "distance",
        "angle",
        "noise_type",
        "noise_volume",
        "gender",
        "age",
        "source_split",
        "audio_filename",
        "sample_rate",
        "channels",
        "sample_width_bytes",
        "frame_count",
        "duration_seconds",
    )
    return [{field: record[field] for field in fields} for record in records]


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }


def _current_source_sha256() -> dict[str, str]:
    return {relative: sha256_file(ROOT / relative) for relative in PROTOCOL_SOURCE_FILES}


def _protocol(
    *,
    output: Path,
    resources_dir: Path,
    metadata_summary: dict[str, object],
    train_summary: dict[str, object],
    vad_model: Path,
) -> dict[str, object]:
    rf_design = train_summary["rf_design"]
    assert isinstance(rf_design, dict)
    chosen = rf_design.get("chosen_dilations")
    go = rf_design.get("status") == "GO" and isinstance(chosen, list)
    long_dilations = None if not go else tuple(int(value) for value in chosen)
    arms: dict[str, object] = {
        "ORIGINAL_RF": model_arm_summary(ORIGINAL_DILATIONS),
        "LONG_RF": None if long_dilations is None else model_arm_summary(long_dilations),
    }
    counts = metadata_summary["metadata_groups"]
    assert isinstance(counts, dict)
    training = MobvoiTrainingConfig()
    train_positive = int(counts["p_train"]["rows"])
    train_negative = int(counts["n_train"]["rows"])
    positive_presentations = training.optimizer_steps * training.positives_per_batch
    negative_presentations = training.optimizer_steps * training.negatives_per_batch
    protocol = {
        "experiment_id": EXPERIMENT_ID,
        "version": PROTOCOL_VERSION,
        "amendment": protocol_amendment_metadata(),
        "status": "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK" if go else "STOPPED_BEFORE_GRADIENTS",
        "experimental_questions": [
            "Does the existing compact causal KWS pipeline work in purpose-built high-data speaker-disjoint Mobvoi?",
            "Does a longer, gap-free causal temporal receptive field help?",
        ],
        "source": {
            "dataset": "MobvoiHotwords / OpenSLR SLR87",
            "license": "Apache-2.0",
            "audio_archive_bytes": 17_869_366_577,
            "audio_archive_md5": "fa01b74800c7c50194e4beb9fbc86a32",
            "resources_dir": str(resources_dir),
        },
        "official_split_policy": {
            "splits": ["TRAIN", "DEV", "TEST"],
            "resplit": False,
            "metadata_integrity_sha256": sha256_file(output / "integrity" / "metadata_audit.json"),
            "train_extraction_sha256": sha256_file(
                output / "integrity" / "train_extraction.json"
            ),
            "positive_speaker_disjoint": True,
            "utterance_id_disjoint": True,
            "negative_speaker_ids_incomplete": True,
        },
        "label_policy": {
            "positive_keyword_ids": [0, 1],
            "positive_keywords": ["HiXiaowen", "NihaoWenwen"],
            "negative_keyword_ids": [-1],
            "negative_label": "FREETEXT",
            "retain_keyword_id_for_per_keyword_frr": True,
        },
        "train_only_design_inputs": {
            "audio_audit_sha256": sha256_file(output / "integrity" / "train_audio_audit.jsonl"),
            "summary_sha256": sha256_file(output / "phase0" / "train_audio_summary.json"),
            "silero_commit": SILERO_COMMIT,
            "silero_model_sha256": sha256_file(vad_model),
            "boundary_config": BoundaryAuditConfig().as_dict(),
            "duration_and_active_proxy": train_summary["duration_and_active_proxy"],
            "duration_only_baseline": train_summary["duration_only_baseline"],
            "representation_decision": train_summary["representation_decision"],
            "rf_design": train_summary["rf_design"],
        },
        "frontend": {
            **asdict(FrontendConfig()),
            "native_audio": "16kHz mono PCM16; no resampling",
            "normalization": "Mobvoi TRAIN-only global channel statistics; no per-clip CMVN",
            "cache": "split-specific raw float16 log-Mel shards; TEST never materialized",
        },
        "arms": arms,
        "arm_equality_assertions": {
            "parameters_each": 40_561,
            "macs_per_second_each": 2_018_400,
            "only_difference": "block_dilations and resulting causal cache/RF",
            "no_future_lookahead": True,
        },
        "training": {
            **training.as_dict(),
            "optimizer": "AdamW",
            "lr_after_warmup": "constant 1e-3",
            "checkpoint": "highest DEV max-frame ROC AUC",
            "early_stopping": False,
            "seeds": list(TRAINING_SEEDS),
            "exact_runs": 6,
            "run_order": [
                {"arm": arm, "seed": seed}
                for arm in ("ORIGINAL_RF", "LONG_RF")
                for seed in TRAINING_SEEDS
            ],
            "positive_presentations": positive_presentations,
            "negative_presentations": negative_presentations,
            "presentations_per_train_positive": positive_presentations / train_positive,
            "presentations_per_train_negative": negative_presentations / train_negative,
            "run_health": {
                "escaped_plateau": "minimum appropriate train loss < 0.65",
                "degenerate_policy": (
                    "retain in headline robustness accounting; never silently mix score distributions"
                ),
                "reruns_or_extra_seeds": False,
            },
        },
        "metrics": {
            "primary": {
                "name": "canonical Mobvoi-style FRR @ 0.5 FA/hour",
                "semantics": "at most one FP per negative utterance",
                "official_reference": {
                    "repository": "kaldi-asr/kaldi",
                    "commit": KALDI_COMMIT,
                    "compute_metrics_git_blob": KALDI_COMPUTE_METRICS_BLOB,
                    "compute_metrics_path": "egs/mobvoi/v1/local/compute_metrics.py",
                    "recipe_symlink_path": (
                        "egs/mobvoihotwords/v1/local/compute_metrics.py"
                    ),
                    "score_online_git_blob": KALDI_SCORE_ONLINE_BLOB,
                    "score_online_path": "egs/mobvoi/v1/local/score_online.sh",
                    "negative_exposure": (
                        "sum actual utt2dur after filtering reference text to negatives"
                    ),
                },
            },
            "secondary": {
                "name": "project event FRR @ approximately 1.0 event FA/hour",
                "smoothing_frames": 5,
                "refractory_frames": 50,
                "multiple_events_per_negative_utterance": True,
            },
            "det_fa_per_hour": [0.1, 0.5, 1.0, 2.0, 5.0],
            "exposure_label": "SEGMENTED-UTTERANCE SURROGATE",
        },
        "predeclared_verdicts": {
            "PIPELINE_VALIDATED": "LONG_RF all 3 healthy and mean canonical DEV FRR <=25%",
            "RF_HELPED": "paired mean LONG_RF improvement >=10 pp and direction improves >=2/3 seeds",
            "RF_NOT_NEEDED": "both arms mean canonical DEV FRR <=25% and absolute difference <10 pp",
            "RF_REGRESSION": "LONG_RF mean canonical DEV FRR worse by >=10 pp with healthy runs",
            "PIPELINE_STILL_FAILS": "both arms mean canonical DEV FRR >=60% with healthy runs",
            "OPTIMIZATION_FAILURE": "any degenerate run prevents clean experiment interpretation",
        },
        "dev_policy": {
            "uses": ["checkpoint selection", "threshold selection", "slices", "verdict"],
            "quality_is_optimistic": True,
            "forbidden_for": ["RF selection", "cropping policy", "shortcut repair"],
        },
        "test_policy": {
            "sealed": True,
            "metadata_used_for_integrity_only": True,
            "audio_materialized": False,
            "model_evaluation": False,
        },
        "stop_after_six_dev_runs": True,
        "forbidden_after_experiment": [
            "new RF or dilation",
            "new loss",
            "hard mining",
            "augmentation",
            "extra seed or rerun",
            "automatic TEST evaluation",
        ],
        "runtime_at_freeze": _runtime(),
        "source_sha256": _current_source_sha256(),
    }
    return protocol


def _quantile_row(name: str, summary: dict[str, object]) -> str:
    return "| " + " | ".join(
        [
            name,
            str(summary["count"]),
            *(f"{float(summary[key]):.3f}" for key in ("p10", "p25", "median", "p75", "p90", "p95")),
        ]
    ) + " |"


def _write_reports(output: Path, summary: dict[str, object], protocol: dict[str, object]) -> None:
    duration = summary["duration_and_active_proxy"]
    assert isinstance(duration, dict)
    by_keyword = duration["by_keyword"]
    assert isinstance(by_keyword, dict)
    rows: list[str] = []
    for keyword in ("HiXiaowen", "NihaoWenwen"):
        value = by_keyword[keyword]
        assert isinstance(value, dict)
        rows.append(_quantile_row(f"{keyword} full", value["full_clip_seconds"]))
        rows.append(_quantile_row(f"{keyword} active proxy", value["active_speech_proxy_seconds"]))
    combined = duration["combined_positive_active_speech_proxy_seconds"]
    assert isinstance(combined, dict)
    rows.append(_quantile_row("Combined active proxy", combined))
    active_missing = {
        keyword: int(by_keyword[keyword]["active_speech_proxy_seconds"]["missing"])
        for keyword in ("HiXiaowen", "NihaoWenwen")
    }
    phase0 = f"""# MobvoiHotwords complete TRAIN-only Phase 0 audit

Experiment: **`{EXPERIMENT_ID}`**  
Status: **{protocol['status']}**

This report supersedes the bounded-prefix duration estimate for the new, explicitly
pre-registered two-RF experiment. Both official wake words are positive. All
architecture, representation, and shortcut decisions below use official TRAIN only.

The proxy is the longest contiguous pinned Silero VAD segment. It is not forced
alignment and may include background speech.

| Scope | n | p10 | p25 | p50 | p75 | p90 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Combined-positive p90: **{float(combined['p90']):.3f} s**.
Silero no-segment counts: HiXiaowen **{active_missing['HiXiaowen']}**,
NihaoWenwen **{active_missing['NihaoWenwen']}**; active-proxy quantiles are over
detected segments, with every missing result retained explicitly in the audit JSONL.

Metadata counts and positive speaker splits reproduce exactly. Positive speakers and
utterance IDs are disjoint across official splits. Negative speaker IDs remain
incomplete, and the positive population is child-skewed (72.1% of speakers age <=12
under the modal-speaker audit).

This is a purpose-built Mobvoi wake-word benchmark. Both official wake words are
positive and ordinary `FREETEXT` is negative.

TEST audio was not read. **TEST SEALED = YES.**
"""
    boundary = summary["duration_only_baseline"]
    representation = summary["representation_decision"]
    boundary_report = f"""# Mobvoi boundary-shortcut audit

Scope: **official TRAIN only**. Diagnostic split is deterministic and was frozen
before the full audit.

- Duration-only holdout ROC AUC: **{float(boundary['holdout_roc_auc']):.6f}**.
- Pre-registered trigger: >= 0.70.
- Decision: **{representation['kind']}**.
- Fixed window, if triggered: **{representation['fixed_window_ms']} ms**, end-anchored,
  identically applied to positives and negatives.

Audited distributions include duration, leading/trailing silence, RMS/peak gain,
energy-active span/fraction/components, edge RMS, and digital-zero fraction. Full
machine-readable quantiles are in `phase0/train_audio_summary.json`.

No DEV audio or metadata influenced this decision.
"""
    rf = summary["rf_design"]
    candidate_rows = "\n".join(
        "| ({}) | {:.0f} | {} | {} |".format(
            ",".join(str(value) for value in candidate["dilations"]),
            float(candidate["waveform_span_ms"]),
            candidate["gap_free"],
            candidate["passes_bounds"],
        )
        for candidate in rf["candidate_menu"]
    )
    rf_report = f"""# Mobvoi RF design

Selection source: combined official TRAIN active-speech proxy p90 only.

- TRAIN p90: **{float(rf['combined_train_active_p90_seconds']):.3f} s**.
- Lower bound: **{float(rf['lower_bound_ms']):.1f} ms**.
- Upper bound: **{float(rf['upper_bound_ms']):.1f} ms**.
- Status: **{rf['status']}**.
- Chosen LONG_RF dilations: **{rf['chosen_dilations']}**.
- Chosen waveform span: **{rf['chosen_waveform_span_ms']} ms**.

| Candidate | Span (ms) | Gap-free | Passes bounds |
|---|---:|---|---|
{candidate_rows}

ORIGINAL_RF remains `(1,2,4)`, 59 frontend frames / 605 ms. Every registered
schedule has d1=1 and is tested for complete empirical temporal support. Parameters
and steady-state MAC/s are asserted equal across arms; longer RF adds no future
lookahead, while actual trigger timing is reserved for DEV after protocol freeze.
"""
    stopped = protocol["status"] == "STOPPED_BEFORE_GRADIENTS"
    validation_status = "STOPPED BEFORE GRADIENTS" if stopped else "NOT RUN"
    validation_detail = (
        "The complete TRAIN-only p90 yielded no valid LONG_RF candidate in the "
        "pre-registered menu. DEV was not materialized or used, and the six-run "
        "experiment was not authorized."
        if stopped
        else "The TRAIN-only protocol is frozen; DEV scoring has not run yet."
    )
    validation = f"""# Mobvoi RF-controlled DEV validation

Status: **{validation_status}**  
Protocol: **`{EXPERIMENT_ID}`**  
TEST SEALED: **YES**

{validation_detail}

This purpose-built benchmark defines both `HiXiaowen` and `NihaoWenwen` as positive
and `FREETEXT` as negative. Official positive speakers are split-disjoint; negative
speaker IDs are incomplete. The positive population is child-skewed.

Had training been authorized, DEV would select checkpoints, thresholds, and the
predeclared verdict, making final DEV quality optimistic. Both FA/hour protocols are
segmented-utterance surrogates rather than continuous always-on metrics. No TEST
audio, feature, threshold, or model score was opened.
"""
    atomic_write_text(ROOT / "reports" / "mobvoi_phase0_audit.md", phase0)
    atomic_write_text(ROOT / "reports" / "mobvoi_boundary_shortcut_audit.md", boundary_report)
    atomic_write_text(ROOT / "reports" / "mobvoi_rf_design.md", rf_report)
    atomic_write_text(ROOT / "reports" / "mobvoi_validation.md", validation)


def command_amend_v2(args: argparse.Namespace) -> None:
    """Amend a stopped v1 protocol without opening TRAIN, DEV, or TEST data."""
    output = args.output.resolve()
    v1_path = args.v1_protocol.resolve()
    target = output / "protocol.json"
    if not v1_path.is_file():
        raise FileNotFoundError(f"v1 protocol does not exist: {v1_path}")
    if target.exists() and target.resolve() != v1_path:
        raise RuntimeError(
            "refusing to overwrite an unrelated protocol.json; place the v1 protocol "
            "at the output path or select an empty output directory"
        )

    v1_text = v1_path.read_text(encoding="utf-8")
    value = json.loads(v1_text)
    if not isinstance(value, dict):
        raise RuntimeError("the v1 protocol must be a JSON object")
    v1_sha256 = sha256_file(v1_path)
    amended = amend_v1_protocol(value, v1_protocol_sha256=v1_sha256)

    v1_source_sha256 = value.get("source_sha256")
    if not isinstance(v1_source_sha256, dict) or set(v1_source_sha256) != set(
        PROTOCOL_SOURCE_FILES
    ):
        raise RuntimeError("v1 protocol does not contain the exact frozen source hash set")
    current_source_sha256 = _current_source_sha256()
    unexpectedly_changed = [
        relative
        for relative in PROTOCOL_SOURCE_FILES
        if relative not in AMENDMENT_MUTABLE_SOURCE_FILES
        and v1_source_sha256[relative] != current_source_sha256[relative]
    ]
    if unexpectedly_changed:
        raise RuntimeError(
            "non-amendment experiment sources changed since v1: "
            + ", ".join(unexpectedly_changed)
        )

    snapshot_relative = Path("integrity") / "protocol_v1_stopped_before_gradients.json"
    snapshot = output / snapshot_relative
    if snapshot.exists():
        if sha256_file(snapshot) != v1_sha256:
            raise RuntimeError("existing v1 protocol snapshot has a different SHA-256")
    elif snapshot.resolve() != v1_path:
        atomic_write_text(snapshot, v1_text)
        if sha256_file(snapshot) != v1_sha256:
            raise RuntimeError("v1 protocol snapshot did not preserve the source bytes")

    amendment = amended["amendment"]
    amendment["v1_protocol_snapshot"] = snapshot_relative.as_posix()
    amendment["v1_protocol_snapshot_sha256"] = v1_sha256
    amendment["source_files_allowed_to_change_from_v1"] = sorted(
        AMENDMENT_MUTABLE_SOURCE_FILES
    )
    amendment["source_files_verified_unchanged_from_v1"] = sorted(
        set(PROTOCOL_SOURCE_FILES) - AMENDMENT_MUTABLE_SOURCE_FILES
    )
    amended["source_sha256"] = current_source_sha256
    amended["runtime_at_amendment"] = _runtime()
    write_json(target, amended)
    print(
        json.dumps(
            {
                "experiment_id": amended["experiment_id"],
                "version": amended["version"],
                "status": amended["status"],
                "v1_protocol_sha256": v1_sha256,
                "rf": amended["train_only_design_inputs"]["rf_design"],
            }
        ),
        flush=True,
    )


def command_train_audit(args: argparse.Namespace) -> None:
    if PROTOCOL_VERSION != "v1":
        raise RuntimeError(
            "mobvoi-rf-controlled-v2 is amendment-only: restore the stopped v1 "
            "protocol and run amend-v2 instead of re-reading corpus metadata"
        )
    output = args.output.resolve()
    resources = args.resources_dir.resolve()
    audio = args.audio_dir.resolve()
    vad_path = args.vad_model.resolve()
    groups = load_official_metadata(resources)
    extraction_path = output / "integrity" / "train_extraction.json"
    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    expected_train_count = len(groups["p_train"]) + len(groups["n_train"])
    if not (
        extraction.get("split") == "train"
        and int(extraction.get("requested_official_ids", -1)) == expected_train_count
        and int(extraction.get("extracted_wavs", -1)) == expected_train_count
        and extraction.get("archive_md5") == "fa01b74800c7c50194e4beb9fbc86a32"
        and extraction.get("archive_md5_verified_this_invocation") is True
        and extraction.get("test_extracted") is False
    ):
        raise RuntimeError("TRAIN extraction provenance is missing or not fully verified")
    metadata_summary = audit_metadata(groups, resources)
    write_json(output / "integrity" / "metadata_audit.json", metadata_summary)
    vad_model = torch.jit.load(str(vad_path), map_location="cpu").eval()
    records, summary = audit_train_audio(
        groups["p_train"],
        groups["n_train"],
        audio,
        vad_model,
        vad_batch_size=args.vad_batch_size,
        audio_workers=args.audio_workers,
        progress=lambda message: print(message, flush=True),
    )
    write_jsonl(output / "integrity" / "train_audio_audit.jsonl", records)
    write_json(output / "phase0" / "train_audio_summary.json", summary)
    train_manifest = _manifest_from_train_audit(records)
    write_jsonl(output / "manifests" / "train.jsonl", train_manifest)
    protocol = _protocol(
        output=output,
        resources_dir=resources,
        metadata_summary=metadata_summary,
        train_summary=summary,
        vad_model=vad_path,
    )
    write_json(output / "protocol.json", protocol)
    _write_reports(output, summary, protocol)
    print(json.dumps({"status": protocol["status"], "rf": summary["rf_design"]}), flush=True)


def command_prepare_dev(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK":
        raise RuntimeError("DEV materialization requires a valid frozen TRAIN-only RF decision")
    resources = args.resources_dir.resolve()
    positive = _load_rows(resources / "p_dev.json")
    negative = _load_rows(resources / "n_dev.json")
    extraction = json.loads(
        (output / "integrity" / "dev_extraction.json").read_text(encoding="utf-8")
    )
    train_extraction = json.loads(
        (output / "integrity" / "train_extraction.json").read_text(encoding="utf-8")
    )
    expected_dev_count = len(positive) + len(negative)
    if not (
        extraction.get("split") == "dev"
        and int(extraction.get("requested_official_ids", -1)) == expected_dev_count
        and int(extraction.get("extracted_wavs", -1)) == expected_dev_count
        and extraction.get("archive_md5") == "fa01b74800c7c50194e4beb9fbc86a32"
        and extraction.get("archive_path") == train_extraction.get("archive_path")
        and extraction.get("test_extracted") is False
    ):
        raise RuntimeError("DEV extraction provenance disagrees with official metadata")
    manifest = development_manifest_rows(
        "dev",
        positive,
        negative,
        args.audio_dir.resolve(),
        progress=lambda message: print(message, flush=True),
    )
    write_jsonl(output / "manifests" / "dev.jsonl", manifest)
    negative_rows = [row for row in manifest if int(row["label"]) == 0]
    hours = sum(float(row["duration_seconds"]) for row in negative_rows) / 3_600.0
    inventory = {
        "positive_count": sum(int(row["label"]) == 1 for row in manifest),
        "negative_count": len(negative_rows),
        "negative_hours": hours,
        "one_false_positive_resolution_fa_per_hour": 1.0 / hours,
        "zero_event_three_over_t_approximation": 3.0 / hours,
        "metric_label": "SEGMENTED-UTTERANCE SURROGATE",
        "test_audio_materialized": False,
    }
    write_json(output / "manifests" / "dev_inventory.json", inventory)
    print(json.dumps(inventory), flush=True)


def command_rf_tests(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK":
        raise RuntimeError("RF tests are permitted only before the compute freeze and gradients")
    arms = protocol["arms"]
    if arms["LONG_RF"] is None:
        raise RuntimeError("LONG_RF was not selected; RF tests cannot create a training authorization")
    results: dict[str, object] = {}
    torch.manual_seed(101)
    for arm in ("ORIGINAL_RF", "LONG_RF"):
        dilations = tuple(int(value) for value in arms[arm]["dilations"])
        model = RFControlledCausalKWS(MobvoiModelConfig(block_dilations=dilations)).eval()
        inputs = torch.randn(2, 40, 311)
        with torch.no_grad():
            offline = model(inputs)
            streaming = model.streaming_forward(inputs)
        maximum_error = float(torch.max(torch.abs(offline - streaming)).item())
        empirical = empirical_input_support(model)
        analytical = input_lag_support(dilations)
        perturbation = causal_perturbation_checks(model)
        results[arm] = {
            **model_arm_summary(dilations),
            "analytical_support_count": len(analytical),
            "empirical_support_count": len(empirical),
            "support_exact_match": empirical == analytical,
            "support_has_no_holes": analytical == frozenset(range(len(analytical))),
            **perturbation,
            "offline_streaming_max_abs_error": maximum_error,
            "offline_streaming_pass_at_1e_5": maximum_error <= 1e-5,
            "cpu_streaming_step_benchmark": benchmark_streaming_steps(model),
        }
    write_json(output / "rf_tests" / "results.json", results)
    write_json(
        output / "streaming_benchmark" / "results.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "benchmark_scope": "cached single-frame streaming inference on CPU",
            "runtime": _runtime(),
            "torch_cpu_threads": torch.get_num_threads(),
            "arms": {
                arm: results[arm]["cpu_streaming_step_benchmark"]
                for arm in ("ORIGINAL_RF", "LONG_RF")
            },
        },
    )
    print(json.dumps(results), flush=True)


def _representation_from_protocol(protocol: dict[str, object]) -> RepresentationConfig:
    value = protocol["train_only_design_inputs"]["representation_decision"]
    return RepresentationConfig(
        kind=str(value["kind"]),
        fixed_window_ms=(
            None if value["fixed_window_ms"] is None else int(value["fixed_window_ms"])
        ),
    )


def command_benchmark_frontend(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK":
        raise RuntimeError("frontend benchmark requires a valid TRAIN-only protocol")
    rows = read_jsonl(output / "manifests" / "train.jsonl")
    sample_count = min(args.utterances, len(rows))
    if sample_count <= 0:
        raise ValueError("frontend benchmark subset must be non-empty")
    indices = np.linspace(0, len(rows) - 1, num=sample_count, dtype=np.int64)
    indices = np.unique(indices)
    selected = [rows[int(index)] for index in indices]
    frontend = LogMelFrontend(FrontendConfig())
    representation = _representation_from_protocol(protocol)
    audio_root = args.audio_dir.resolve()
    represented_seconds = 0.0
    produced_frames = 0
    started = time.monotonic()
    for row in selected:
        waveform, _ = _read_pcm16_mono(audio_root / str(row["audio_filename"]))
        represented = represent_waveform(waveform, representation)
        features = frontend(represented, 16_000, normalize=False)
        represented_seconds += represented.size / 16_000.0
        produced_frames += features.shape[0]
    elapsed = time.monotonic() - started
    presentations = MobvoiTrainingConfig().optimizer_steps * 64 * 6
    benchmark = {
        "scope": "deterministic evenly-spaced official TRAIN subset; WAV read + representation + log-Mel",
        "subset_utterances": len(selected),
        "subset_utterance_id_sha256_sorted": sorted_id_sha256(
            [str(row["utterance_id"]) for row in selected]
        ),
        "wall_time_seconds": elapsed,
        "utterances_per_second": len(selected) / max(elapsed, 1e-9),
        "represented_audio_seconds": represented_seconds,
        "frontend_processing_x_realtime": represented_seconds / max(elapsed, 1e-9),
        "produced_logmel_frames": produced_frames,
        "projected_single_full_train_pass_seconds": (
            elapsed * len(rows) / len(selected)
        ),
        "six_run_training_presentations": presentations,
        "presentations_per_unique_train_utterance": presentations / len(rows),
        "decision": "PRECOMPUTE_SPLIT_SPECIFIC_FLOAT16_SHARDS",
        "decision_reason": (
            "six fixed runs would repeat frontend work many times; one raw float16 "
            "log-Mel copy is normalized lazily from TRAIN-only statistics"
        ),
        "test_materialized": False,
    }
    write_json(output / "integrity" / "frontend_subset_benchmark.json", benchmark)
    print(json.dumps(benchmark), flush=True)


def command_build_cache(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK":
        raise RuntimeError("cache build requires a valid pre-gradient TRAIN-only protocol")
    frontend_benchmark_path = output / "integrity" / "frontend_subset_benchmark.json"
    if not frontend_benchmark_path.is_file():
        raise RuntimeError("run the deterministic frontend subset benchmark before caching")
    split = args.split
    summary = build_feature_cache(
        split=split,
        manifest_path=output / "manifests" / f"{split}.jsonl",
        audio_dir=args.audio_dir.resolve(),
        output_dir=output / "feature_cache",
        representation=_representation_from_protocol(protocol),
        train_stats_path=(
            None
            if split == "train"
            else output / "frontend_stats" / "train_logmel_stats.npz"
        ),
        shard_mib=args.shard_mib,
        progress=lambda message: print(message, flush=True),
    )
    print(json.dumps(summary), flush=True)


@torch.no_grad()
def _forward_benchmark(
    model: RFControlledCausalKWS,
    inputs: torch.Tensor,
    repetitions: int,
) -> dict[str, float | int]:
    if repetitions <= 0:
        raise ValueError("benchmark repetitions must be positive")
    model.eval()
    device = next(model.parameters()).device

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(10):
        model(inputs)
    synchronize()
    timings: list[float] = []
    for _ in range(repetitions):
        synchronize()
        started = time.perf_counter_ns()
        model(inputs)
        synchronize()
        timings.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return {
        "repetitions": repetitions,
        "batch_size": inputs.shape[0],
        "input_frames": inputs.shape[-1],
        "p50_ms": statistics.median(timings),
        "p95_ms": float(np.quantile(timings, 0.95)),
    }


def command_finalize(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_AWAITING_CACHE_AND_COMPUTE_BENCHMARK":
        raise RuntimeError("protocol can be compute-finalized exactly once")
    train_summary_path = output / "feature_cache" / "train" / "summary.json"
    dev_summary_path = output / "feature_cache" / "dev" / "summary.json"
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    rf_path = output / "rf_tests" / "results.json"
    rf_results = json.loads(rf_path.read_text(encoding="utf-8"))
    for arm in ("ORIGINAL_RF", "LONG_RF"):
        result = rf_results[arm]
        if not (
            result["support_exact_match"]
            and result["support_has_no_holes"]
            and result["offline_streaming_pass_at_1e_5"]
            and not result["outside_rf_influence"]
            and not result["future_influence"]
        ):
            raise RuntimeError(f"{arm} failed the mandatory pre-gradient RF tests")

    stats_path = output / "frontend_stats" / "train_logmel_stats.npz"
    stats = FrontendStats.load(stats_path, FrontendConfig())
    train_cache = FeatureCache(output / "feature_cache", "train", stats)
    dev_cache = FeatureCache(output / "feature_cache", "dev", stats)
    train_batch = collate_cache_batch(train_cache, list(range(64)))
    dev_batch = collate_cache_batch(dev_cache, list(range(min(256, len(dev_cache)))))
    torch.set_num_threads(args.cpu_threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for compute freeze but is unavailable")
    arm_benchmarks: dict[str, object] = {}
    for arm in ("ORIGINAL_RF", "LONG_RF"):
        dilations = tuple(int(value) for value in protocol["arms"][arm]["dilations"])
        model = RFControlledCausalKWS(MobvoiModelConfig(block_dilations=dilations)).to(device).eval()
        arm_benchmarks[arm] = {
            "train_batch_forward_only": _forward_benchmark(
                model, train_batch["inputs"].to(device), args.repetitions
            ),
            "dev_batch_forward_only": _forward_benchmark(
                model, dev_batch["inputs"].to(device), args.repetitions
            ),
        }
    training = MobvoiTrainingConfig()
    train_forward_p50 = max(
        float(arm_benchmarks[arm]["train_batch_forward_only"]["p50_ms"])
        for arm in ("ORIGINAL_RF", "LONG_RF")
    )
    dev_forward_p50 = max(
        float(arm_benchmarks[arm]["dev_batch_forward_only"]["p50_ms"])
        for arm in ("ORIGINAL_RF", "LONG_RF")
    )
    estimated_train_step_ms = train_forward_p50 * 3.2
    evaluations_per_run = training.optimizer_steps // training.dev_every_steps
    dev_batches = int(math.ceil(len(dev_cache) / 256))
    estimated_run_seconds = (
        training.optimizer_steps * estimated_train_step_ms
        + evaluations_per_run * dev_batches * dev_forward_p50
    ) / 1_000.0
    compute = {
        "device": str(device),
        "cpu_threads": args.cpu_threads,
        "forward_only_benchmarks": arm_benchmarks,
        "planning_heuristic": (
            "optimizer-step estimate = 3.2x measured batch-64 forward; "
            "quality-independent and frozen before gradients"
        ),
        "estimated_train_step_ms": estimated_train_step_ms,
        "estimated_dev_evaluations_per_run": evaluations_per_run,
        "estimated_dev_batches_per_evaluation": dev_batches,
        "estimated_seconds_per_run": estimated_run_seconds,
        "estimated_hours_six_runs": estimated_run_seconds * 6 / 3_600.0,
        "optimizer_steps_per_run": training.optimizer_steps,
        "positive_presentations_per_run": training.optimizer_steps
        * training.positives_per_batch,
        "negative_presentations_per_run": training.optimizer_steps
        * training.negatives_per_batch,
        "note": "planning estimate, not a measured completed-run duration",
    }
    protocol["feature_cache_provenance"] = {
        "frontend_subset_benchmark_sha256": sha256_file(
            output / "integrity" / "frontend_subset_benchmark.json"
        ),
        "train_summary_sha256": sha256_file(train_summary_path),
        "dev_summary_sha256": sha256_file(dev_summary_path),
        "train": train_summary,
        "dev": dev_summary,
        "frontend_stats_sha256": sha256_file(stats_path),
        "test_materialized": False,
    }
    protocol["rf_tests_sha256"] = sha256_file(rf_path)
    protocol["compute_freeze"] = compute
    protocol["status"] = "READY_FOR_EXACTLY_SIX_RUNS"
    write_json(protocol_path, protocol)
    print(json.dumps(compute), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    subparsers = parser.add_subparsers(dest="command", required=True)

    amend = subparsers.add_parser(
        "amend-v2",
        help="amend a frozen stopped v1 protocol without reading corpus data",
    )
    amend.add_argument("--v1-protocol", type=Path, required=True)
    amend.set_defaults(function=command_amend_v2)

    train = subparsers.add_parser("train-audit")
    train.add_argument("--resources-dir", type=Path, required=True)
    train.add_argument("--audio-dir", type=Path, required=True)
    train.add_argument("--vad-model", type=Path, required=True)
    train.add_argument("--vad-batch-size", type=int, default=64)
    train.add_argument("--audio-workers", type=int, default=8)
    train.set_defaults(function=command_train_audit)

    dev = subparsers.add_parser("prepare-dev")
    dev.add_argument("--resources-dir", type=Path, required=True)
    dev.add_argument("--audio-dir", type=Path, required=True)
    dev.set_defaults(function=command_prepare_dev)

    rf_tests = subparsers.add_parser("rf-tests")
    rf_tests.set_defaults(function=command_rf_tests)

    frontend_benchmark = subparsers.add_parser("benchmark-frontend")
    frontend_benchmark.add_argument("--audio-dir", type=Path, required=True)
    frontend_benchmark.add_argument("--utterances", type=int, default=1_024)
    frontend_benchmark.set_defaults(function=command_benchmark_frontend)

    cache = subparsers.add_parser("build-cache")
    cache.add_argument("--split", choices=("train", "dev"), required=True)
    cache.add_argument("--audio-dir", type=Path, required=True)
    cache.add_argument("--shard-mib", type=int, default=1_024)
    cache.set_defaults(function=command_build_cache)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--cpu-threads", type=int, default=4)
    finalize.add_argument("--repetitions", type=int, default=50)
    finalize.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    finalize.set_defaults(function=command_finalize)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
