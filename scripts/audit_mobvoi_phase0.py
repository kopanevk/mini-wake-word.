#!/usr/bin/env python3
"""Reproduce SLR87 metadata integrity and TRAIN-only RF compatibility checks."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from miniwakeword.checkpoint_diagnostic import CheckpointSelectionConfig
from miniwakeword.evaluation import PostprocessConfig, benchmark_cpu_model
from miniwakeword.frontend import FrontendConfig
from miniwakeword.kanal_controlled import (
    KanalTrainingConfig,
    SamplerConfig,
    write_json,
    write_jsonl,
)
from miniwakeword.mobvoi_phase0 import (
    KEYWORD_NAMES,
    METADATA_GROUPS,
    RF_SECONDS,
    audit_metadata,
    audit_train_audio_sample,
    load_official_metadata,
    projected_extracted_audio_bytes,
    select_phase0_verdict,
    summarize_audio_sample,
    target_policy,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline
from miniwakeword.pooling import pooling_config_by_key
from miniwakeword.data import sha256_file


OFFICIAL_RESOURCES_MD5 = "4a0e92a90f27155f747a0926e3cc62da"
OFFICIAL_AUDIO_MD5 = "fa01b74800c7c50194e4beb9fbc86a32"
CLAUDE_CLAIMS = {
    "p_train": 43_625,
    "p_dev": 7_357,
    "p_test": 21_282,
    "n_train": 130_967,
    "n_dev": 31_173,
    "n_test": 52_177,
    "positive_speakers": {"train": 474, "dev": 78, "test": 236},
}


def file_md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - verification against the publisher's checksum only
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_claims(metadata: dict[str, object]) -> dict[str, object]:
    groups = metadata["metadata_groups"]
    assert isinstance(groups, dict)
    measured_counts = {name: int(groups[name]["rows"]) for name in METADATA_GROUPS}
    measured_speakers = metadata["positive_speakers_by_split"]
    count_deltas = {
        name: measured_counts[name] - int(CLAUDE_CLAIMS[name]) for name in METADATA_GROUPS
    }
    speaker_deltas = {
        split: int(measured_speakers[split]) - count
        for split, count in CLAUDE_CLAIMS["positive_speakers"].items()
    }
    return {
        "claimed_counts": {name: CLAUDE_CLAIMS[name] for name in METADATA_GROUPS},
        "measured_counts": measured_counts,
        "count_deltas": count_deltas,
        "claimed_positive_speakers": CLAUDE_CLAIMS["positive_speakers"],
        "measured_positive_speakers": measured_speakers,
        "speaker_deltas": speaker_deltas,
        "all_claimed_counts_reproduced_exactly": not any(count_deltas.values())
        and not any(speaker_deltas.values()),
    }


def repo_and_model_audit(repo_root: Path) -> dict[str, object]:
    model = CausalKWSBaseline(BaselineConfig())
    frontend = FrontendConfig()
    postprocess = PostprocessConfig()
    paths = [
        "src/miniwakeword/frontend.py",
        "src/miniwakeword/models/baseline.py",
        "src/miniwakeword/pooling.py",
        "src/miniwakeword/checkpoint_diagnostic.py",
        "src/miniwakeword/evaluation.py",
        "src/miniwakeword/kanal_controlled.py",
    ]
    benchmark = benchmark_cpu_model(model, input_frames=59, warmup=100, repetitions=1_000)
    return {
        "reused_components": {
            "frontend": frontend.__dict__,
            "model": BaselineConfig().as_dict(),
            "pooling": pooling_config_by_key("topk_k3").as_dict(),
            "sampler_reference": SamplerConfig().as_dict(),
            "training_recipe_reference": KanalTrainingConfig().as_dict(),
            "checkpoint_selection": CheckpointSelectionConfig().as_dict(),
            "postprocess": postprocess.as_dict(),
        },
        "source_sha256": {path: sha256_file(repo_root / path) for path in paths},
        "efficiency": {
            "parameter_count": model.parameter_count(),
            "raw_fp32_parameter_bytes": model.raw_fp32_parameter_bytes(),
            "estimated_int8_parameter_bytes": model.parameter_count(),
            "mmac_per_second": model.macs_per_second() / 1_000_000.0,
            "receptive_field": model.receptive_field(),
            "algorithmic_receptive_field_latency_ms": RF_SECONDS * 1_000.0,
            "causal_smoothing_lookahead_ms": 0.0,
            "causal_smoothing_evidence_window_ms": postprocess.smoothing_ms,
            "batch1_streaming_like_latest_context_model_forward": benchmark,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources-dir", type=Path, required=True)
    parser.add_argument("--resources-archive", type=Path)
    parser.add_argument("--audio-dir", type=Path)
    parser.add_argument("--audio-prefix", type=Path)
    parser.add_argument("--vad-model", type=Path)
    parser.add_argument("--vad-source-commit", default="76e3dc408eb2a5c655c34e230d2d5459b4439daa")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "mobvoi" / "phase0")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = load_official_metadata(args.resources_dir)
    metadata = audit_metadata(groups, args.resources_dir)
    metadata["claim_reproduction"] = compare_claims(metadata)
    metadata["source"] = {
        "dataset": "MobvoiHotwords / OpenSLR SLR87",
        "official_url": "https://www.openslr.org/87/",
        "license": "Apache License v2.0",
        "official_audio_archive_bytes": 17_869_366_577,
        "official_resources_archive_bytes": 6_398_136,
        "official_audio_archive_md5": OFFICIAL_AUDIO_MD5,
        "official_resources_archive_md5": OFFICIAL_RESOURCES_MD5,
    }
    if args.resources_archive:
        measured_md5 = file_md5(args.resources_archive)
        metadata["source"]["downloaded_resources_archive"] = {
            "path": str(args.resources_archive),
            "bytes": args.resources_archive.stat().st_size,
            "md5": measured_md5,
            "sha256": sha256_file(args.resources_archive),
            "official_md5_match": measured_md5 == OFFICIAL_RESOURCES_MD5,
        }
        if measured_md5 != OFFICIAL_RESOURCES_MD5:
            raise RuntimeError("downloaded resources archive does not match official MD5")
    write_json(args.output_dir / "metadata_audit.json", metadata)

    if not (args.audio_dir and args.audio_prefix and args.vad_model):
        print("Metadata audit complete; audio proxy arguments omitted.")
        return
    vad_model = torch.jit.load(str(args.vad_model), map_location="cpu").eval()
    torch.set_num_threads(1)
    records = audit_train_audio_sample(groups["p_train"], args.audio_dir, vad_model)
    audio_summary = summarize_audio_sample(records)
    official_cells = Counter(
        (
            KEYWORD_NAMES[int(row["keyword_id"])],
            str(row["distance"]),
            str(row["noise_type"]),
            str(row["noise_volume"]),
        )
        for row in groups["p_train"]
    )
    sampled_cells = {
        (
            str(record["keyword"]),
            str(record["distance"]),
            str(record["noise_type"]),
            str(record["noise_volume"]),
        )
        for record in records
    }
    missing_cells = {key: value for key, value in official_cells.items() if key not in sampled_cells}
    audio_summary["selection"]["official_train_condition_cell_count"] = len(official_cells)
    audio_summary["selection"]["covered_official_train_condition_cells"] = len(sampled_cells)
    audio_summary["selection"]["missing_official_train_condition_cells"] = {
        "/".join(key): value for key, value in sorted(missing_cells.items())
    }
    audio_summary["selection"]["official_train_rows_in_missing_cells"] = sum(missing_cells.values())
    audio_summary["bounded_download"] = {
        "kind": "prefix-only range acquisition, not the full archive",
        "bytes": args.audio_prefix.stat().st_size,
        "fraction_of_official_archive": args.audio_prefix.stat().st_size / 17_869_366_577,
        "sha256": sha256_file(args.audio_prefix),
        "full_archive_downloaded": False,
    }
    audio_summary["active_speech_proxy"]["vad_provenance"] = {
        "name": "Silero VAD JIT",
        "upstream_commit": args.vad_source_commit,
        "model_sha256": sha256_file(args.vad_model),
        "model_path": str(args.vad_model),
        "forced_alignment": False,
    }
    audio_summary["disk_projection"] = projected_extracted_audio_bytes(
        records,
        total_positive_utterances=int(metadata["total_positive_rows"]),
        total_negative_utterances=int(metadata["total_negative_rows"]),
    )
    disk_usage = shutil.disk_usage(args.repo_root)
    audio_summary["disk_projection"]["measured_free_space_gib_before_any_full_download"] = (
        disk_usage.free / (1024.0**3)
    )
    verdict = select_phase0_verdict(audio_summary)
    repo_audit = repo_and_model_audit(args.repo_root)

    selected_counts = {
        KEYWORD_NAMES[target]: {
            split: {
                "positive": sum(
                    target_policy(int(row["keyword_id"]), target) == "positive"
                    for row in groups[f"p_{split}"]
                ),
                "excluded_other_wake_word": sum(
                    target_policy(int(row["keyword_id"]), target) == "excluded_other_wake_word"
                    for row in groups[f"p_{split}"]
                ),
                "negative": len(groups[f"n_{split}"]),
            }
            for split in ("train", "dev", "test")
        }
        for target in KEYWORD_NAMES
    }
    phase0 = {
        "status": "STOPPED_BEFORE_GRADIENTS" if verdict["verdict"].startswith("STOP") else "GO",
        "verdict": verdict,
        "metadata_claims_reproduced": metadata["claim_reproduction"],
        "single_target_policy_counts": selected_counts,
        "audio": audio_summary,
        "repository_and_same_model": repo_audit,
        "test_policy": {
            "test_metadata_used_for_integrity_counts_only": True,
            "test_audio_decoded_for_duration_or_vad": False,
            "test_model_scores_computed": False,
            "test_sealed_for_model_development": True,
        },
        "training": {
            "gradients_run": False,
            "checkpoints_created": False,
            "reason": "Phase-0 RF compatibility gate did not pass",
        },
    }
    write_jsonl(args.output_dir / "train_positive_duration_sample.jsonl", records)
    write_json(args.output_dir / "audio_duration_audit.json", audio_summary)
    write_json(args.output_dir / "phase0_summary.json", phase0)
    protocol = {
        "experiment": "mobvoi-same-model-v1",
        "status": "STOPPED_AT_PHASE_B_BEFORE_GRADIENTS",
        "dataset": "MobvoiHotwords / OpenSLR SLR87",
        "phase0_verdict": verdict,
        "target_policy": {
            "one_target_only": True,
            "other_wake_word_role": "excluded from the primary binary experiment",
            "ordinary_n_utterance_role": "negative",
            "selected_target": None,
            "reason_not_frozen": "neither target passed the 605 ms single-output RF gate",
        },
        "same_model": repo_audit["reused_components"],
        "seeds_if_phase0_had_passed": [17, 29, 43],
        "primary_fa_per_hour_if_phase0_had_passed": 1.0,
        "interpretation_gates_if_phase0_had_passed": {
            "STRONG_DATASET_RECOVERY": "mean FRR <= 30% and healthy training in >=2/3 seeds",
            "WORKING_KWS": "mean FRR <= 50% and clear improvement direction versus kanal",
            "PARTIAL_RECOVERY": "substantially better than kanal but mean FRR > 50%",
            "NO_RECOVERY": "FRR remains near the old catastrophic regime",
        },
        "phase_status": {
            "A_repo_and_metadata_audit": "COMPLETE",
            "B_target_duration_rf_audit": "STOP",
            "C_dataset_integration": "NOT_STARTED",
            "D_compute_protocol": "NOT_FROZEN",
            "E_three_seed_training": "NOT_RUN",
            "F_validation_report": "NOT_RUN",
        },
        "test_policy": phase0["test_policy"],
        "segmented_audio_metric_label": "SEGMENTED-AUDIO FA/hour SURROGATE",
        "forbidden_after_stop": [
            "full audio archive download",
            "Mobvoi gradients",
            "Mobvoi checkpoints",
            "DEV threshold selection",
            "TEST model evaluation",
            "architecture changes inside this same-model experiment",
        ],
    }
    protocol_path = args.output_dir.parent / "protocol.json"
    write_json(protocol_path, protocol)
    integrity_paths = [
        args.output_dir / "metadata_audit.json",
        args.output_dir / "audio_duration_audit.json",
        args.output_dir / "train_positive_duration_sample.jsonl",
        args.output_dir / "phase0_summary.json",
        protocol_path,
        args.repo_root / "src" / "miniwakeword" / "mobvoi_phase0.py",
        args.repo_root / "scripts" / "audit_mobvoi_phase0.py",
        args.repo_root / "src" / "miniwakeword" / "frontend.py",
        args.repo_root / "src" / "miniwakeword" / "models" / "baseline.py",
    ]
    external_hashes = {
        "bounded_audio_prefix": sha256_file(args.audio_prefix),
        "vad_model": sha256_file(args.vad_model),
    }
    if args.resources_archive:
        external_hashes["resources_archive"] = sha256_file(args.resources_archive)
    integrity = {
        "phase0_files_sha256": {
            str(path.resolve().relative_to(args.repo_root.resolve())): sha256_file(path)
            for path in integrity_paths
        },
        "external_input_sha256": external_hashes,
    }
    write_json(args.output_dir.parent / "integrity" / "phase0_sha256.json", integrity)
    print(json.dumps({"verdict": verdict["verdict"], "sample_clips": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
