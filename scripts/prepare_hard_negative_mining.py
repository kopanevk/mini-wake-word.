#!/usr/bin/env python3
"""Mine and freeze one deterministic TRAIN-only hard-negative pool before gradients."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.data import cached_audio_path, load_wav, sha256_file  # noqa: E402
from miniwakeword.evaluation import PostprocessConfig, temporal_logits_to_smoothed_probabilities  # noqa: E402
from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend  # noqa: E402
from miniwakeword.hard_negative_mining import (  # noqa: E402
    EXPERIMENT,
    HARD_FRACTION,
    HARD_NEGATIVES_PER_BATCH,
    MATERIAL_REGRESSION_PP,
    RANDOM_NEGATIVES_PER_BATCH,
    STRONG_SUCCESS_MAX_FRR,
    SUCCESS_IMPROVEMENT_PP,
    aggregate_rank_hardness,
    audit_negative_row,
)
from miniwakeword.kanal_controlled import (  # noqa: E402
    CheckpointConfig,
    KanalTrainingConfig,
    TARGET_FORMS,
    TRAINING_SEEDS,
    atomic_write_text,
    collate_features,
    pool_topk,
    read_jsonl,
    write_json,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.training import set_deterministic_runtime  # noqa: E402


SOURCE_ROOT = ROOT / "artifacts" / "kanal_controlled"
DEFAULT_OUTPUT = ROOT / "artifacts" / "hard_negative_mining"
DEVELOPMENT_TRAIN = SOURCE_ROOT / "splits" / "development_train.jsonl"
DEVELOPMENT_VALIDATION = SOURCE_ROOT / "splits" / "development_validation.jsonl"
FRONTEND_STATS = SOURCE_ROOT / "frontend_stats" / "train_logmel_stats.npz"
SOURCE_SUMMARY = SOURCE_ROOT / "metrics" / "summary.json"

PRIOR_IMMUTABLE_FILES = (
    "artifacts/kanal_controlled/protocol.json",
    "artifacts/kanal_controlled/protocol.sha256",
    "artifacts/kanal_controlled/frontend_stats/train_logmel_stats.npz",
    "artifacts/kanal_controlled/frontend_stats/summary.json",
    "artifacts/kanal_controlled/splits/development_train.jsonl",
    "artifacts/kanal_controlled/splits/development_validation.jsonl",
    "artifacts/kanal_controlled/splits/train_positive_ids.txt",
    "artifacts/kanal_controlled/splits/train_negative_ids.txt",
    "artifacts/kanal_controlled/splits/validation_positive_ids.txt",
    "artifacts/kanal_controlled/splits/validation_negative_ids.txt",
    "artifacts/kanal_controlled/clean/checkpoints/seed_17.pt",
    "artifacts/kanal_controlled/clean/checkpoints/seed_29.pt",
    "artifacts/kanal_controlled/clean/checkpoints/seed_43.pt",
    "artifacts/kanal_controlled/clean/metrics/history_seed_17.json",
    "artifacts/kanal_controlled/clean/metrics/history_seed_29.json",
    "artifacts/kanal_controlled/clean/metrics/history_seed_43.json",
    "artifacts/kanal_controlled/clean/metrics/seed_17.json",
    "artifacts/kanal_controlled/clean/metrics/seed_29.json",
    "artifacts/kanal_controlled/clean/metrics/seed_43.json",
    "artifacts/kanal_controlled/metrics/summary.json",
    "reports/kanal_split_design.md",
    "reports/kanal_clean_vs_augmented.md",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def verify_source_scope(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if len(rows) != 4_905 or sum(int(row["label"]) for row in rows) != 267:
        raise RuntimeError("frozen TRAIN snapshot count changed")
    if any(str(row["source_split"]) == "test" or str(row["split"]) == "test" for row in rows):
        raise RuntimeError("protocol violation: upstream TEST row entered mining")
    ids = [str(row["utterance_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate TRAIN ID")
    negatives = [row for row in rows if int(row["label"]) == 0]
    if len(negatives) != 4_638:
        raise RuntimeError("frozen TRAIN-negative count changed")
    return negatives


def materialize_negative_features(
    rows: list[dict[str, object]],
    audio_cache: Path,
) -> list[tuple[dict[str, object], np.ndarray]]:
    stats = FrontendStats.load(FRONTEND_STATS, FrontendConfig())
    if stats.train_manifest_sha256 != sha256_file(DEVELOPMENT_TRAIN):
        raise RuntimeError("TRAIN-only frontend statistics do not match frozen TRAIN")
    frontend = LogMelFrontend(FrontendConfig(), stats)
    result: list[tuple[dict[str, object], np.ndarray]] = []
    for index, row in enumerate(rows, 1):
        path = cached_audio_path(audio_cache, row)
        if not path.exists():
            raise FileNotFoundError(f"missing frozen development WAV: {path}")
        waveform, sample_rate = load_wav(path)
        if sample_rate != 16_000:
            raise RuntimeError(f"unexpected sample rate: {row['utterance_id']}")
        mono = waveform.mean(axis=0, dtype=np.float32)
        duration = mono.size / sample_rate
        if not math.isclose(duration, float(row["duration"]), rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(f"duration mismatch: {row['utterance_id']}")
        result.append((row, frontend(mono, sample_rate, normalize=True)))
        if index % 500 == 0 or index == len(rows):
            print(f"materialized TRAIN negatives: {index}/{len(rows)}", flush=True)
    return result


def clean_checkpoint_inventory() -> tuple[dict[int, dict[str, object]], dict[str, object]]:
    summary = json.loads(SOURCE_SUMMARY.read_text(encoding="utf-8"))
    if summary.get("verdict", {}).get("pipeline_verdict") != "PIPELINE_FAILURE":
        raise RuntimeError("unexpected frozen controlled verdict")
    clean = {
        int(result["seed"]): result
        for result in summary["run_results"]
        if result["arm"] == "CLEAN_BASELINE"
    }
    if tuple(sorted(clean)) != TRAINING_SEEDS:
        raise RuntimeError("frozen CLEAN seed matrix changed")
    for seed, result in clean.items():
        path = ROOT / str(result["checkpoint"])
        actual = sha256_file(path)
        if actual != str(result["checkpoint_sha256"]):
            raise RuntimeError(f"CLEAN checkpoint hash mismatch: seed {seed}")
    return clean, summary


def score_train_negatives(
    materialized: list[tuple[dict[str, object], np.ndarray]],
    clean: dict[int, dict[str, object]],
    batch_size: int,
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, dict[str, float]]]]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    raw_scores: dict[int, dict[str, float]] = {}
    all_scores: dict[int, dict[str, dict[str, float]]] = {}
    for seed in TRAINING_SEEDS:
        set_deterministic_runtime(seed, KanalTrainingConfig().torch_threads)
        checkpoint_path = ROOT / str(clean[seed]["checkpoint"])
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("arm") != "CLEAN_BASELINE" or int(payload.get("seed", -1)) != seed:
            raise RuntimeError(f"invalid CLEAN checkpoint identity: seed {seed}")
        model = CausalKWSBaseline(BaselineConfig()).cpu()
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        per_seed: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for start in range(0, len(materialized), batch_size):
                selected = materialized[start : start + batch_size]
                examples = []
                features = []
                for row, feature in selected:
                    # A tiny duck-typed object is insufficient because collate
                    # accesses several fields; use the frozen WaveExample.
                    from miniwakeword.kanal_controlled import WaveExample

                    examples.append(
                        WaveExample(
                            utterance_id=str(row["utterance_id"]),
                            transcription=str(row["transcription"]),
                            normalized_transcription=str(row["normalized_transcription"]),
                            tokens=tuple(str(token) for token in row["tokens"]),
                            target_forms_present=(),
                            target_position="none",
                            label=0,
                            duration_seconds=float(row["duration"]),
                            audio_path=str(cached_audio_path(ROOT / "cache" / "frontend_audio", row)),
                            sample_rate=16_000,
                            clean_features=feature,
                        )
                    )
                    features.append(feature)
                batch = collate_features(examples, features)
                temporal = model(batch["inputs"])
                valid_lengths = model.output_lengths(batch["input_lengths"])
                pooled = pool_topk(temporal, valid_lengths, top_k=3)
                for item_index, utterance_id in enumerate(batch["utterance_ids"]):
                    valid = int(valid_lengths[item_index].item())
                    logits = temporal[item_index, 0, :valid].cpu().numpy().astype(np.float32)
                    smoothed = temporal_logits_to_smoothed_probabilities(logits, PostprocessConfig())
                    per_seed[str(utterance_id)] = {
                        "max_temporal_logit": float(logits.max()),
                        "topk_pooled_logit": float(pooled[item_index].item()),
                        "max_smoothed_probability": float(smoothed.max()),
                    }
        if len(per_seed) != len(materialized):
            raise RuntimeError("incomplete TRAIN-negative scoring")
        raw_scores[seed] = {
            utterance_id: values["max_temporal_logit"] for utterance_id, values in per_seed.items()
        }
        all_scores[seed] = per_seed
        print(f"scored TRAIN negatives with CLEAN seed={seed}: {len(per_seed)}", flush=True)
    return raw_scores, all_scores


def main() -> None:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty pre-gradient output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(DEVELOPMENT_TRAIN)
    negatives = verify_source_scope(rows)
    clean, source_summary = clean_checkpoint_inventory()
    materialized = materialize_negative_features(negatives, args.audio_cache)
    raw_scores, all_scores = score_train_negatives(materialized, clean, args.batch_size)
    ranked = aggregate_rank_hardness(raw_scores)
    row_by_id = {str(row["utterance_id"]): row for row in negatives}

    audited: list[dict[str, object]] = []
    eligible: list[dict[str, object]] = []
    suspects: list[dict[str, object]] = []
    for ranked_row in ranked:
        utterance_id = str(ranked_row["utterance_id"])
        row = row_by_id[utterance_id]
        audit = audit_negative_row(row)
        combined = {
            **ranked_row,
            "transcript": str(row["transcription"]),
            "normalized_transcript": str(row["normalized_transcription"]),
            "tokens": list(row["tokens"]),
            "duration_seconds": float(row["duration"]),
            "audit": {
                "status": audit.status,
                "category": audit.category,
                "reason": audit.reason,
                "eligible": audit.eligible,
            },
            "per_seed_inference": {
                str(seed): all_scores[seed][utterance_id] for seed in TRAINING_SEEDS
            },
        }
        audited.append(combined)
        (eligible if audit.eligible else suspects).append(combined)

    hard_count = math.ceil(HARD_FRACTION * len(negatives))
    if len(eligible) < hard_count:
        raise RuntimeError("label audit left too few eligible hard negatives")
    hard = eligible[:hard_count]
    hard_ids = [str(row["utterance_id"]) for row in hard]
    scores_path = args.output / "train_negative_scores.jsonl"
    hard_path = args.output / "hard_negative_pool.jsonl"
    hard_ids_path = args.output / "hard_negative_pool_ids.txt"
    atomic_write_text(
        scores_path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in audited),
    )
    atomic_write_text(
        hard_path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in hard),
    )
    atomic_write_text(hard_ids_path, "\n".join(hard_ids) + "\n")

    category_counts = Counter(str(row["audit"]["category"]) for row in hard)
    token_counts: Counter[str] = Counter()
    for row in hard:
        token_counts.update(str(token) for token in row["tokens"])
    audit_summary = {
        "scope": "frozen TRAIN_NEGATIVE transcripts only",
        "total_train_negatives": len(negatives),
        "eligible": len(eligible),
        "label_suspects_excluded": len(suspects),
        "suspects": suspects,
        "hard_negative_count": hard_count,
        "hard_fraction_of_all_train_negatives": hard_count / len(negatives),
        "hardness_threshold": {
            "aggregate_rank_hardness": hard[-1]["aggregate_rank_hardness"],
            "mean_max_temporal_logit_tiebreak": hard[-1]["mean_max_temporal_logit"],
        },
        "hard_category_counts": dict(category_counts),
        "telekanal_count": category_counts["FROZEN_NON_TARGET_TELEKANAL_COMPOUND"],
        "telekanal_percentage": 100.0 * category_counts["FROZEN_NON_TARGET_TELEKANAL_COMPOUND"] / hard_count,
        "top_tokens": token_counts.most_common(30),
        "target_definition_changed": False,
        "transcript_only_limitation": "waveform/transcript agreement cannot be established without a new human audio audit",
    }
    write_json(args.output / "label_audit.json", audit_summary)

    prior_hashes = {relative: sha256_file(ROOT / relative) for relative in PRIOR_IMMUTABLE_FILES}
    source_protocol = json.loads((SOURCE_ROOT / "protocol.json").read_text(encoding="utf-8"))
    source_protocol_sha = sha256_file(SOURCE_ROOT / "protocol.json")
    if source_protocol_sha != (SOURCE_ROOT / "protocol.sha256").read_text(encoding="utf-8").strip():
        raise RuntimeError("source controlled protocol hash mismatch")

    new_code_files = (
        "src/miniwakeword/hard_negative_mining.py",
        "scripts/prepare_hard_negative_mining.py",
        "scripts/run_hard_negative_mining.py",
        "tests/test_hard_negative_mining.py",
    )
    frozen_inputs = {
        **prior_hashes,
        **{relative: sha256_file(ROOT / relative) for relative in new_code_files},
        "artifacts/hard_negative_mining/train_negative_scores.jsonl": sha256_file(scores_path),
        "artifacts/hard_negative_mining/hard_negative_pool.jsonl": sha256_file(hard_path),
        "artifacts/hard_negative_mining/hard_negative_pool_ids.txt": sha256_file(hard_ids_path),
        "artifacts/hard_negative_mining/label_audit.json": sha256_file(args.output / "label_audit.json"),
    }
    baseline_results = [
        result for result in source_summary["run_results"] if result["arm"] == "CLEAN_BASELINE"
    ]
    validation_hours = float(baseline_results[0]["primary_operating_point"]["negative_hours"])
    actual_primary = 3.0 / validation_hours
    protocol = {
        "experiment": EXPERIMENT,
        "status": "FROZEN_BEFORE_HARD_NEGATIVE_GRADIENTS",
        "post_hoc_hypothesis_driven": True,
        "preserved_original_result": {
            "protocol_sha256": source_protocol_sha,
            "verdict": "PIPELINE_FAILURE",
            "clean_mean_primary_frr": source_summary["aggregate"]["CLEAN_BASELINE"]["primary_frr"],
            "clean_mean_max_frame_roc_auc": source_summary["aggregate"]["CLEAN_BASELINE"]["max_frame_roc_auc"],
            "baseline_reuse": "no RANDOM_NEGATIVE_BASELINE retraining; original CLEAN checkpoints/metrics reused after exact hash checks",
        },
        "target": source_protocol["target"],
        "split": {
            "train_snapshot": "artifacts/kanal_controlled/splits/development_train.jsonl",
            "validation_snapshot": "artifacts/kanal_controlled/splits/development_validation.jsonl",
            "train_positive_count": 267,
            "train_negative_count": 4_638,
            "validation_positive_count": 57,
            "validation_negative_count": 3_225,
            "strict_scope_guard": "zero upstream TEST rows; sealed manifests have no runtime read path",
        },
        "frontend": source_protocol["frontend"],
        "frontend_stats": {
            "path": "artifacts/kanal_controlled/frontend_stats/train_logmel_stats.npz",
            "sha256": sha256_file(FRONTEND_STATS),
            "scope": "unchanged original TRAIN-only statistics",
        },
        "model": source_protocol["model"],
        "objective": source_protocol["objective"],
        "optimizer": source_protocol["optimizer"],
        "training": source_protocol["training"],
        "checkpoint_selection": source_protocol["checkpoint_selection"],
        "postprocess": source_protocol["postprocess"],
        "augmentation": "NONE",
        "mining": {
            "source": "TRAIN_NEGATIVE only",
            "scoring_models": {
                str(seed): {
                    "checkpoint": clean[seed]["checkpoint"],
                    "sha256": clean[seed]["checkpoint_sha256"],
                }
                for seed in TRAINING_SEEDS
            },
            "per_model_score": "max valid raw temporal logit",
            "aggregate": "mean empirical descending-rank percentile across seeds 17/29/43",
            "tie_break": "mean raw max temporal logit descending, then utterance_id ascending",
            "hard_pool_rule": "top ceil(10% * all 4638 TRAIN negatives) among label-audit-eligible rows",
            "hard_fraction": HARD_FRACTION,
            "hard_count": hard_count,
            "hardness_threshold": audit_summary["hardness_threshold"],
            "label_suspect_count": len(suspects),
            "single_stage_only": True,
        },
        "sampler": {
            "batch_size": 64,
            "positive_slots": 32,
            "random_train_negative_source_slots": RANDOM_NEGATIVES_PER_BATCH,
            "hard_negative_source_slots": HARD_NEGATIVES_PER_BATCH,
            "random_component_pool": "all TRAIN_NEGATIVE; incidental hard IDs remain random-source slots",
            "hard_component_pool": "frozen HARD_NEGATIVE_POOL",
            "positive_policy": "bit-identical original positive order: all 267 once then minimal fill to 288",
            "epoch_batches": 9,
        },
        "seeds": list(TRAINING_SEEDS),
        "runs": {
            "reused_random_baseline": 3,
            "new_hard_negative_training": 3,
            "new_runs_total": 3,
            "no_sweep": True,
        },
        "evaluation": {
            "scope": "same untouched VALIDATION only",
            "primary_requested_budget_fa_per_hour": 1.0,
            "primary_actual_fa_per_hour": actual_primary,
            "primary_allowed_events": 3,
            "threshold_rule": source_protocol["evaluation"]["primary_operating_point"]["threshold_rule"],
            "det_requested_budgets_fa_per_hour": [0.0, actual_primary, 2.0, 5.0, 10.0, 20.0, 50.0],
            "metrics": source_protocol["evaluation"]["metrics"],
        },
        "success_rules": {
            "STRONG_SUCCESS": f"mean hard FRR <= {STRONG_SUCCESS_MAX_FRR:.2f}",
            "HARD_NEGATIVE_SUCCESS": f"mean FRR improvement >= {SUCCESS_IMPROVEMENT_PP:.1f} pp and direction in >=2/3 seeds",
            "PARTIAL_GAIN": "mean improvement >0 but strong/success rule not met",
            "REGRESSION": f"mean FRR worsens by >= {MATERIAL_REGRESSION_PP:.1f} pp",
            "NO_GAIN": "remaining non-improving result",
        },
        "memorization_rule": {
            "label": "HARD_NEGATIVE_MEMORIZATION",
            "trigger": "mined TRAIN-hard p99 score decreases, while both non-mined TRAIN-negative and untouched VALIDATION-negative p99 scores do not decrease",
            "comparison": "paired seed-wise max-smoothed-probability distributions",
        },
        "prior_immutable_sha256": prior_hashes,
        "sealed_artifact_expected_sha256_copied_without_opening": {
            relative: source_protocol["frozen_input_sha256"][relative]
            for relative in (
                "artifacts/kanal_controlled/splits/test_positive_ids.txt",
                "artifacts/kanal_controlled/splits/final_fa_holdout_ids.txt",
                "artifacts/kanal_controlled/splits/phonetic_confusable_ids.txt",
            )
        },
        "frozen_input_sha256": frozen_inputs,
        "forbidden": [
            "iterative mining or remine",
            "additional model run/seed/arm",
            "augmentation",
            "architecture/receptive-field/TOP-K/target/frontend/normalization change",
            "TEST, FINAL_FA_HOLDOUT, or PHONETIC_CONFUSABLE access",
        ],
    }
    protocol_path = args.output / "protocol.json"
    write_json(protocol_path, protocol)
    protocol_sha = sha256_file(protocol_path)
    atomic_write_text(args.output / "protocol.sha256", protocol_sha + "\n")
    print(
        json.dumps(
            {
                "protocol": str(protocol_path),
                "protocol_sha256": protocol_sha,
                "train_negatives": len(negatives),
                "hard_count": hard_count,
                "label_suspects_excluded": len(suspects),
                "hardness_threshold": audit_summary["hardness_threshold"],
                "telekanal_percentage": audit_summary["telekanal_percentage"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
