#!/usr/bin/env python3
"""Run exactly three frozen ``канал`` hard-negative-sampling training runs."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from miniwakeword.data import cached_audio_path, load_wav, sha256_file  # noqa: E402
from miniwakeword.evaluation import (  # noqa: E402
    InferenceRecord,
    PostprocessConfig,
    event_indices,
)
from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend  # noqa: E402
from miniwakeword.hard_negative_mining import (  # noqa: E402
    EXPERIMENT,
    HardNegativeBatchSampler,
    distribution_summary,
    select_verdict,
)
from miniwakeword.kanal_controlled import (  # noqa: E402
    CheckpointConfig,
    KanalTrainingConfig,
    TARGET_FORMS,
    TRAINING_SEEDS,
    WaveExample,
    atomic_write_text,
    collate_features,
    mean_sample_std,
    pool_topk,
    position_frr,
    read_jsonl,
    select_threshold_for_fa_budget,
    validation_clip_metrics,
    write_json,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.training import set_deterministic_runtime  # noqa: E402
from run_kanal_controlled import infer_topk_records, record_score, validate_development_rows  # noqa: E402


OUTPUT = ROOT / "artifacts" / "hard_negative_mining"
SOURCE = ROOT / "artifacts" / "kanal_controlled"
TRAIN_SNAPSHOT = SOURCE / "splits" / "development_train.jsonl"
VALIDATION_SNAPSHOT = SOURCE / "splits" / "development_validation.jsonl"
FRONTEND_STATS = SOURCE / "frontend_stats" / "train_logmel_stats.npz"
SOURCE_SUMMARY = SOURCE / "metrics" / "summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    return parser.parse_args()


def atomic_torch_save(payload: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        torch.save(payload, temporary)
        temporary.replace(destination)
        destination.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def verify_protocol(output: Path) -> tuple[dict[str, object], str]:
    protocol_path = output / "protocol.json"
    expected = (output / "protocol.sha256").read_text(encoding="utf-8").strip()
    actual = sha256_file(protocol_path)
    if actual != expected:
        raise RuntimeError("hard-negative protocol changed after freeze")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_HARD_NEGATIVE_GRADIENTS":
        raise RuntimeError("hard-negative protocol is not frozen")
    # This map deliberately contains no sealed artifact path.
    for relative, expected_hash in protocol["frozen_input_sha256"].items():
        if any(name in relative for name in ("test_positive", "final_fa_holdout", "phonetic_confusable")):
            raise RuntimeError("protocol violation: sealed artifact entered runtime hash set")
        actual_hash = sha256_file(ROOT / relative)
        if actual_hash != expected_hash:
            raise RuntimeError(f"frozen input changed: {relative}")
    return protocol, actual


def verify_prior_immutable(protocol: Mapping[str, object]) -> None:
    for relative, expected_hash in protocol["prior_immutable_sha256"].items():
        if sha256_file(ROOT / relative) != expected_hash:
            raise RuntimeError(f"previous controlled result changed: {relative}")


def load_examples(audio_cache: Path) -> tuple[list[WaveExample], list[WaveExample], dict[str, dict[str, object]]]:
    train_rows = read_jsonl(TRAIN_SNAPSHOT)
    validation_rows = read_jsonl(VALIDATION_SNAPSHOT)
    validate_development_rows(train_rows, validation_rows)
    stats = FrontendStats.load(FRONTEND_STATS, FrontendConfig())
    if stats.train_manifest_sha256 != sha256_file(TRAIN_SNAPSHOT):
        raise RuntimeError("frontend normalization is not the frozen TRAIN-only normalization")
    frontend = LogMelFrontend(FrontendConfig(), stats)

    def materialize(rows: Sequence[dict[str, object]], scope: str) -> list[WaveExample]:
        result: list[WaveExample] = []
        for index, row in enumerate(rows, 1):
            path = cached_audio_path(audio_cache, row)
            if not path.exists():
                raise FileNotFoundError(f"missing cached development WAV: {path}")
            waveform, sample_rate = load_wav(path)
            if sample_rate != 16_000:
                raise RuntimeError(f"unexpected sample rate: {row['utterance_id']}")
            mono = waveform.mean(axis=0, dtype=np.float32)
            if not math.isclose(mono.size / sample_rate, float(row["duration"]), abs_tol=1e-6):
                raise RuntimeError(f"duration mismatch: {row['utterance_id']}")
            result.append(
                WaveExample(
                    utterance_id=str(row["utterance_id"]),
                    transcription=str(row["transcription"]),
                    normalized_transcription=str(row["normalized_transcription"]),
                    tokens=tuple(str(token) for token in row["tokens"]),
                    target_forms_present=tuple(str(form) for form in row["target_forms_present"]),
                    target_position=str(row["target_position"]),
                    label=int(row["label"]),
                    duration_seconds=float(row["duration"]),
                    audio_path=str(path),
                    sample_rate=sample_rate,
                    clean_features=frontend(mono, sample_rate, normalize=True),
                )
            )
            if index % 500 == 0 or index == len(rows):
                print(f"materialized {scope}: {index}/{len(rows)}", flush=True)
        return result

    train = materialize(train_rows, "TRAIN")
    validation = materialize(validation_rows, "VALIDATION")
    metadata = {str(row["utterance_id"]): row for row in validation_rows}
    return train, validation, metadata


def batches(examples: Sequence[WaveExample], batch_size: int = 64):
    for start in range(0, len(examples), batch_size):
        selected = examples[start : start + batch_size]
        yield collate_features(selected, [example.clean_features for example in selected])


def checkpoint_payload(
    model: CausalKWSBaseline,
    optimizer: torch.optim.Optimizer,
    seed: int,
    epoch: int,
    validation_metrics: Mapping[str, object],
    protocol_sha256: str,
) -> dict[str, object]:
    stored = {
        key: value
        for key, value in validation_metrics.items()
        if key not in {"labels", "pooled_logits", "max_frame_logits"}
    }
    return {
        "format_version": EXPERIMENT,
        "arm": "HARD_NEGATIVE_SAMPLING",
        "seed": seed,
        "best_epoch": epoch,
        "model_config": BaselineConfig().as_dict(),
        "training_config": KanalTrainingConfig().as_dict(),
        "checkpoint_selection": CheckpointConfig().as_dict(),
        "negative_sampler": "16 random TRAIN_NEGATIVE + 16 frozen HARD_NEGATIVE_POOL source slots",
        "augmentation": None,
        "validation_metrics": stored,
        "protocol_sha256": protocol_sha256,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
    }


def train_hard_run(
    seed: int,
    train: Sequence[WaveExample],
    validation: Sequence[WaveExample],
    hard_ids: Sequence[str],
    output: Path,
    protocol_sha256: str,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    training = KanalTrainingConfig()
    checkpoint = CheckpointConfig()
    set_deterministic_runtime(seed, training.torch_threads)
    model = CausalKWSBaseline(BaselineConfig()).cpu()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    sampler = HardNegativeBatchSampler(
        [example.label for example in train],
        [example.utterance_id for example in train],
        hard_ids,
        seed,
    )
    checkpoint_path = output / "checkpoints" / f"seed_{seed}.pt"
    history: list[dict[str, object]] = []
    best_auc = -math.inf
    best_epoch = 0
    stale = 0
    for epoch in range(1, training.max_epochs + 1):
        started = time.perf_counter()
        sampler.set_epoch(epoch - 1)
        sampler_stats = sampler.statistics()
        model.train()
        loss_total = 0.0
        count = 0
        for indices in sampler:
            selected = [train[index] for index in indices]
            batch = collate_features(selected, [example.clean_features for example in selected])
            optimizer.zero_grad(set_to_none=True)
            temporal = model(batch["inputs"])
            valid_lengths = model.output_lengths(batch["input_lengths"])
            pooled = pool_topk(temporal, valid_lengths, training.top_k)
            loss = criterion(pooled, batch["labels"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"hard seed {seed} epoch {epoch}: non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training.gradient_clip_norm)
            if not torch.isfinite(norm):
                raise RuntimeError(f"hard seed {seed} epoch {epoch}: non-finite gradient")
            optimizer.step()
            loss_total += float(loss.item()) * len(selected)
            count += len(selected)
        validation_metrics = validation_clip_metrics(
            model, batches(validation, training.validation_batch_size), torch.device("cpu")
        )
        auc = float(validation_metrics["max_frame_roc_auc"])
        improved = auc > best_auc + checkpoint.min_delta
        entry = {
            "epoch": epoch,
            "train_balanced_sampler_loss": loss_total / count,
            "validation_loss": validation_metrics["loss"],
            "validation_balanced_loss": validation_metrics["balanced_loss"],
            "validation_clip_roc_auc": validation_metrics["clip_roc_auc"],
            "validation_max_frame_roc_auc": auc,
            "sampler": sampler_stats,
            "epoch_seconds": time.perf_counter() - started,
            "best": improved,
        }
        if improved:
            best_auc = auc
            best_epoch = epoch
            stale = 0
            atomic_torch_save(
                checkpoint_payload(model, optimizer, seed, epoch, validation_metrics, protocol_sha256),
                checkpoint_path,
            )
        else:
            stale += 1
        history.append(entry)
        print(
            json.dumps(
                {
                    "arm": "HARD_NEGATIVE_SAMPLING",
                    "seed": seed,
                    "epoch": epoch,
                    "loss": entry["train_balanced_sampler_loss"],
                    "val_clip_auc": entry["validation_clip_roc_auc"],
                    "val_max_frame_auc": auc,
                    "best": improved,
                    "seconds": entry["epoch_seconds"],
                }
            ),
            flush=True,
        )
        if stale >= checkpoint.patience:
            break
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload["protocol_sha256"] != protocol_sha256:
        raise RuntimeError("hard checkpoint/protocol mismatch")
    model.load_state_dict(payload["model_state_dict"])
    result = {
        "arm": "HARD_NEGATIVE_SAMPLING",
        "seed": seed,
        "checkpoint": display_path(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selected_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_max_frame_roc_auc": best_auc,
        "sampler_first_epoch": history[0]["sampler"],
        "sampler_last_epoch": history[-1]["sampler"],
        "history": history,
    }
    write_json(output / "metrics" / f"history_seed_{seed}.json", result)
    return model, result


def load_clean_model(result: Mapping[str, object]) -> CausalKWSBaseline:
    path = ROOT / str(result["checkpoint"])
    if sha256_file(path) != result["checkpoint_sha256"]:
        raise RuntimeError("reused CLEAN checkpoint hash mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = CausalKWSBaseline(BaselineConfig()).cpu()
    model.load_state_dict(payload["model_state_dict"])
    return model


def evaluate_model(
    model: CausalKWSBaseline,
    validation: Sequence[WaveExample],
    validation_metadata: Mapping[str, dict[str, object]],
    protocol: Mapping[str, object],
) -> tuple[dict[str, object], list[InferenceRecord], float]:
    postprocess = PostprocessConfig()
    records = infer_topk_records(model, validation, 64, postprocess)
    clip = validation_clip_metrics(model, batches(validation), torch.device("cpu"))
    threshold, primary = select_threshold_for_fa_budget(records, 1.0, postprocess)
    curve = [
        select_threshold_for_fa_budget(records, float(budget), postprocess)[1]
        for budget in protocol["evaluation"]["det_requested_budgets_fa_per_hour"]
    ]
    metrics = {
        "clip_metrics": {
            key: value for key, value in clip.items()
            if key not in {"labels", "pooled_logits", "max_frame_logits"}
        },
        "primary_operating_point": primary,
        "position_frr_at_primary": position_frr(records, validation_metadata, threshold, postprocess),
        "det_curve": curve,
    }
    return metrics, records, threshold


def verify_reused_baseline(
    source_result: Mapping[str, object],
    reevaluated: Mapping[str, object],
) -> None:
    checks = (
        ("clip_metrics", "clip_roc_auc"),
        ("clip_metrics", "max_frame_roc_auc"),
        ("primary_operating_point", "frr"),
        ("primary_operating_point", "fa_per_hour"),
        ("primary_operating_point", "threshold"),
    )
    for group, key in checks:
        left = float(source_result[group][key])
        right = float(reevaluated[group][key])
        if not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"reused CLEAN metric mismatch: {group}.{key}: {left} != {right}")


def tail_summary(records: Sequence[InferenceRecord]) -> dict[str, object]:
    negatives = [record for record in records if record.label == 0]
    positives = [record for record in records if record.label == 1]
    negative_scores = [record_score(record) for record in negatives]
    positive_scores = [record_score(record) for record in positives]
    negative_logits = [float(record.temporal_logits.max()) for record in negatives]
    positive_logits = [float(record.temporal_logits.max()) for record in positives]
    neg = distribution_summary(negative_scores, (0.95, 0.99, 0.995, 0.999))
    pos = distribution_summary(positive_scores, (0.10, 0.25, 0.50))
    return {
        "max_smoothed_probability": {"negative": neg, "positive": pos},
        "raw_max_temporal_logit": {
            "negative": distribution_summary(negative_logits, (0.95, 0.99, 0.995, 0.999)),
            "positive": distribution_summary(positive_logits, (0.10, 0.25, 0.50)),
        },
        "probability_gaps": {
            "positive_p10_minus_negative_p99": pos["p10"] - neg["p99"],
            "positive_p25_minus_negative_p99.5": pos["p25"] - neg["p99.5"],
            "positive_p50_minus_negative_p99.9": pos["p50"] - neg["p99.9"],
        },
    }


def subgroup_diagnostic(
    records: Sequence[InferenceRecord],
    examples: Mapping[str, WaveExample],
    threshold: float,
) -> dict[str, object]:
    postprocess = PostprocessConfig()
    negatives = [record for record in records if record.label == 0]
    telekanal = [
        record for record in negatives
        if any(token.startswith("телеканал") for token in examples[record.utterance_id].tokens)
    ]
    telekanal_ids = {record.utterance_id for record in telekanal}
    other = [record for record in negatives if record.utterance_id not in telekanal_ids]

    def summarize(selected: Sequence[InferenceRecord]) -> dict[str, object]:
        scores = [record_score(record) for record in selected]
        events = sum(
            len(event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames))
            for record in selected
        )
        return {
            "score_distribution": distribution_summary(scores, (0.50, 0.90, 0.95, 0.99)),
            "false_activation_events_at_primary": events,
            "false_activation_utterances_at_primary": sum(
                bool(event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames))
                for record in selected
            ),
        }

    return {"telekanal": summarize(telekanal), "all_other_negatives": summarize(other)}


def error_item(record: InferenceRecord, example: WaveExample) -> dict[str, object]:
    return {
        "utterance_id": record.utterance_id,
        "transcript": example.transcription,
        "score": record_score(record),
        "raw_max_temporal_logit": float(record.temporal_logits.max()),
        "duration_seconds": example.duration_seconds,
        "tokens": list(example.tokens),
    }


def compare_errors(
    baseline: Sequence[InferenceRecord],
    hard: Sequence[InferenceRecord],
    baseline_threshold: float,
    hard_threshold: float,
    examples: Mapping[str, WaveExample],
) -> dict[str, object]:
    postprocess = PostprocessConfig()

    def fp_ids(records: Sequence[InferenceRecord], threshold: float) -> set[str]:
        return {
            record.utterance_id for record in records if record.label == 0
            and event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames)
        }

    before = fp_ids(baseline, baseline_threshold)
    after = fp_ids(hard, hard_threshold)
    baseline_neg = sorted((record for record in baseline if record.label == 0), key=record_score, reverse=True)
    hard_neg = sorted((record for record in hard if record.label == 0), key=record_score, reverse=True)
    recurring: Counter[str] = Counter()
    for utterance_id in after:
        recurring.update(examples[utterance_id].tokens)
    return {
        "previous_fp_disappeared": sorted(before - after),
        "previous_fp_remained": sorted(before & after),
        "new_fp_appeared": sorted(after - before),
        "top_validation_negatives_before": [error_item(record, examples[record.utterance_id]) for record in baseline_neg[:25]],
        "top_validation_negatives_after": [error_item(record, examples[record.utterance_id]) for record in hard_neg[:25]],
        "recurring_tokens_after": recurring.most_common(20),
    }


def distribution_for_ids(score_by_id: Mapping[str, float], ids: set[str]) -> dict[str, float]:
    return distribution_summary([score_by_id[utterance_id] for utterance_id in sorted(ids)], (0.50, 0.90, 0.95, 0.99))


def memorization_analysis(
    seed: int,
    baseline_mining_rows: Sequence[dict[str, object]],
    hard_train_records: Sequence[InferenceRecord],
    baseline_validation: Sequence[InferenceRecord],
    hard_validation: Sequence[InferenceRecord],
    hard_ids: set[str],
) -> dict[str, object]:
    baseline_train = {
        str(row["utterance_id"]): float(row["per_seed_inference"][str(seed)]["max_smoothed_probability"])
        for row in baseline_mining_rows
    }
    hard_train = {record.utterance_id: record_score(record) for record in hard_train_records}
    all_train_ids = set(baseline_train)
    if set(hard_train) != all_train_ids:
        raise RuntimeError("TRAIN-negative memorization inference ID mismatch")
    baseline_val = {record.utterance_id: record_score(record) for record in baseline_validation if record.label == 0}
    hard_val = {record.utterance_id: record_score(record) for record in hard_validation if record.label == 0}
    if set(baseline_val) != set(hard_val):
        raise RuntimeError("VALIDATION-negative memorization ID mismatch")

    def group(name: str, ids: set[str], before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, object]:
        before_summary = distribution_for_ids(before, ids)
        after_summary = distribution_for_ids(after, ids)
        paired = [before[utterance_id] - after[utterance_id] for utterance_id in sorted(ids)]
        return {
            "group": name,
            "before": before_summary,
            "after": after_summary,
            "mean_paired_score_reduction": statistics.mean(paired),
            "median_paired_score_reduction": statistics.median(paired),
            "p99_score_reduction": before_summary["p99"] - after_summary["p99"],
        }

    return {
        "seed": seed,
        "mined_train_hard": group("mined TRAIN hard", hard_ids, baseline_train, hard_train),
        "non_mined_train_negative": group(
            "non-mined TRAIN negative", all_train_ids - hard_ids, baseline_train, hard_train
        ),
        "untouched_validation_negative": group(
            "untouched VALIDATION negative", set(baseline_val), baseline_val, hard_val
        ),
    }


def aggregate_scalar(results: Sequence[Mapping[str, object]], getter) -> dict[str, float]:
    return mean_sample_std([float(getter(result)) for result in results])


def mean_det(results: Sequence[Mapping[str, object]], requested_budget: float) -> tuple[float, float]:
    frrs: list[float] = []
    rates: list[float] = []
    for result in results:
        matches = [
            point for point in result["det_curve"]
            if math.isclose(float(point["requested_fa_budget_per_hour"]), requested_budget, abs_tol=1e-9)
        ]
        if not matches:
            # compact_det_curve can collapse duplicate event/FRR points; use
            # the nearest requested point only for display.
            matches = [min(result["det_curve"], key=lambda p: abs(float(p["requested_fa_budget_per_hour"]) - requested_budget))]
        frrs.append(float(matches[0]["frr"]))
        rates.append(float(matches[0]["fa_per_hour"]))
    return statistics.mean(frrs), statistics.mean(rates)


def render_report(summary: Mapping[str, object], audit: Mapping[str, object], hard_pool: Sequence[dict[str, object]]) -> str:
    baseline = summary["baseline_results"]
    hard = summary["hard_results"]
    verdict = summary["verdict"]
    protocol_sha = summary["protocol_sha256"]
    run_rows = []
    for branch, results in (("RANDOM_NEGATIVE_BASELINE (reused)", baseline), ("HARD_NEGATIVE_SAMPLING", hard)):
        for result in results:
            primary = result["primary_operating_point"]
            clip = result["clip_metrics"]
            run_rows.append(
                f"| {branch} | {result['seed']} | {result['selected_epoch']} | "
                f"{clip['clip_roc_auc']:.4f} | {clip['max_frame_roc_auc']:.4f} | "
                f"{100*primary['frr']:.2f}% [{100*primary['frr_wilson_95'][0]:.2f}, {100*primary['frr_wilson_95'][1]:.2f}] | "
                f"{primary['fa_per_hour']:.4f} [{primary['fa_per_hour_poisson_exact_95'][0]:.4f}, {primary['fa_per_hour_poisson_exact_95'][1]:.4f}] |"
            )
    mean_rows = []
    for name, aggregate in summary["aggregate"].items():
        mean_rows.append(
            f"| {name} | {100*aggregate['primary_frr']['mean']:.2f}% ± {100*aggregate['primary_frr']['sample_std']:.2f} pp | "
            f"{aggregate['clip_roc_auc']['mean']:.4f} ± {aggregate['clip_roc_auc']['sample_std']:.4f} | "
            f"{aggregate['max_frame_roc_auc']['mean']:.4f} ± {aggregate['max_frame_roc_auc']['sample_std']:.4f} |"
        )
    det_rows = []
    for point in summary["det_comparison"]:
        det_rows.append(
            f"| {point['requested_budget']:.4f} | {point['baseline_actual_fa']:.4f} | "
            f"{100*point['baseline_frr']:.2f}% | {point['hard_actual_fa']:.4f} | {100*point['hard_frr']:.2f}% |"
        )
    tail_rows = []
    for branch in ("baseline", "hard"):
        values = summary["tail_aggregate"][branch]["negative_probability"]
        tail_rows.append(
            f"| {branch.upper()} | {values['p95']:.5f} | {values['p99']:.5f} | {values['p99.5']:.5f} | "
            f"{values['p99.9']:.5f} | {values['maximum']:.5f} |"
        )
    raw_tail_rows = []
    for branch in ("baseline", "hard"):
        negative = summary["tail_aggregate"][branch]["negative_raw_logit"]
        positive = summary["tail_aggregate"][branch]["positive_raw_logit"]
        raw_tail_rows.append(
            f"| {branch.upper()} | {negative['p99']:.4f} | {negative['p99.5']:.4f} | "
            f"{negative['p99.9']:.4f} | {negative['maximum']:.4f} | "
            f"{positive['p10']:.4f} | {positive['p25']:.4f} | {positive['p50']:.4f} |"
        )
    positive_rows = []
    for branch in ("baseline", "hard"):
        values = summary["tail_aggregate"][branch]["positive_probability"]
        gaps = summary["tail_aggregate"][branch]["gaps"]
        positive_rows.append(
            f"| {branch.upper()} | {values['p10']:.5f} | {values['p25']:.5f} | {values['p50']:.5f} | "
            f"{gaps['positive_p10_minus_negative_p99']:.5f} | {gaps['positive_p25_minus_negative_p99.5']:.5f} | "
            f"{gaps['positive_p50_minus_negative_p99.9']:.5f} |"
        )
    tele = summary["telekanal_aggregate"]
    tele_rows = []
    for branch in ("baseline", "hard"):
        for subgroup_name, label in (("telekanal", "телеканал…"), ("all_other_negatives", "all other negatives")):
            values = summary["telekanal_score_aggregate"][branch][subgroup_name]
            tele_rows.append(
                f"| {branch.upper()} | {label} | {values['p50']:.5f} | {values['p90']:.5f} | "
                f"{values['p95']:.5f} | {values['p99']:.5f} | {values['maximum']:.5f} |"
            )
    mem_rows = []
    for key in ("mined_train_hard", "non_mined_train_negative", "untouched_validation_negative"):
        values = summary["memorization_aggregate"][key]
        mem_rows.append(
            f"| {values['label']} | {values['mean_p99_reduction']:.5f} | "
            f"{values['mean_paired_reduction']:.5f} | {values['median_paired_reduction']:.5f} |"
        )
    hard_examples = "\n".join(
        f"- `{row['utterance_id']}` — {row['transcript']} (hardness {row['aggregate_rank_hardness']:.5f})"
        for row in hard_pool[:10]
    )
    error_examples: list[str] = []
    for payload in summary["error_analysis"]:
        error_examples.append(
            f"- seed {payload['seed']}: disappeared={payload['previous_fp_disappeared']}; "
            f"remained={payload['previous_fp_remained']}; new={payload['new_fp_appeared']}"
        )
    return f"""# Hard-Negative Mining Experiment

## Motivation

This is one post-hoc, hypothesis-driven experiment testing whether the low-FA failure of the frozen `канал` CLEAN model is caused by insufficient exposure to the rare difficult TRAIN-negative tail. The original `PIPELINE_FAILURE` result is preserved and not reinterpreted.

## Frozen Protocol

- Protocol SHA-256: `{protocol_sha}`.
- Frozen target: `{', '.join(TARGET_FORMS)}`.
- Same TRAIN/VALIDATION, TRAIN-only normalization, frontend, 40,561-parameter causal Conv1D, 605 ms receptive field, TOP-K `k=3`, AdamW, epochs, checkpoint metric, postprocessing, and seeds 17/29/43.
- No augmentation. Existing CLEAN checkpoints are reused after exact hash and metric verification; only three new HARD runs were trained.
- TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE were not opened.

## Hard-Negative Construction

All 4,638 frozen TRAIN negatives were scored by all three original CLEAN checkpoints. Per-model hardness is the maximum valid raw temporal logit; the robust aggregate is the mean descending-rank percentile across seeds. The hard pool is the top `ceil(10% × 4,638)` = **{audit['hard_negative_count']}** eligible rows, frozen at SHA-256 `{summary['hard_pool_sha256']}`. Threshold aggregate hardness is **{audit['hardness_threshold']['aggregate_rank_hardness']:.8f}**.

`телеканал…` compounds: **{audit['telekanal_count']}/{audit['hard_negative_count']} ({audit['telekanal_percentage']:.2f}%)** of the hard pool. Top recurring tokens: `{audit['top_tokens'][:15]}`.

{hard_examples}

## Label Audit

The transcript/metadata audit excluded **{audit['label_suspects_excluded']}** `LABEL_SUSPECT` rows. `телеканал` and other compounds remain negatives under the frozen lemma-family definition and are reported separately; no target relabelling occurred. This audit cannot establish waveform/transcript agreement without a new human audio audit.

## Sampling Policy

Every 64-item batch has unchanged 32 positive slots, exactly 16 random-source TRAIN-negative slots, and exactly 16 frozen-hard-source slots. The random component samples all TRAIN negatives, so an incidental hard ID in a random slot remains classified as a random-source presentation. Each epoch still has 9 batches and presents all 267 real positives once before the minimal 21 fills. Mining was performed once; there was no remine/retrain loop.

## Results

| branch | seed | selected epoch | clip AUC | max-frame AUC | FRR, Wilson 95% | actual FA/h, Poisson 95% |
| --- | ---: | ---: | ---: | ---: | --- | --- |
{chr(10).join(run_rows)}

| branch | primary FRR | clip ROC AUC | max-frame ROC AUC |
| --- | --- | --- | --- |
{chr(10).join(mean_rows)}

## Low-FA Comparison

Primary point is the unchanged ~1 FA/h budget: exactly 3 events over 3.499902 h, or **0.857167 FA/h**. CLEAN−HARD paired FRR improvements are `{verdict['paired_improvement_percentage_points']}` pp; mean **{verdict['mean_improvement_percentage_points']:.3f} pp**, direction in **{verdict['improvement_direction_seed_count']}/3** seeds.

| requested budget | CLEAN actual FA/h | CLEAN FRR | HARD actual FA/h | HARD FRR |
| ---: | ---: | ---: | ---: | ---: |
{chr(10).join(det_rows)}

## Negative Tail Before vs After

Mean per-seed quantiles of per-utterance maximum smoothed scores:

| branch | negative p95 | p99 | p99.5 | p99.9 | maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(tail_rows)}

| branch | positive p10 | p25 | p50 | p10−neg p99 | p25−neg p99.5 | p50−neg p99.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(positive_rows)}

Raw-logit distributions are retained in `metrics/summary.json`; AUC or generic score suppression alone does not satisfy the success rule.

| branch | negative logit p99 | p99.5 | p99.9 | max | positive logit p10 | p25 | p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(raw_tail_rows)}

## Telekanal Diagnostic

VALIDATION contains **{tele['count']}** negative `телеканал…` utterances. Mean false-activation events at each seed's primary threshold changed from **{tele['baseline_mean_fa_events']:.3f}** to **{tele['hard_mean_fa_events']:.3f}**. All other negatives changed from **{tele['baseline_other_mean_fa_events']:.3f}** to **{tele['hard_other_mean_fa_events']:.3f}**. The model was not optimized specifically for this subgroup.

| branch | subgroup | score p50 | p90 | p95 | p99 | maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(tele_rows)}

## Memorization Check

Positive values below mean score reduction after hard-negative training:

| group | mean p99 reduction | mean paired reduction | median paired reduction |
| --- | ---: | ---: | ---: |
{chr(10).join(mem_rows)}

Memorization diagnostic: **`{summary['memorization_verdict']}`**. The predeclared trigger requires improvement only on mined TRAIN-hard p99, with no p99 decrease on either non-mined TRAIN negatives or untouched VALIDATION negatives.

## Error Analysis

{chr(10).join(error_examples)}

Full before/after top negatives, disappeared/remained/new FP IDs, scores, transcripts, and recurring tokens are in `artifacts/hard_negative_mining/error_analysis/`.

## Verdict

**`{verdict['verdict']}`**

## What This Proves

It tests one fixed hypothesis: whether a single deterministic 50/50 hard/random TRAIN-negative sampling policy improves validation FRR at the same discrete low-FA point. The result applies to this target, split, compact architecture, mining rule, and three seeds.

## What This Does NOT Prove

It does not replace the original predeclared `PIPELINE_FAILURE`, establish generalization to sealed data, validate production FA/hour, create additional independent positives, or justify iterative mining, architecture/loss/RF/target changes. Golos utterances are cut clips, speaker/session metadata remain absent, and only 57 real positives are available in VALIDATION.
"""


def main() -> None:
    args = parse_args()
    protocol, protocol_sha = verify_protocol(args.output)
    verify_prior_immutable(protocol)
    checkpoint_dir = args.output / "checkpoints"
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise RuntimeError("refusing to overwrite existing HARD checkpoints")
    hard_ids = (args.output / "hard_negative_pool_ids.txt").read_text(encoding="utf-8").splitlines()
    if len(hard_ids) != int(protocol["mining"]["hard_count"]) or len(hard_ids) != len(set(hard_ids)):
        raise RuntimeError("hard pool manifest count/uniqueness mismatch")
    train, validation, validation_metadata = load_examples(args.audio_cache)
    train_ids = {example.utterance_id for example in train}
    validation_ids = {example.utterance_id for example in validation}
    if not set(hard_ids) <= train_ids or set(hard_ids) & validation_ids:
        raise RuntimeError("hard pool is not TRAIN-only")
    if any(next(example for example in train if example.utterance_id == utterance_id).label != 0 for utterance_id in hard_ids):
        raise RuntimeError("hard pool contains non-negative")

    source_summary = json.loads(SOURCE_SUMMARY.read_text(encoding="utf-8"))
    source_clean = sorted(
        (result for result in source_summary["run_results"] if result["arm"] == "CLEAN_BASELINE"),
        key=lambda result: int(result["seed"]),
    )
    baseline_results: list[dict[str, object]] = []
    hard_results: list[dict[str, object]] = []
    baseline_records: dict[int, list[InferenceRecord]] = {}
    hard_records: dict[int, list[InferenceRecord]] = {}
    baseline_thresholds: dict[int, float] = {}
    hard_thresholds: dict[int, float] = {}
    models: dict[int, CausalKWSBaseline] = {}

    for source_result in source_clean:
        seed = int(source_result["seed"])
        model = load_clean_model(source_result)
        reevaluated, records, threshold = evaluate_model(model, validation, validation_metadata, protocol)
        verify_reused_baseline(source_result, reevaluated)
        result = {
            **source_result,
            "det_curve": reevaluated["det_curve"],
            "reused_without_training": True,
            "hash_and_metrics_exactly_verified": True,
        }
        baseline_results.append(result)
        baseline_records[seed] = records
        baseline_thresholds[seed] = threshold
        print(f"verified reused RANDOM_NEGATIVE_BASELINE seed={seed}", flush=True)

    for seed in TRAINING_SEEDS:
        print(f"starting frozen HARD_NEGATIVE_SAMPLING seed={seed}", flush=True)
        model, training_result = train_hard_run(
            seed, train, validation, hard_ids, args.output, protocol_sha
        )
        evaluated, records, threshold = evaluate_model(model, validation, validation_metadata, protocol)
        result = {**{key: value for key, value in training_result.items() if key != "history"}, **evaluated}
        write_json(args.output / "metrics" / f"seed_{seed}.json", result)
        write_json(args.output / "metrics" / f"det_seed_{seed}.json", result["det_curve"])
        hard_results.append(result)
        hard_records[seed] = records
        hard_thresholds[seed] = threshold
        models[seed] = model

    baseline_frr = [float(result["primary_operating_point"]["frr"]) for result in baseline_results]
    hard_frr = [float(result["primary_operating_point"]["frr"]) for result in hard_results]
    verdict = select_verdict(baseline_frr, hard_frr)

    def aggregate(results: Sequence[Mapping[str, object]]) -> dict[str, object]:
        return {
            "selected_epoch": aggregate_scalar(results, lambda r: r["selected_epoch"]),
            "clip_roc_auc": aggregate_scalar(results, lambda r: r["clip_metrics"]["clip_roc_auc"]),
            "max_frame_roc_auc": aggregate_scalar(results, lambda r: r["clip_metrics"]["max_frame_roc_auc"]),
            "primary_frr": aggregate_scalar(results, lambda r: r["primary_operating_point"]["frr"]),
            "primary_fa_per_hour": aggregate_scalar(results, lambda r: r["primary_operating_point"]["fa_per_hour"]),
        }

    budgets = [float(value) for value in protocol["evaluation"]["det_requested_budgets_fa_per_hour"]]
    det_comparison = []
    for budget in budgets:
        baseline_point = mean_det(baseline_results, budget)
        hard_point = mean_det(hard_results, budget)
        det_comparison.append(
            {
                "requested_budget": budget,
                "baseline_frr": baseline_point[0],
                "baseline_actual_fa": baseline_point[1],
                "hard_frr": hard_point[0],
                "hard_actual_fa": hard_point[1],
            }
        )

    validation_by_id = {example.utterance_id: example for example in validation}
    tails = {
        "baseline": {str(seed): tail_summary(baseline_records[seed]) for seed in TRAINING_SEEDS},
        "hard": {str(seed): tail_summary(hard_records[seed]) for seed in TRAINING_SEEDS},
    }

    def mean_tail(branch: str, path: Sequence[str]) -> float:
        values = []
        for seed in TRAINING_SEEDS:
            selected: object = tails[branch][str(seed)]
            for key in path:
                selected = selected[key]
            values.append(float(selected))
        return statistics.mean(values)

    tail_aggregate: dict[str, object] = {}
    for branch in ("baseline", "hard"):
        tail_aggregate[branch] = {
            "negative_probability": {
                key: mean_tail(branch, ("max_smoothed_probability", "negative", key))
                for key in ("p95", "p99", "p99.5", "p99.9", "maximum")
            },
            "positive_probability": {
                key: mean_tail(branch, ("max_smoothed_probability", "positive", key))
                for key in ("p10", "p25", "p50")
            },
            "negative_raw_logit": {
                key: mean_tail(branch, ("raw_max_temporal_logit", "negative", key))
                for key in ("p95", "p99", "p99.5", "p99.9", "maximum")
            },
            "positive_raw_logit": {
                key: mean_tail(branch, ("raw_max_temporal_logit", "positive", key))
                for key in ("p10", "p25", "p50")
            },
            "gaps": {
                key: mean_tail(branch, ("probability_gaps", key))
                for key in (
                    "positive_p10_minus_negative_p99",
                    "positive_p25_minus_negative_p99.5",
                    "positive_p50_minus_negative_p99.9",
                )
            },
        }

    subgroup = {
        "baseline": {
            str(seed): subgroup_diagnostic(
                baseline_records[seed], validation_by_id, baseline_thresholds[seed]
            )
            for seed in TRAINING_SEEDS
        },
        "hard": {
            str(seed): subgroup_diagnostic(hard_records[seed], validation_by_id, hard_thresholds[seed])
            for seed in TRAINING_SEEDS
        },
    }
    telekanal_aggregate = {
        "count": subgroup["baseline"]["17"]["telekanal"]["score_distribution"]["count"],
        "baseline_mean_fa_events": statistics.mean(
            subgroup["baseline"][str(seed)]["telekanal"]["false_activation_events_at_primary"]
            for seed in TRAINING_SEEDS
        ),
        "hard_mean_fa_events": statistics.mean(
            subgroup["hard"][str(seed)]["telekanal"]["false_activation_events_at_primary"]
            for seed in TRAINING_SEEDS
        ),
        "baseline_other_mean_fa_events": statistics.mean(
            subgroup["baseline"][str(seed)]["all_other_negatives"]["false_activation_events_at_primary"]
            for seed in TRAINING_SEEDS
        ),
        "hard_other_mean_fa_events": statistics.mean(
            subgroup["hard"][str(seed)]["all_other_negatives"]["false_activation_events_at_primary"]
            for seed in TRAINING_SEEDS
        ),
    }
    telekanal_score_aggregate: dict[str, object] = {}
    for branch in ("baseline", "hard"):
        telekanal_score_aggregate[branch] = {}
        for subgroup_name in ("telekanal", "all_other_negatives"):
            telekanal_score_aggregate[branch][subgroup_name] = {
                key: statistics.mean(
                    float(subgroup[branch][str(seed)][subgroup_name]["score_distribution"][key])
                    for seed in TRAINING_SEEDS
                )
                for key in ("p50", "p90", "p95", "p99", "maximum")
            }

    error_analysis = []
    for seed in TRAINING_SEEDS:
        payload = {
            "seed": seed,
            **compare_errors(
                baseline_records[seed],
                hard_records[seed],
                baseline_thresholds[seed],
                hard_thresholds[seed],
                validation_by_id,
            ),
        }
        write_json(args.output / "error_analysis" / f"validation_fp_comparison_seed_{seed}.json", payload)
        error_analysis.append(payload)

    mining_rows = read_jsonl(args.output / "train_negative_scores.jsonl")
    train_negatives = [example for example in train if example.label == 0]
    hard_id_set = set(hard_ids)
    memorization = []
    for seed in TRAINING_SEEDS:
        hard_train_records = infer_topk_records(models[seed], train_negatives, 64, PostprocessConfig())
        payload = memorization_analysis(
            seed,
            mining_rows,
            hard_train_records,
            baseline_records[seed],
            hard_records[seed],
            hard_id_set,
        )
        write_json(args.output / "metrics" / f"memorization_seed_{seed}.json", payload)
        memorization.append(payload)
    memorization_aggregate = {}
    labels = {
        "mined_train_hard": "mined TRAIN hard",
        "non_mined_train_negative": "non-mined TRAIN negative",
        "untouched_validation_negative": "untouched VALIDATION negative",
    }
    for key, label in labels.items():
        memorization_aggregate[key] = {
            "label": label,
            "mean_p99_reduction": statistics.mean(item[key]["p99_score_reduction"] for item in memorization),
            "mean_paired_reduction": statistics.mean(item[key]["mean_paired_score_reduction"] for item in memorization),
            "median_paired_reduction": statistics.mean(item[key]["median_paired_score_reduction"] for item in memorization),
        }
    memorization_trigger = (
        memorization_aggregate["mined_train_hard"]["mean_p99_reduction"] > 0
        and memorization_aggregate["non_mined_train_negative"]["mean_p99_reduction"] <= 0
        and memorization_aggregate["untouched_validation_negative"]["mean_p99_reduction"] <= 0
    )
    memorization_verdict = "HARD_NEGATIVE_MEMORIZATION" if memorization_trigger else "NO_MEMORIZATION_ONLY_PATTERN"

    audit = json.loads((args.output / "label_audit.json").read_text(encoding="utf-8"))
    hard_pool = read_jsonl(args.output / "hard_negative_pool.jsonl")
    summary = {
        "experiment": EXPERIMENT,
        "scope": "TRAIN mining/training plus VALIDATION evaluation only; sealed sets unread",
        "protocol_sha256": protocol_sha,
        "hard_pool_sha256": sha256_file(args.output / "hard_negative_pool_ids.txt"),
        "baseline_results": baseline_results,
        "hard_results": hard_results,
        "aggregate": {
            "RANDOM_NEGATIVE_BASELINE": aggregate(baseline_results),
            "HARD_NEGATIVE_SAMPLING": aggregate(hard_results),
        },
        "verdict": verdict,
        "det_comparison": det_comparison,
        "tails_by_seed": tails,
        "tail_aggregate": tail_aggregate,
        "telekanal_by_seed": subgroup,
        "telekanal_aggregate": telekanal_aggregate,
        "telekanal_score_aggregate": telekanal_score_aggregate,
        "memorization_by_seed": memorization,
        "memorization_aggregate": memorization_aggregate,
        "memorization_verdict": memorization_verdict,
        "error_analysis": error_analysis,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "stop": "No iterative mining, additional runs, or sealed evaluation",
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    atomic_write_text(
        ROOT / "reports" / "hard_negative_mining_experiment.md",
        render_report(summary, audit, hard_pool),
    )
    verify_prior_immutable(protocol)
    print(json.dumps({"verdict": verdict, "aggregate": summary["aggregate"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
