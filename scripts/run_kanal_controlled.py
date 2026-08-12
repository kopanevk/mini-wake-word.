#!/usr/bin/env python3
"""Run exactly six frozen CLEAN-vs-AUGMENTED ``канал`` validation experiments."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from functools import lru_cache
import hashlib
import html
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

from miniwakeword.data import load_wav, sha256_file  # noqa: E402
from miniwakeword.evaluation import (  # noqa: E402
    InferenceRecord,
    PostprocessConfig,
    event_indices,
    temporal_logits_to_smoothed_probabilities,
)
from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend  # noqa: E402
from miniwakeword.kanal_controlled import (  # noqa: E402
    AugmentationConfig,
    CheckpointConfig,
    KanalTrainingConfig,
    PositiveOnceBatchSampler,
    SamplerConfig,
    TARGET_FORM_SET,
    TARGET_FORMS,
    TRAINING_SEEDS,
    ValidationGateConfig,
    WaveExample,
    atomic_write_text,
    augment_waveform,
    collate_features,
    compact_det_curve,
    compute_frontend_stats,
    deterministic_presentation_rng,
    grapheme_similarity,
    mean_sample_std,
    pool_topk,
    position_frr,
    read_jsonl,
    runtime_versions,
    select_threshold_for_fa_budget,
    target_forms_in_tokens,
    token_is_confusable,
    validate_protocol_hashes,
    validation_clip_metrics,
    write_json,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402
from miniwakeword.training import cache_audio_for_ids, set_deterministic_runtime  # noqa: E402


EXPERIMENT_ROOT = ROOT / "artifacts" / "kanal_controlled"
DEVELOPMENT_HASH_PATHS = {
    "src/miniwakeword/frontend.py",
    "src/miniwakeword/models/baseline.py",
    "src/miniwakeword/evaluation.py",
    "src/miniwakeword/kanal_controlled.py",
    "scripts/prepare_kanal_controlled.py",
    "scripts/run_kanal_controlled.py",
    "artifacts/kanal_controlled/splits/train_positive_ids.txt",
    "artifacts/kanal_controlled/splits/validation_positive_ids.txt",
    "artifacts/kanal_controlled/splits/train_negative_ids.txt",
    "artifacts/kanal_controlled/splits/validation_negative_ids.txt",
    "artifacts/kanal_controlled/splits/development_train.jsonl",
    "artifacts/kanal_controlled/splits/development_validation.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--download-workers", type=int, default=6)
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


def protocol_and_rows(output: Path) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    protocol_path = output / "protocol.json"
    protocol_hash_path = output / "protocol.sha256"
    expected_protocol_hash = protocol_hash_path.read_text(encoding="utf-8").strip()
    actual_protocol_hash = sha256_file(protocol_path)
    if actual_protocol_hash != expected_protocol_hash:
        raise RuntimeError("protocol.json changed after freeze")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_GRADIENTS":
        raise RuntimeError("protocol is not frozen")
    validate_protocol_hashes(ROOT, protocol, DEVELOPMENT_HASH_PATHS)
    train_path = output / "splits" / "development_train.jsonl"
    validation_path = output / "splits" / "development_validation.jsonl"
    train_rows = read_jsonl(train_path)
    validation_rows = read_jsonl(validation_path)
    return protocol, train_rows, validation_rows


def validate_development_rows(
    train_rows: Sequence[dict[str, object]],
    validation_rows: Sequence[dict[str, object]],
) -> dict[str, object]:
    train_ids = {str(row["utterance_id"]) for row in train_rows}
    validation_ids = {str(row["utterance_id"]) for row in validation_rows}
    if len(train_ids) != len(train_rows) or len(validation_ids) != len(validation_rows):
        raise RuntimeError("duplicate ID inside development snapshots")
    if train_ids & validation_ids:
        raise RuntimeError("TRAIN/VALIDATION ID overlap")
    if any(str(row["source_split"]) == "test" or str(row["split"]) == "test" for row in train_rows + validation_rows):
        raise RuntimeError("strict scope guard: upstream source-split=test is forbidden in development")
    train_text = {str(row["normalized_transcription"]) for row in train_rows}
    validation_text = {str(row["normalized_transcription"]) for row in validation_rows}
    if train_text & validation_text:
        raise RuntimeError("TRAIN/VALIDATION exact transcript overlap")
    for scope, rows in (("TRAIN", train_rows), ("VALIDATION", validation_rows)):
        for row in rows:
            tokens = tuple(str(token) for token in row["tokens"])
            forms = target_forms_in_tokens(tokens)
            label = int(row["label"])
            if bool(forms) != bool(label) or tuple(row["target_forms_present"]) != forms:
                raise RuntimeError(f"{scope} label/form mismatch: {row['utterance_id']}")
    train_positive = sum(int(row["label"]) for row in train_rows)
    validation_positive = sum(int(row["label"]) for row in validation_rows)
    if (train_positive, validation_positive) != (267, 57):
        raise RuntimeError(f"unexpected positive development counts: {train_positive}/{validation_positive}")
    return {
        "train_count": len(train_rows),
        "train_positive": train_positive,
        "train_negative": len(train_rows) - train_positive,
        "train_hours": sum(float(row["duration"]) for row in train_rows) / 3600.0,
        "validation_count": len(validation_rows),
        "validation_positive": validation_positive,
        "validation_negative": len(validation_rows) - validation_positive,
        "validation_hours": sum(float(row["duration"]) for row in validation_rows) / 3600.0,
        "cross_id_overlap": 0,
        "cross_exact_transcript_overlap": 0,
    }


def load_cached_mono(path: Path, expected_duration: float) -> np.ndarray:
    waveform, sample_rate = load_wav(path)
    if sample_rate != 16_000:
        raise RuntimeError(f"unexpected sample rate {path}: {sample_rate}")
    mono = waveform.mean(axis=0, dtype=np.float32) if waveform.ndim == 2 else waveform
    duration = mono.size / sample_rate
    if not math.isclose(duration, expected_duration, rel_tol=0.0, abs_tol=1e-6):
        raise RuntimeError(f"duration mismatch {path}: {duration} != {expected_duration}")
    if not np.all(np.isfinite(mono)):
        raise RuntimeError(f"non-finite waveform: {path}")
    return np.ascontiguousarray(mono, dtype=np.float32)


def prepare_audio_and_features(
    train_rows: list[dict[str, object]],
    validation_rows: list[dict[str, object]],
    output: Path,
    audio_cache: Path,
    allow_download: bool,
    download_workers: int,
) -> tuple[list[WaveExample], list[WaveExample], dict[str, object]]:
    # Only the two development snapshots reach this function.
    all_rows = train_rows + validation_rows
    metadata = {str(row["utterance_id"]): row for row in all_rows}
    paths = cache_audio_for_ids(
        list(metadata),
        metadata,
        audio_cache,
        allow_download=allow_download,
        workers=download_workers,
        progress=lambda message: print(message, flush=True),
    )

    row_by_id = metadata

    @lru_cache(maxsize=256)
    def cached_mono(utterance_id: str) -> np.ndarray:
        row = row_by_id[utterance_id]
        return load_cached_mono(paths[utterance_id], float(row["duration"]))

    train_snapshot_hash = sha256_file(output / "splits" / "development_train.jsonl")
    stats_path = output / "frontend_stats" / "train_logmel_stats.npz"
    if stats_path.exists():
        stats = FrontendStats.load(stats_path, FrontendConfig())
        if stats.train_manifest_sha256 != train_snapshot_hash:
            raise RuntimeError("existing frontend stats belong to another TRAIN snapshot")
    else:
        print("computing TRAIN-only frontend normalization statistics", flush=True)
        stats = compute_frontend_stats(
            train_rows,
            lambda row: cached_mono(str(row["utterance_id"])),
            train_snapshot_hash,
        )
        stats.save(
            stats_path,
            scope="new kanal TRAIN positive+negative only",
            train_utterances=len(train_rows),
        )
    frontend = LogMelFrontend(FrontendConfig(), stats)

    def materialize(rows: Sequence[dict[str, object]], scope: str) -> list[WaveExample]:
        result: list[WaveExample] = []
        for index, row in enumerate(rows, 1):
            utterance_id = str(row["utterance_id"])
            features = frontend(cached_mono(utterance_id), 16_000, normalize=True)
            result.append(
                WaveExample(
                    utterance_id=utterance_id,
                    transcription=str(row["transcription"]),
                    normalized_transcription=str(row["normalized_transcription"]),
                    tokens=tuple(str(token) for token in row["tokens"]),
                    target_forms_present=tuple(str(form) for form in row["target_forms_present"]),
                    target_position=str(row["target_position"]),
                    label=int(row["label"]),
                    duration_seconds=float(row["duration"]),
                    audio_path=str(paths[utterance_id]),
                    sample_rate=16_000,
                    clean_features=features,
                )
            )
            if index % 500 == 0 or index == len(rows):
                print(f"materialized {scope} clean features: {index}/{len(rows)}", flush=True)
        return result

    train_examples = materialize(train_rows, "TRAIN")
    validation_examples = materialize(validation_rows, "VALIDATION")
    cached_mono.cache_clear()
    stats_summary = {
        "path": str(stats_path.relative_to(ROOT)),
        "sha256": sha256_file(stats_path),
        "frontend_config_sha256": stats.config_sha256,
        "train_snapshot_sha256": stats.train_manifest_sha256,
        "frame_count": stats.frame_count,
        "mean": stats.mean.tolist(),
        "std": stats.std.tolist(),
        "scope": "TRAIN only",
    }
    write_json(output / "frontend_stats" / "summary.json", stats_summary)
    return train_examples, validation_examples, stats_summary


def evaluation_batches(
    examples: Sequence[WaveExample],
    batch_size: int,
) -> Iterator[dict[str, object]]:
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        yield collate_features(batch, [example.clean_features for example in batch])


def infer_topk_records(
    model: CausalKWSBaseline,
    examples: Sequence[WaveExample],
    batch_size: int,
    postprocess: PostprocessConfig,
) -> list[InferenceRecord]:
    model.eval()
    records: list[InferenceRecord] = []
    with torch.no_grad():
        for batch in evaluation_batches(examples, batch_size):
            temporal = model(batch["inputs"])
            valid_lengths = model.output_lengths(batch["input_lengths"])
            pooled = pool_topk(temporal, valid_lengths)
            if not torch.isfinite(temporal).all() or not torch.isfinite(pooled).all():
                raise RuntimeError("validation inference produced NaN/Inf")
            for index, utterance_id in enumerate(batch["utterance_ids"]):
                valid = int(valid_lengths[index].item())
                logits = temporal[index, 0, :valid].cpu().numpy().astype(np.float32)
                records.append(
                    InferenceRecord(
                        utterance_id=str(utterance_id),
                        label=int(batch["labels"][index].item()),
                        duration_seconds=float(batch["durations_seconds"][index].item()),
                        pooled_logit=float(pooled[index].item()),
                        temporal_logits=logits,
                        smoothed_probabilities=temporal_logits_to_smoothed_probabilities(logits, postprocess),
                    )
                )
    return records


def checkpoint_payload(
    *,
    model: CausalKWSBaseline,
    optimizer: torch.optim.Optimizer,
    arm: str,
    seed: int,
    epoch: int,
    validation_metrics: dict[str, object],
    protocol_sha256: str,
) -> dict[str, object]:
    stored_validation = {
        key: value
        for key, value in validation_metrics.items()
        if key not in {"labels", "pooled_logits", "max_frame_logits"}
    }
    return {
        "format_version": "kanal-controlled-kws-v1",
        "arm": arm,
        "seed": seed,
        "best_epoch": epoch,
        "model_config": BaselineConfig().as_dict(),
        "sampler_config": SamplerConfig().as_dict(),
        "training_config": KanalTrainingConfig().as_dict(),
        "augmentation_config": AugmentationConfig().as_dict() if arm == "ACOUSTIC_AUGMENTATION" else None,
        "checkpoint_selection": CheckpointConfig().as_dict(),
        "validation_metrics": stored_validation,
        "protocol_sha256": protocol_sha256,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "runtime": runtime_versions(),
    }


def train_one_run(
    *,
    arm: str,
    seed: int,
    train_examples: Sequence[WaveExample],
    validation_examples: Sequence[WaveExample],
    output: Path,
    protocol_sha256: str,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    if arm not in {"CLEAN_BASELINE", "ACOUSTIC_AUGMENTATION"}:
        raise ValueError(arm)
    training = KanalTrainingConfig()
    sampler_config = SamplerConfig()
    augmentation = AugmentationConfig()
    checkpoint_selection = CheckpointConfig()
    augmented_frontend = LogMelFrontend(FrontendConfig(), frontend_stats_global)
    set_deterministic_runtime(seed, training.torch_threads)
    model = CausalKWSBaseline(BaselineConfig()).cpu()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    labels = [example.label for example in train_examples]
    sampler = PositiveOnceBatchSampler(labels, sampler_config, seed)
    train_negatives = [example for example in train_examples if example.label == 0]
    checkpoint_path = output / ("clean" if arm == "CLEAN_BASELINE" else "augmented") / "checkpoints" / f"seed_{seed}.pt"
    history: list[dict[str, object]] = []
    augmentation_counts: Counter[tuple[str, int]] = Counter()
    peak_rescales: Counter[int] = Counter()
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0

    @lru_cache(maxsize=256)
    def load_example_mono(audio_path: str, duration: float) -> np.ndarray:
        return load_cached_mono(Path(audio_path), duration)

    def background_loader(example: WaveExample) -> np.ndarray:
        return load_example_mono(example.audio_path, example.duration_seconds)

    for epoch in range(1, training.max_epochs + 1):
        started = time.perf_counter()
        sampler.set_epoch(epoch - 1)
        sampler_stats = sampler.statistics()
        model.train()
        loss_total = 0.0
        presentation_count = 0
        global_slot = 0
        for indices in sampler:
            selected = [train_examples[index] for index in indices]
            features: list[np.ndarray] = []
            for example in selected:
                if arm == "CLEAN_BASELINE":
                    category = "clean"
                    feature = example.clean_features
                    peak_rescaled = False
                else:
                    rng = deterministic_presentation_rng(seed, epoch, global_slot, example.utterance_id)
                    waveform = load_example_mono(example.audio_path, example.duration_seconds)
                    augmented, details = augment_waveform(
                        example,
                        waveform,
                        train_negatives,
                        background_loader,
                        rng,
                        augmentation,
                    )
                    feature = augmented_frontend(augmented, 16_000, normalize=True)
                    category = str(details["category"])
                    peak_rescaled = bool(details["peak_rescaled"])
                augmentation_counts[(category, example.label)] += 1
                peak_rescales[example.label] += int(peak_rescaled)
                features.append(feature)
                global_slot += 1
            batch = collate_features(selected, features)
            optimizer.zero_grad(set_to_none=True)
            temporal = model(batch["inputs"])
            valid_lengths = model.output_lengths(batch["input_lengths"])
            pooled = pool_topk(temporal, valid_lengths, training.top_k)
            loss = criterion(pooled, batch["labels"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"{arm} seed {seed} epoch {epoch}: NaN/Inf loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training.gradient_clip_norm)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"{arm} seed {seed} epoch {epoch}: NaN/Inf gradient")
            optimizer.step()
            loss_total += float(loss.item()) * len(selected)
            presentation_count += len(selected)

        validation_metrics = validation_clip_metrics(
            model,
            evaluation_batches(validation_examples, training.validation_batch_size),
            torch.device("cpu"),
        )
        current_auc = float(validation_metrics["max_frame_roc_auc"])
        improved = current_auc > best_auc + checkpoint_selection.min_delta
        epoch_result = {
            "epoch": epoch,
            "train_balanced_sampler_loss": loss_total / presentation_count,
            "validation_loss": validation_metrics["loss"],
            "validation_balanced_loss": validation_metrics["balanced_loss"],
            "validation_clip_roc_auc": validation_metrics["clip_roc_auc"],
            "validation_max_frame_roc_auc": current_auc,
            "sampler": sampler_stats,
            "epoch_seconds": time.perf_counter() - started,
            "best": improved,
        }
        if improved:
            best_auc = current_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    arm=arm,
                    seed=seed,
                    epoch=epoch,
                    validation_metrics=validation_metrics,
                    protocol_sha256=protocol_sha256,
                ),
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        history.append(epoch_result)
        print(
            json.dumps(
                {
                    "arm": arm,
                    "seed": seed,
                    "epoch": epoch,
                    "loss": epoch_result["train_balanced_sampler_loss"],
                    "val_clip_auc": epoch_result["validation_clip_roc_auc"],
                    "val_max_frame_auc": current_auc,
                    "best": improved,
                    "seconds": epoch_result["epoch_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if epochs_without_improvement >= checkpoint_selection.patience:
            break

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload["protocol_sha256"] != protocol_sha256:
        raise RuntimeError("checkpoint/protocol mismatch")
    model.load_state_dict(payload["model_state_dict"])
    load_example_mono.cache_clear()
    counts_by_label: dict[str, dict[str, int]] = defaultdict(dict)
    for (category, label), count in sorted(augmentation_counts.items()):
        counts_by_label[str(label)][category] = count
    result = {
        "arm": arm,
        "seed": seed,
        "checkpoint": display_path(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selected_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_max_frame_roc_auc": best_auc,
        "sampler_first_epoch": history[0]["sampler"],
        "sampler_last_epoch": history[-1]["sampler"],
        "augmentation_presentations_by_label_and_category": dict(counts_by_label),
        "peak_rescales_by_label": {str(key): value for key, value in peak_rescales.items()},
        "history": history,
    }
    branch = "clean" if arm == "CLEAN_BASELINE" else "augmented"
    write_json(output / branch / "metrics" / f"history_seed_{seed}.json", result)
    return model, result


def record_score(record: InferenceRecord) -> float:
    return float(np.max(record.smoothed_probabilities))


def diagnostic_reason(example: WaveExample, record: InferenceRecord) -> str:
    if example.label:
        return f"positive:{example.target_position}; forms={','.join(example.target_forms_present)}"
    prefix_tokens = [token for token in example.tokens if token.startswith("канал")]
    if prefix_tokens:
        return "other-lemma causal continuation: " + ",".join(prefix_tokens)
    close = [token for token in example.tokens if token_is_confusable(token)]
    if close:
        return "grapheme-phonetic approximate confusable: " + ",".join(close)
    if len(example.tokens) <= 2:
        return "short utterance / possible boundary cue"
    return "no deterministic transcript-only reason"


def serialize_record(
    record: InferenceRecord,
    examples: dict[str, WaveExample],
    threshold: float,
    postprocess: PostprocessConfig,
) -> dict[str, object]:
    example = examples[record.utterance_id]
    events = event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames)
    return {
        "utterance_id": record.utterance_id,
        "transcript": example.transcription,
        "normalized_transcript": example.normalized_transcription,
        "score": record_score(record),
        "topk_pooled_logit": record.pooled_logit,
        "keyword_forms": list(example.target_forms_present),
        "keyword_absent": not bool(example.target_forms_present),
        "target_position": example.target_position,
        "duration_seconds": example.duration_seconds,
        "event_count": len(events),
        "diagnostic_reason": diagnostic_reason(example, record),
    }


def evaluate_run(
    *,
    model: CausalKWSBaseline,
    training_result: dict[str, object],
    validation_examples: Sequence[WaveExample],
    validation_metadata: dict[str, dict[str, object]],
    protocol: dict[str, object],
    output: Path,
) -> tuple[dict[str, object], list[InferenceRecord]]:
    training = KanalTrainingConfig()
    postprocess = PostprocessConfig()
    records = infer_topk_records(
        model,
        validation_examples,
        training.validation_batch_size,
        postprocess,
    )
    clip = validation_clip_metrics(
        model,
        evaluation_batches(validation_examples, training.validation_batch_size),
        torch.device("cpu"),
    )
    primary_budget = float(protocol["evaluation"]["primary_operating_point"]["fa_per_hour"])
    threshold, primary = select_threshold_for_fa_budget(records, primary_budget, postprocess)
    nearby_budgets = [float(value) for value in protocol["evaluation"]["nearby_fa_per_hour"]]
    curve = compact_det_curve(records, postprocess, nearby_budgets)
    positions = position_frr(records, validation_metadata, threshold, postprocess)
    examples_by_id = {example.utterance_id: example for example in validation_examples}
    negatives = sorted((record for record in records if record.label == 0), key=record_score, reverse=True)
    positives = sorted((record for record in records if record.label == 1), key=record_score)
    fps = [
        record
        for record in negatives
        if event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames)
    ]
    fns = [
        record
        for record in positives
        if not event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames)
    ]
    error_payload = {
        "scope": "VALIDATION only",
        "arm": training_result["arm"],
        "seed": training_result["seed"],
        "threshold": threshold,
        "highest_scoring_validation_negatives": [
            serialize_record(record, examples_by_id, threshold, postprocess) for record in negatives[:25]
        ],
        "lowest_scoring_validation_positives": [
            serialize_record(record, examples_by_id, threshold, postprocess) for record in positives[:25]
        ],
        "false_positives_at_primary_operating_point": [
            serialize_record(record, examples_by_id, threshold, postprocess) for record in fps
        ],
        "false_negatives_at_primary_operating_point": [
            serialize_record(record, examples_by_id, threshold, postprocess) for record in fns
        ],
        "target_family_changed_after_error_review": False,
    }
    branch = "clean" if training_result["arm"] == "CLEAN_BASELINE" else "augmented"
    seed = int(training_result["seed"])
    write_json(output / "error_analysis" / f"{branch}_seed_{seed}.json", error_payload)
    stored_clip = {
        key: value for key, value in clip.items() if key not in {"labels", "pooled_logits", "max_frame_logits"}
    }
    metrics = {
        **{key: value for key, value in training_result.items() if key != "history"},
        "scope": "VALIDATION only",
        "clip_metrics": stored_clip,
        "primary_operating_point": primary,
        "position_frr_at_primary": positions,
        "det_curve": curve,
        "error_counts": {
            "false_positive_utterances": len(fps),
            "false_negative_utterances": len(fns),
        },
    }
    write_json(output / branch / "metrics" / f"seed_{seed}.json", metrics)
    write_json(output / "metrics" / f"det_{branch}_seed_{seed}.json", curve)
    return metrics, records


def aggregate_results(results: Sequence[dict[str, object]]) -> dict[str, object]:
    fields = {
        "selected_epoch": [float(result["selected_epoch"]) for result in results],
        "clip_roc_auc": [float(result["clip_metrics"]["clip_roc_auc"]) for result in results],
        "max_frame_roc_auc": [float(result["clip_metrics"]["max_frame_roc_auc"]) for result in results],
        "primary_frr": [float(result["primary_operating_point"]["frr"]) for result in results],
        "primary_fa_per_hour": [float(result["primary_operating_point"]["fa_per_hour"]) for result in results],
        "primary_false_rejects": [float(result["primary_operating_point"]["false_rejects"]) for result in results],
        "primary_false_activations": [float(result["primary_operating_point"]["false_activations"]) for result in results],
        "middle_primary_frr": [
            float(result["position_frr_at_primary"]["middle"]["frr"]) for result in results
        ],
    }
    return {key: mean_sample_std(values) for key, values in fields.items()}


def select_verdict(
    clean_results: Sequence[dict[str, object]],
    augmented_results: Sequence[dict[str, object]],
) -> dict[str, object]:
    gate = ValidationGateConfig()
    arm_results = {"CLEAN_BASELINE": clean_results, "ACOUSTIC_AUGMENTATION": augmented_results}
    working: dict[str, dict[str, object]] = {}
    for arm, results in arm_results.items():
        aucs = [float(result["clip_metrics"]["max_frame_roc_auc"]) for result in results]
        frrs = [float(result["primary_operating_point"]["frr"]) for result in results]
        middle = [float(result["position_frr_at_primary"]["middle"]["frr"]) for result in results]
        checks = {
            "mean_max_frame_auc": statistics.mean(aucs),
            "minimum_seed_max_frame_auc": min(aucs),
            "mean_primary_frr": statistics.mean(frrs),
            "mean_middle_primary_frr": statistics.mean(middle),
        }
        checks["passes"] = (
            checks["mean_max_frame_auc"] >= gate.working_min_mean_max_frame_auc
            and checks["minimum_seed_max_frame_auc"] >= gate.working_min_seed_max_frame_auc
            and checks["mean_primary_frr"] <= gate.working_max_mean_primary_frr
            and checks["mean_middle_primary_frr"] <= gate.working_max_mean_middle_primary_frr
        )
        working[arm] = checks
    pipeline_working = any(bool(value["passes"]) for value in working.values())
    clean_frr = [float(result["primary_operating_point"]["frr"]) for result in clean_results]
    augmented_frr = [float(result["primary_operating_point"]["frr"]) for result in augmented_results]
    paired_improvement_pp = [100.0 * (clean - augmented) for clean, augmented in zip(clean_frr, augmented_frr)]
    mean_improvement_pp = statistics.mean(paired_improvement_pp)
    improved_seed_count = sum(value > 0 for value in paired_improvement_pp)
    clean_auc = statistics.mean(float(result["clip_metrics"]["max_frame_roc_auc"]) for result in clean_results)
    augmented_auc = statistics.mean(float(result["clip_metrics"]["max_frame_roc_auc"]) for result in augmented_results)
    auc_drop = clean_auc - augmented_auc
    augmentation_helped = (
        pipeline_working
        and mean_improvement_pp >= gate.augmentation_min_mean_frr_improvement_pp
        and improved_seed_count >= gate.augmentation_min_improved_seed_count
        and auc_drop <= gate.augmentation_max_mean_auc_drop
    )
    if not pipeline_working:
        verdict = "PIPELINE_FAILURE"
        augmentation_verdict = "NOT_ASSESSED_AS_PIPELINE_FAILED"
    elif augmentation_helped:
        verdict = "WORKING_CONTROLLED_KWS"
        augmentation_verdict = "AUGMENTATION_HELPED"
    else:
        verdict = "WORKING_CONTROLLED_KWS"
        augmentation_verdict = "NO_AUGMENTATION_GAIN"
    return {
        "pipeline_verdict": verdict,
        "augmentation_verdict": augmentation_verdict,
        "arm_working_checks": working,
        "paired_primary_frr_improvement_percentage_points": paired_improvement_pp,
        "mean_primary_frr_improvement_percentage_points": mean_improvement_pp,
        "improved_seed_count": improved_seed_count,
        "mean_max_frame_auc_drop_clean_minus_augmented": auc_drop,
        "gate": gate.as_dict(),
        "test_fa_confusable_action": "KEEP_SEALED; STOP after validation in this task",
    }


def hard_negative_analysis(
    *,
    arm: str,
    result: dict[str, object],
    train_examples: Sequence[WaveExample],
    output: Path,
) -> dict[str, object]:
    checkpoint_path = ROOT / str(result["checkpoint"])
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CausalKWSBaseline(BaselineConfig())
    model.load_state_dict(payload["model_state_dict"])
    negatives = [example for example in train_examples if example.label == 0]
    records = infer_topk_records(model, negatives, KanalTrainingConfig().validation_batch_size, PostprocessConfig())
    examples_by_id = {example.utterance_id: example for example in negatives}
    ordered = sorted(records, key=record_score, reverse=True)
    items = [
        serialize_record(
            record,
            examples_by_id,
            float(result["primary_operating_point"]["threshold"]),
            PostprocessConfig(),
        )
        for record in ordered[:100]
    ]
    payload_out = {
        "scope": "TRAIN negatives only",
        "analysis_only": True,
        "retraining_performed": False,
        "arm": arm,
        "representative_seed_selected_by_validation_max_frame_auc": result["seed"],
        "checkpoint": result["checkpoint"],
        "highest_scoring_train_negatives": items,
    }
    branch = "clean" if arm == "CLEAN_BASELINE" else "augmented"
    write_json(output / "error_analysis" / f"hard_negative_candidates_{branch}.json", payload_out)
    return payload_out


def write_det_comparison(
    all_results: Sequence[dict[str, object]],
    path: Path,
) -> None:
    width, height = 920, 600
    left, right, top, bottom = 90, 40, 50, 80
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_min, x_max = math.log10(0.1), math.log10(10.0)

    def x_position(value: float) -> float:
        return left + (math.log10(max(0.1, value)) - x_min) / (x_max - x_min) * plot_width

    def y_position(value: float) -> float:
        return top + (1.0 - value) * plot_height

    colors = {"CLEAN_BASELINE": "#2468a2", "ACOUSTIC_AUGMENTATION": "#c35a2c"}
    lines: list[str] = []
    for result in all_results:
        points = " ".join(
            f"{x_position(float(point['fa_per_hour'])):.2f},{y_position(float(point['frr'])):.2f}"
            for point in result["det_curve"]
        )
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{colors[str(result["arm"])]}" '
            f'stroke-width="2" opacity="0.65"/>'
        )
    grid: list[str] = []
    for value in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        x = x_position(value)
        grid.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#e3e6e4"/>')
        grid.append(f'<text x="{x:.2f}" y="{top + plot_height + 24}" text-anchor="middle" font-size="13">{value:g}</text>')
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_position(value)
        grid.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e3e6e4"/>')
        grid.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-size="13">{value:.2f}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#fafbfa"/>
<text x="{left}" y="30" font-family="sans-serif" font-size="20">`канал` validation DET: CLEAN vs AUGMENTED</text>
<g font-family="sans-serif" fill="#34433a">{''.join(grid)}</g>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#27362d"/>
<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#27362d"/>
{''.join(lines)}
<line x1="{x_position(1.0):.2f}" y1="{top}" x2="{x_position(1.0):.2f}" y2="{top + plot_height}" stroke="#5d5d5d" stroke-dasharray="5 5"/>
<text x="{width / 2}" y="{height - 20}" text-anchor="middle" font-family="sans-serif" font-size="14">FA/hour (log; empirical validation operating points)</text>
<text x="22" y="{height / 2}" transform="rotate(-90 22 {height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">event FRR</text>
<line x1="{left + 500}" y1="30" x2="{left + 535}" y2="30" stroke="#2468a2" stroke-width="3"/><text x="{left + 542}" y="35" font-family="sans-serif" font-size="13">CLEAN</text>
<line x1="{left + 620}" y1="30" x2="{left + 655}" y2="30" stroke="#c35a2c" stroke-width="3"/><text x="{left + 662}" y="35" font-family="sans-serif" font-size="13">AUGMENTED</text>
</svg>'''
    atomic_write_text(path, svg + "\n")


def report_markdown(
    *,
    protocol: dict[str, object],
    inventory: dict[str, object],
    development_inventory: dict[str, object],
    summary: dict[str, object],
    representative_errors: dict[str, dict[str, object]],
) -> str:
    run_rows = []
    for result in summary["run_results"]:
        primary = result["primary_operating_point"]
        frr_ci = primary["frr_wilson_95"]
        fa_ci = primary["fa_per_hour_poisson_exact_95"]
        run_rows.append(
            f"| {result['arm']} | {result['seed']} | {result['selected_epoch']} | "
            f"{result['clip_metrics']['clip_roc_auc']:.4f} | {result['clip_metrics']['max_frame_roc_auc']:.4f} | "
            f"{100*primary['frr']:.2f}% [{100*frr_ci[0]:.2f}, {100*frr_ci[1]:.2f}] | "
            f"{primary['fa_per_hour']:.4f} [{fa_ci[0]:.4f}, {fa_ci[1]:.4f}] | "
            f"{primary['false_rejects']} | {primary['false_activations']} |"
        )
    aggregate_rows = []
    for arm, values in summary["aggregate"].items():
        aggregate_rows.append(
            f"| {arm} | {100*values['primary_frr']['mean']:.2f}% ± {100*values['primary_frr']['sample_std']:.2f} pp | "
            f"{values['primary_fa_per_hour']['mean']:.4f} ± {values['primary_fa_per_hour']['sample_std']:.4f} | "
            f"{values['clip_roc_auc']['mean']:.4f} ± {values['clip_roc_auc']['sample_std']:.4f} | "
            f"{values['max_frame_roc_auc']['mean']:.4f} ± {values['max_frame_roc_auc']['sample_std']:.4f} |"
        )
    nearby_budgets = sorted({
        float(point["requested_fa_budget_per_hour"])
        for result in summary["run_results"]
        for point in result["det_curve"]
    })
    nearby_rows = []
    for budget in nearby_budgets:
        arm_values = {}
        for arm in ("CLEAN_BASELINE", "ACOUSTIC_AUGMENTATION"):
            frr_values = []
            fa_values = []
            for result in summary["run_results"]:
                if result["arm"] != arm:
                    continue
                matches = [
                    point for point in result["det_curve"]
                    if math.isclose(float(point["requested_fa_budget_per_hour"]), budget, abs_tol=1e-12)
                ]
                if matches:
                    frr_values.append(float(matches[0]["frr"]))
                    fa_values.append(float(matches[0]["fa_per_hour"]))
            arm_values[arm] = (statistics.mean(frr_values), statistics.mean(fa_values)) if frr_values else None
        if all(arm_values.values()):
            nearby_rows.append(
                f"| {budget:.4f} | {100*arm_values['CLEAN_BASELINE'][0]:.2f}% | "
                f"{100*arm_values['ACOUSTIC_AUGMENTATION'][0]:.2f}% | "
                f"{arm_values['CLEAN_BASELINE'][1]:.4f} / {arm_values['ACOUSTIC_AUGMENTATION'][1]:.4f} |"
            )
    example_rows = []
    for arm, payload in representative_errors.items():
        fps = payload["false_positives_at_primary_operating_point"][:3]
        fns = payload["false_negatives_at_primary_operating_point"][:3]
        for kind, items in (("FP", fps), ("FN", fns)):
            for item in items:
                transcript = str(item["transcript"]).replace("|", "\\|")
                example_rows.append(
                    f"| {arm} | {kind} | `{item['utterance_id']}` | {item['score']:.5f} | "
                    f"{item['duration_seconds']:.3f} | {transcript} | {item['diagnostic_reason']} |"
                )
    if not example_rows:
        example_rows.append("| — | — | — | — | — | No FP/FN at the selected primary point. | — |")
    train_pos = inventory["assignments"]["train_positive"]
    train_neg = inventory["assignments"]["train_negative"]
    validation_pos = inventory["assignments"]["validation_positive"]
    validation_neg = inventory["assignments"]["validation_negative"]
    final_fa = inventory["assignments"]["final_fa_holdout"]
    confusable = inventory["assignments"]["phonetic_confusable"]
    sampler = summary["run_results"][0]["sampler_first_epoch"]
    verdict = summary["verdict"]
    augmentation_details = summary["augmentation_presentation_summary"]
    return f"""# `канал`: CLEAN baseline vs acoustic augmentation

## Validation result

**Pipeline verdict: `{verdict['pipeline_verdict']}`.**  
**Augmentation verdict: `{verdict['augmentation_verdict']}`.**

The primary predeclared comparison is event FRR at a validation budget of **1.0 FA/hour**. TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE were not opened; this report stops at validation.

## Frozen experiment

- Target family: `{', '.join(TARGET_FORMS)}`.
- Real positives: 382 total; TRAIN/VALIDATION/sealed TEST = {train_pos['utterances']}/{validation_pos['utterances']}/{inventory['assignments']['test_positive']['utterances']}.
- Negative hours: TRAIN {train_neg['negative_hours']:.6f} h; VALIDATION {validation_neg['negative_hours']:.6f} h; sealed FINAL_FA {final_fa['negative_hours']:.6f} h; sealed confusable {confusable['negative_hours']:.6f} h.
- Frontend: 16 kHz mono, 25 ms / 10 ms, 40 natural-log Mel bands, `center=False`; normalization recomputed from new TRAIN only.
- Model: unchanged Standard Causal Conv1D, {protocol['model']['parameter_count']:,} parameters, 59-frame receptive field.
- Loss: BCE over mean TOP-K(`k=3`) valid temporal logits. Optimizer: AdamW, lr 1e-3, weight decay 1e-4, clip norm 1.0.
- Checkpoint: maximize validation clip max-frame ROC AUC, patience 6, min_delta 1e-4.
- Seeds: 17, 29, 43; exactly two arms × three seeds = six runs.

Split integrity is ID-disjoint and exact/declared-near-transcript-disjoint. Development TRAIN/VALIDATION overlap is {development_inventory['cross_id_overlap']} IDs and {development_inventory['cross_exact_transcript_overlap']} exact transcripts. Speaker/session/recording disjointness remains unverifiable because those metadata do not exist.

## Sampler semantics

Each epoch has **{sampler['total_batches']} batches**. It presents all **{sampler['unique_positives']}/{sampler['available_positives']} unique TRAIN positives**, with presentations per positive mean/p50/p95 = **{sampler['presentations_per_positive_mean']:.3f}/{sampler['presentations_per_positive_p50']:.1f}/{sampler['presentations_per_positive_p95']:.1f}**. Negative coverage is **{sampler['unique_negatives']}/{sampler['available_negatives']} = {100*sampler['negative_coverage_fraction']:.2f}% per epoch**. The sampled ID sequence is identical between arms for the same seed.

## Augmentation formulation

The augmented arm uses stochastic on-the-fly views: 30% clean, 20% gain only, 20% background only, and 30% gain plus background. Gain is uniform in [-6, +6] dB. Background is a different TRAIN-negative utterance only and is RMS-scaled to a uniform 5–20 dB SNR. Any over-peak mixture is globally rescaled, preserving SNR; NaN/Inf and zero-energy cases are guarded. The policy and ranges are identical for both labels.

Observed presentation counts across the three runs are stored in `metrics/summary.json`: `{json.dumps(augmentation_details, ensure_ascii=False)}`. These are stochastic views of **267 real TRAIN positives**, not new independent observations.

## Six validation runs

| arm | seed | epoch | clip ROC AUC | max-frame ROC AUC | FRR @ 1.0 budget, Wilson 95% | observed FA/h, Poisson 95% | FR | FA events |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
{chr(10).join(run_rows)}

## Mean ± sample std

| arm | primary FRR | observed FA/h | clip ROC AUC | max-frame ROC AUC |
| --- | --- | --- | --- | --- |
{chr(10).join(aggregate_rows)}

Paired CLEAN−AUGMENTED primary-FRR improvements by seed are `{verdict['paired_primary_frr_improvement_percentage_points']}` percentage points; mean = **{verdict['mean_primary_frr_improvement_percentage_points']:.3f} pp**, with improvement in **{verdict['improved_seed_count']}/3** paired seeds. The predeclared AUGMENTATION_HELPED gate requires ≥5.0 pp mean improvement, ≥2/3 improved seeds, and no mean max-frame-AUC drop greater than 0.01.

## DET context

| requested FA/h budget | CLEAN mean FRR | AUGMENTED mean FRR | mean observed FA/h CLEAN / AUG |
| ---: | ---: | ---: | ---: |
{chr(10).join(nearby_rows)}

The validation negative duration is {validation_neg['negative_hours']:.6f} h, so one event is {validation_neg['one_event_fa_per_hour_step']:.6f} FA/h. Zero events have approximate `3/T = {validation_neg['zero_event_approx_one_sided_95_upper_fa_per_hour']:.6f}` FA/h and exact two-sided Poisson upper 95% bound {validation_neg['zero_event_exact_two_sided_95_upper_fa_per_hour']:.6f} FA/h. The primary point permits at most {protocol['evaluation']['primary_operating_point']['maximum_observed_events']} observed events; zero FA is not required.

The paired DET artifact is `artifacts/kanal_controlled/metrics/validation_det_comparison.svg`.

## Validation error examples

| arm | type | utterance_id | score | duration s | transcript | diagnostic reason |
| --- | --- | --- | ---: | ---: | --- | --- |
{chr(10).join(example_rows)}

Full per-run top negatives, low positives, FP and FN lists are under `artifacts/kanal_controlled/error_analysis/`. Transcript-only diagnostics explicitly check for omitted target forms, other-lemma `канал…` continuations, and approximate phonetic confusables. The target family was not changed after error inspection.

The top 100 TRAIN-negative scores for one validation-selected representative checkpoint per arm are also saved there. This is analysis only: no hard-negative retraining was performed.

## What the validation result can and cannot establish

The frozen gate calls a pipeline working only if at least one arm has mean max-frame AUC ≥0.90, every seed ≥0.80, mean primary FRR ≤50%, and mean middle-position FRR ≤55%. This is deliberately much better than the 98.25% pre-specified low-resource `алиса` FRR, while requiring performance on naturally middle-positioned target examples.

Limitations remain material:

- only 382 real positives exist, and validation has only 57;
- speaker/session metadata are absent;
- augmentation does not create independent samples;
- Golos farfield contains cut utterances rather than continuous always-on streams;
- only one compact architecture is tested;
- production-level low FA/hour requires far more independent negative audio.

**STOP:** no TEST, FINAL_FA_HOLDOUT, or PHONETIC_CONFUSABLE evaluation; no DSConv, architecture/loss/target change, extra seed, or hard-negative retraining.
"""


# Assigned after TRAIN-only stats are computed and before any training call.
frontend_stats_global: FrontendStats


def main() -> None:
    global frontend_stats_global
    args = parse_args()
    protocol, train_rows, validation_rows = protocol_and_rows(args.output)
    development_inventory = validate_development_rows(train_rows, validation_rows)
    inventory = protocol["frozen_split_summary"]
    # Only frozen aggregate evidence is used; sealed ID manifests are never opened here.
    protocol_sha256 = sha256_file(args.output / "protocol.json")
    train_examples, validation_examples, frontend_summary = prepare_audio_and_features(
        train_rows,
        validation_rows,
        args.output,
        args.audio_cache,
        args.download_missing,
        args.download_workers,
    )
    frontend_stats_global = FrontendStats.load(
        args.output / "frontend_stats" / "train_logmel_stats.npz",
        FrontendConfig(),
    )
    validation_metadata = {str(row["utterance_id"]): row for row in validation_rows}

    run_results: list[dict[str, object]] = []
    records_by_run: dict[tuple[str, int], list[InferenceRecord]] = {}
    for arm in ("CLEAN_BASELINE", "ACOUSTIC_AUGMENTATION"):
        for seed in TRAINING_SEEDS:
            print(f"starting frozen run {arm} seed={seed}", flush=True)
            model, training_result = train_one_run(
                arm=arm,
                seed=seed,
                train_examples=train_examples,
                validation_examples=validation_examples,
                output=args.output,
                protocol_sha256=protocol_sha256,
            )
            metrics, records = evaluate_run(
                model=model,
                training_result=training_result,
                validation_examples=validation_examples,
                validation_metadata=validation_metadata,
                protocol=protocol,
                output=args.output,
            )
            run_results.append(metrics)
            records_by_run[(arm, seed)] = records

    clean_results = [result for result in run_results if result["arm"] == "CLEAN_BASELINE"]
    augmented_results = [result for result in run_results if result["arm"] == "ACOUSTIC_AUGMENTATION"]
    aggregate = {
        "CLEAN_BASELINE": aggregate_results(clean_results),
        "ACOUSTIC_AUGMENTATION": aggregate_results(augmented_results),
    }
    verdict = select_verdict(clean_results, augmented_results)

    representative_results: dict[str, dict[str, object]] = {}
    representative_errors: dict[str, dict[str, object]] = {}
    for arm, results in (("CLEAN_BASELINE", clean_results), ("ACOUSTIC_AUGMENTATION", augmented_results)):
        representative = max(
            results,
            key=lambda result: (
                float(result["clip_metrics"]["max_frame_roc_auc"]),
                -int(result["seed"]),
            ),
        )
        representative_results[arm] = representative
        branch = "clean" if arm == "CLEAN_BASELINE" else "augmented"
        representative_errors[arm] = json.loads(
            (args.output / "error_analysis" / f"{branch}_seed_{representative['seed']}.json").read_text(encoding="utf-8")
        )
        hard_negative_analysis(
            arm=arm,
            result=representative,
            train_examples=train_examples,
            output=args.output,
        )

    augmentation_summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for result in run_results:
        if result["arm"] != "ACOUSTIC_AUGMENTATION":
            continue
        for label, categories in result["augmentation_presentations_by_label_and_category"].items():
            for category, count in categories.items():
                augmentation_summary[label][category] += int(count)
    summary = {
        "experiment": "kanal-controlled-kws-v1",
        "scope": "VALIDATION only; TEST/FINAL_FA_HOLDOUT/PHONETIC_CONFUSABLE sealed",
        "protocol": str((args.output / "protocol.json").relative_to(ROOT)),
        "protocol_sha256": protocol_sha256,
        "development_inventory": development_inventory,
        "frontend_stats": frontend_summary,
        "run_matrix": {
            "CLEAN_BASELINE": list(TRAINING_SEEDS),
            "ACOUSTIC_AUGMENTATION": list(TRAINING_SEEDS),
            "total_runs": 6,
        },
        "run_results": run_results,
        "aggregate": aggregate,
        "verdict": verdict,
        "augmentation_presentation_summary": {
            label: dict(categories) for label, categories in augmentation_summary.items()
        },
        "representative_runs_for_error_and_train_negative_analysis": {
            arm: {"seed": result["seed"], "checkpoint": result["checkpoint"]}
            for arm, result in representative_results.items()
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "stop": "No TEST/FA/confusable access and no further experiment in this task",
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    write_det_comparison(run_results, args.output / "metrics" / "validation_det_comparison.svg")
    atomic_write_text(
        ROOT / "reports" / "kanal_clean_vs_augmented.md",
        report_markdown(
            protocol=protocol,
            inventory=inventory,
            development_inventory=development_inventory,
            summary=summary,
            representative_errors=representative_errors,
        ),
    )
    print(json.dumps({"verdict": verdict, "aggregate": aggregate}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
