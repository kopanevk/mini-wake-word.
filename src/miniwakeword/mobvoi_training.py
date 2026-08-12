"""Fixed-step six-run trainer for ``mobvoi-rf-controlled-v1``."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import sha256_file
from .evaluation import PostprocessConfig, binary_roc_auc
from .kanal_controlled import write_json
from .mobvoi_cache import FeatureCache
from .mobvoi_metrics import (
    MobvoiInferenceRecord,
    canonical_det,
    canonical_trigger_timing,
    frr_slice,
    max_frame_roc_auc,
    project_det,
    select_canonical_threshold,
    select_project_threshold,
)
from .mobvoi_rf_controlled import (
    EXPERIMENT_ID,
    MobvoiModelConfig,
    MobvoiTrainingConfig,
    RFControlledCausalKWS,
    TRAINING_SEEDS,
)
from .pooling import pool_temporal_logits, pooling_config_by_key


ALLOWED_ARMS = ("ORIGINAL_RF", "LONG_RF")


def classify_run_health(minimum_train_window_loss: float) -> dict[str, object]:
    config = MobvoiTrainingConfig()
    if not math.isfinite(minimum_train_window_loss) or minimum_train_window_loss < 0:
        raise ValueError("minimum TRAIN window loss must be finite and non-negative")
    escaped = minimum_train_window_loss < config.run_health_loss_threshold
    return {
        "criterion": "minimum non-overlapping 500-step mean TRAIN loss < 0.65",
        "minimum_train_window_loss": minimum_train_window_loss,
        "escaped_plateau": escaped,
        "status": "HEALTHY" if escaped else "DEGENERATE",
    }


class FixedBalancedSampler:
    """Cycle independently shuffled class inventories for exactly 20k steps."""

    def __init__(
        self,
        labels: Sequence[int],
        seed: int,
        config: MobvoiTrainingConfig | None = None,
    ) -> None:
        self.config = config or MobvoiTrainingConfig()
        values = np.asarray(labels, dtype=np.int64)
        if values.ndim != 1 or values.size == 0 or not np.all((values == 0) | (values == 1)):
            raise ValueError("sampler labels must be a non-empty binary vector")
        self.positive_indices = np.flatnonzero(values == 1).astype(np.int64)
        self.negative_indices = np.flatnonzero(values == 0).astype(np.int64)
        if self.positive_indices.size < self.config.positives_per_batch:
            raise ValueError("not enough positive examples for one balanced batch")
        if self.negative_indices.size < self.config.negatives_per_batch:
            raise ValueError("not enough negative examples for one balanced batch")
        self.generator = np.random.default_rng(seed)
        self.positive_order = self.generator.permutation(self.positive_indices)
        self.negative_order = self.generator.permutation(self.negative_indices)
        self.positive_cursor = 0
        self.negative_cursor = 0
        self.step = 0

    def _draw(self, class_name: str, count: int) -> np.ndarray:
        inventory = (
            self.positive_indices if class_name == "positive" else self.negative_indices
        )
        order_name = f"{class_name}_order"
        cursor_name = f"{class_name}_cursor"
        order = getattr(self, order_name)
        cursor = int(getattr(self, cursor_name))
        pieces: list[np.ndarray] = []
        remaining = count
        while remaining:
            available = order.size - cursor
            selected = min(available, remaining)
            pieces.append(order[cursor : cursor + selected])
            cursor += selected
            remaining -= selected
            if cursor == order.size:
                order = self.generator.permutation(inventory)
                cursor = 0
        setattr(self, order_name, order)
        setattr(self, cursor_name, cursor)
        return np.concatenate(pieces)

    def next_batch(self) -> np.ndarray:
        if self.step >= self.config.optimizer_steps:
            raise StopIteration("fixed sampler has reached exactly 20,000 steps")
        positive = self._draw("positive", self.config.positives_per_batch)
        negative = self._draw("negative", self.config.negatives_per_batch)
        batch = np.concatenate((positive, negative))
        batch = batch[self.generator.permutation(batch.size)]
        self.step += 1
        return batch

    def state_dict(self) -> dict[str, object]:
        return {
            "positive_order": self.positive_order,
            "negative_order": self.negative_order,
            "positive_cursor": self.positive_cursor,
            "negative_cursor": self.negative_cursor,
            "step": self.step,
            "generator_state": self.generator.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        positive_order = np.asarray(state["positive_order"], dtype=np.int64)
        negative_order = np.asarray(state["negative_order"], dtype=np.int64)
        if set(positive_order.tolist()) != set(self.positive_indices.tolist()):
            raise RuntimeError("sampler positive inventory changed across resume")
        if set(negative_order.tolist()) != set(self.negative_indices.tolist()):
            raise RuntimeError("sampler negative inventory changed across resume")
        self.positive_order = positive_order
        self.negative_order = negative_order
        self.positive_cursor = int(state["positive_cursor"])
        self.negative_cursor = int(state["negative_cursor"])
        self.step = int(state["step"])
        self.generator.bit_generator.state = state["generator_state"]  # type: ignore[assignment]


def configure_determinism(seed: int) -> None:
    if seed not in TRAINING_SEEDS:
        raise ValueError("seed is outside the exactly pre-registered set")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def collate_cache_batch(cache: FeatureCache, indices: Sequence[int]) -> dict[str, object]:
    if not indices:
        raise ValueError("cannot collate an empty feature batch")
    features = [cache.features(int(index)) for index in indices]
    lengths = np.asarray([item.shape[0] for item in features], dtype=np.int64)
    maximum = int(lengths.max())
    inputs = np.zeros((len(features), 40, maximum), dtype=np.float32)
    labels = np.empty(len(features), dtype=np.float32)
    for position, (index, values) in enumerate(zip(indices, features, strict=True)):
        inputs[position, :, : values.shape[0]] = values.T
        labels[position] = int(cache.row(int(index))["label"])
    return {
        "inputs": torch.from_numpy(inputs),
        "input_lengths": torch.from_numpy(lengths),
        "labels": torch.from_numpy(labels),
        "indices": np.asarray(indices, dtype=np.int64),
    }


def _evaluation_batches(cache: FeatureCache, batch_size: int) -> Sequence[range]:
    return [range(start, min(len(cache), start + batch_size)) for start in range(0, len(cache), batch_size)]


@torch.no_grad()
def evaluate_dev_checkpoint(
    model: RFControlledCausalKWS,
    cache: FeatureCache,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, float | int]:
    model.eval()
    labels: list[int] = []
    max_logits: list[float] = []
    losses: list[float] = []
    pooling = pooling_config_by_key("topk_k3")
    for indices in _evaluation_batches(cache, batch_size):
        batch = collate_cache_batch(cache, list(indices))
        inputs = batch["inputs"].to(device)
        input_lengths = batch["input_lengths"].to(device)
        label_tensor = batch["labels"].to(device)
        temporal = model(inputs)
        valid_lengths = model.output_lengths(input_lengths)
        pooled = pool_temporal_logits(temporal, valid_lengths, pooling)
        per_example = F.binary_cross_entropy_with_logits(pooled, label_tensor, reduction="none")
        for index, valid in enumerate(valid_lengths.tolist()):
            labels.append(int(label_tensor[index].item()))
            max_logits.append(float(temporal[index, 0, :valid].max().item()))
            losses.append(float(per_example[index].item()))
    return {
        "utterances": len(labels),
        "positive_count": sum(labels),
        "negative_count": len(labels) - sum(labels),
        "loss": float(np.mean(losses)),
        "max_frame_roc_auc": binary_roc_auc(labels, max_logits),
    }


@torch.no_grad()
def infer_dev_records(
    model: RFControlledCausalKWS,
    cache: FeatureCache,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> list[MobvoiInferenceRecord]:
    model.eval()
    pooling = pooling_config_by_key("topk_k3")
    records: list[MobvoiInferenceRecord] = []
    for indices in _evaluation_batches(cache, batch_size):
        index_list = list(indices)
        batch = collate_cache_batch(cache, index_list)
        inputs = batch["inputs"].to(device)
        input_lengths = batch["input_lengths"].to(device)
        temporal = model(inputs)
        valid_lengths = model.output_lengths(input_lengths)
        pooled = pool_temporal_logits(temporal, valid_lengths, pooling)
        for position, cache_index in enumerate(index_list):
            row = cache.row(cache_index)
            valid = int(valid_lengths[position].item())
            records.append(
                MobvoiInferenceRecord(
                    utterance_id=str(row["utterance_id"]),
                    label=int(row["label"]),
                    keyword_id=int(row["keyword_id"]),
                    duration_seconds=float(row["duration_seconds"]),
                    pooled_logit=float(pooled[position].item()),
                    temporal_logits=temporal[position, 0, :valid]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32),
                )
            )
    return records


def _atomic_torch_save(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez(handle, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_inference_records(path: Path, records: Sequence[MobvoiInferenceRecord]) -> None:
    offsets = np.zeros(len(records) + 1, dtype=np.int64)
    for index, record in enumerate(records):
        offsets[index + 1] = offsets[index] + record.temporal_logits.size
    flat = np.empty(offsets[-1], dtype=np.float32)
    for index, record in enumerate(records):
        flat[offsets[index] : offsets[index + 1]] = record.temporal_logits
    _atomic_npz(
        path,
        utterance_ids=np.asarray([record.utterance_id for record in records]),
        labels=np.asarray([record.label for record in records], dtype=np.int8),
        keyword_ids=np.asarray([record.keyword_id for record in records], dtype=np.int8),
        durations=np.asarray([record.duration_seconds for record in records], dtype=np.float64),
        pooled_logits=np.asarray([record.pooled_logit for record in records], dtype=np.float32),
        temporal_offsets=offsets,
        temporal_logits=flat,
    )


def _age_group(value: object) -> str:
    if value is None:
        return "missing"
    age = int(value)
    if age <= 5:
        return "03-05"
    if age <= 12:
        return "06-12"
    if age <= 17:
        return "13-17"
    if age <= 29:
        return "18-29"
    if age <= 49:
        return "30-49"
    return "50-65"


def evaluate_selected_checkpoint(
    *,
    model: RFControlledCausalKWS,
    dev_cache: FeatureCache,
    device: torch.device,
    arm: str,
    seed: int,
    output: Path,
    health: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    records = infer_dev_records(model, dev_cache, device)
    score_path = output / "metrics" / arm.lower() / f"seed_{seed}_dev_scores.npz"
    save_inference_records(score_path, records)
    canonical_threshold, canonical_primary = select_canonical_threshold(records, 0.5)
    project_threshold, project_primary = select_project_threshold(
        records, 1.0, PostprocessConfig()
    )
    metadata: dict[str, dict[str, object]] = {}
    for row in dev_cache.rows:
        value = dict(row)
        value["age_group"] = _age_group(row.get("age"))
        metadata[str(row["utterance_id"])] = value
    slice_fields = ("keyword", "distance", "noise_volume", "gender", "age_group")
    slices = {
        "metric": "canonical Mobvoi-style FRR at the seed's 0.5 FA/hour DEV threshold",
        "demographic_policy": (
            "age/gender use official row-level fields; the release metadata audit "
            "found 21/788 positive speaker IDs with inconsistent age/gender combinations"
        ),
        **{
            field: frr_slice(records, canonical_threshold, metadata, field)
            for field in slice_fields
        },
    }
    metrics = {
        "experiment_id": EXPERIMENT_ID,
        "arm": arm,
        "seed": seed,
        "run_health": health,
        "max_frame_roc_auc": max_frame_roc_auc(records),
        "canonical_primary": canonical_primary,
        "canonical_det": canonical_det(records),
        "project_primary": project_primary,
        "project_det": project_det(records, PostprocessConfig()),
        "canonical_trigger_timing": canonical_trigger_timing(records, canonical_threshold),
        "score_artifact": str(score_path),
        "score_artifact_sha256": sha256_file(score_path),
        "thresholds": {
            "canonical": canonical_threshold,
            "project": project_threshold,
        },
    }
    return metrics, slices


def train_one_run(
    *,
    arm: str,
    seed: int,
    dilations: tuple[int, int, int],
    train_cache: FeatureCache,
    dev_cache: FeatureCache,
    output: str | Path,
    protocol_path: str | Path,
    device: torch.device,
    resume: bool = True,
) -> dict[str, object]:
    if arm not in ALLOWED_ARMS or seed not in TRAINING_SEEDS:
        raise ValueError("run is outside the exactly registered 2x3 design")
    if train_cache.split != "train" or dev_cache.split != "dev":
        raise ValueError("trainer accepts TRAIN cache and DEV cache only")
    config = MobvoiTrainingConfig()
    output_path = Path(output)
    result_path = output_path / "metrics" / arm.lower() / f"seed_{seed}_result.json"
    if result_path.exists():
        raise RuntimeError("completed registered run already exists; reruns are forbidden")
    protocol = Path(protocol_path)
    protocol_sha = sha256_file(protocol)
    protocol_value = json.loads(protocol.read_text(encoding="utf-8"))
    if protocol_value.get("status") != "READY_FOR_EXACTLY_SIX_RUNS":
        raise RuntimeError("protocol is not compute-frozen and ready for gradients")
    expected = tuple(int(value) for value in protocol_value["arms"][arm]["dilations"])
    if dilations != expected:
        raise RuntimeError("requested dilations disagree with frozen protocol")

    configure_determinism(seed)
    model = RFControlledCausalKWS(MobvoiModelConfig(block_dilations=dilations)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    labels = [int(row["label"]) for row in train_cache.rows]
    sampler = FixedBalancedSampler(labels, seed, config)
    latest_path = output_path / "checkpoints" / arm.lower() / f"seed_{seed}_latest.pt"
    best_path = output_path / "checkpoints" / arm.lower() / f"seed_{seed}_best.pt"
    best_auc = -math.inf
    best_step = 0
    evaluation_history: list[dict[str, object]] = []
    window_losses: list[float] = []
    minimum_window_loss = math.inf
    started = time.monotonic()

    if latest_path.exists():
        if not resume:
            raise RuntimeError("partial run exists and resume was disabled")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        if checkpoint["protocol_sha256"] != protocol_sha:
            raise RuntimeError("partial run belongs to another protocol")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        sampler.load_state_dict(checkpoint["sampler_state_dict"])
        best_auc = float(checkpoint["best_auc"])
        best_step = int(checkpoint["best_step"])
        evaluation_history = list(checkpoint["evaluation_history"])
        minimum_window_loss = float(checkpoint["minimum_window_loss"])
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])

    pooling = pooling_config_by_key("topk_k3")
    while sampler.step < config.optimizer_steps:
        indices = sampler.next_batch()
        batch = collate_cache_batch(train_cache, indices.tolist())
        inputs = batch["inputs"].to(device)
        input_lengths = batch["input_lengths"].to(device)
        labels_tensor = batch["labels"].to(device)
        step = sampler.step
        learning_rate = config.learning_rate * min(1.0, step / config.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        optimizer.zero_grad(set_to_none=True)
        temporal = model(inputs)
        valid_lengths = model.output_lengths(input_lengths)
        pooled = pool_temporal_logits(temporal, valid_lengths, pooling)
        loss = F.binary_cross_entropy_with_logits(pooled, labels_tensor)
        if not torch.isfinite(loss):
            raise RuntimeError("training produced NaN/Inf loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        optimizer.step()
        window_losses.append(float(loss.item()))

        if step % config.dev_every_steps == 0:
            window_loss = float(np.mean(window_losses))
            minimum_window_loss = min(minimum_window_loss, window_loss)
            window_losses.clear()
            dev = evaluate_dev_checkpoint(model, dev_cache, device)
            dev_record = {
                "step": step,
                "train_window_loss": window_loss,
                "learning_rate": learning_rate,
                **dev,
            }
            evaluation_history.append(dev_record)
            if float(dev["max_frame_roc_auc"]) > best_auc:
                best_auc = float(dev["max_frame_roc_auc"])
                best_step = step
                _atomic_torch_save(
                    best_path,
                    {
                        "format": EXPERIMENT_ID,
                        "arm": arm,
                        "seed": seed,
                        "step": step,
                        "dilations": dilations,
                        "protocol_sha256": protocol_sha,
                        "dev": dev,
                        "model_state_dict": model.state_dict(),
                    },
                )
            _atomic_torch_save(
                latest_path,
                {
                    "format": EXPERIMENT_ID,
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "protocol_sha256": protocol_sha,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "sampler_state_dict": sampler.state_dict(),
                    "best_auc": best_auc,
                    "best_step": best_step,
                    "evaluation_history": evaluation_history,
                    "minimum_window_loss": minimum_window_loss,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state_all": torch.cuda.get_rng_state_all()
                    if device.type == "cuda"
                    else None,
                },
            )
            print(
                f"{arm} seed={seed} step={step}/{config.optimizer_steps} "
                f"train_window_loss={window_loss:.6f} dev_auc={best_auc:.6f}",
                flush=True,
            )

    if not best_path.is_file() or best_step <= 0:
        raise RuntimeError("fixed run completed without a selected DEV checkpoint")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    health = classify_run_health(minimum_window_loss)
    metrics, slices = evaluate_selected_checkpoint(
        model=model,
        dev_cache=dev_cache,
        device=device,
        arm=arm,
        seed=seed,
        output=output_path,
        health=health,
    )
    metrics_path = output_path / "metrics" / arm.lower() / f"seed_{seed}.json"
    slices_path = output_path / "slices" / arm.lower() / f"seed_{seed}.json"
    write_json(metrics_path, metrics)
    write_json(slices_path, slices)
    result = {
        "experiment_id": EXPERIMENT_ID,
        "arm": arm,
        "seed": seed,
        "optimizer_steps": sampler.step,
        "selected_step": best_step,
        "selected_dev_max_frame_roc_auc": best_auc,
        "run_health": health,
        "wall_time_seconds_this_invocation": time.monotonic() - started,
        "protocol_sha256": protocol_sha,
        "checkpoint_sha256": sha256_file(best_path),
        "metrics_sha256": sha256_file(metrics_path),
        "slices_sha256": sha256_file(slices_path),
        "runtime_device": str(device),
        "remaining_gpu_nondeterminism": (
            "deterministic algorithms requested; bitwise identity across CUDA driver/GPU/library versions is not guaranteed"
            if device.type == "cuda"
            else "none known for this CPU path"
        ),
    }
    write_json(result_path, result)
    return result
