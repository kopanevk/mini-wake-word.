"""Pooling-only training and inference helpers for the frozen Phase 1D ablation."""

from __future__ import annotations

import math
from pathlib import Path
import platform
from collections.abc import Callable, Iterable, Sequence
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .evaluation import (
    InferenceRecord,
    PostprocessConfig,
    binary_average_precision,
    binary_roc_auc,
    temporal_logits_to_smoothed_probabilities,
)
from .models.baseline import BaselineConfig, CausalKWSBaseline
from .pooling import PoolingConfig, pool_temporal_logits
from .training import (
    FeatureExample,
    TrainingConfig,
    make_train_loader,
    make_validation_loader,
    set_deterministic_runtime,
)


def clip_metrics_for_pooling(
    model: CausalKWSBaseline,
    loader: DataLoader,
    pooling_config: PoolingConfig,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate natural and class-balanced clip metrics without changing model state."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    losses: list[float] = []
    labels: list[int] = []
    pooled_logits: list[float] = []
    utterance_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            batch_labels = batch["labels"].to(device)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            batch_pooled_logits = pool_temporal_logits(
                temporal_logits,
                valid_lengths,
                pooling_config,
            )
            batch_losses = criterion(batch_pooled_logits, batch_labels)
            if not torch.isfinite(temporal_logits).all() or not torch.isfinite(batch_losses).all():
                raise RuntimeError("clip evaluation produced NaN/Inf")
            losses.extend(batch_losses.detach().cpu().tolist())
            labels.extend(batch_labels.detach().cpu().to(torch.int64).tolist())
            pooled_logits.extend(batch_pooled_logits.detach().cpu().tolist())
            utterance_ids.extend(str(value) for value in batch["utterance_ids"])
    loss_values = np.asarray(losses, dtype=np.float64)
    label_values = np.asarray(labels, dtype=np.int64)
    logit_values = np.asarray(pooled_logits, dtype=np.float64)
    probability_values = 1.0 / (1.0 + np.exp(-np.clip(logit_values, -700.0, 700.0)))
    positive_mask = label_values == 1
    negative_mask = ~positive_mask
    if not positive_mask.any() or not negative_mask.any():
        raise RuntimeError("clip metrics require both classes")
    positive_loss = float(loss_values[positive_mask].mean())
    negative_loss = float(loss_values[negative_mask].mean())
    return {
        "count": len(labels),
        "positive_count": int(positive_mask.sum()),
        "negative_count": int(negative_mask.sum()),
        "loss": float(loss_values.mean()),
        "positive_loss": positive_loss,
        "negative_loss": negative_loss,
        "balanced_loss": 0.5 * (positive_loss + negative_loss),
        "roc_auc": binary_roc_auc(labels, pooled_logits),
        "average_precision": binary_average_precision(labels, pooled_logits),
        "positive_pooled_logit_mean": float(logit_values[positive_mask].mean()),
        "positive_pooled_logit_median": float(np.median(logit_values[positive_mask])),
        "negative_pooled_logit_mean": float(logit_values[negative_mask].mean()),
        "negative_pooled_logit_median": float(np.median(logit_values[negative_mask])),
        "positive_pooled_probability_mean": float(probability_values[positive_mask].mean()),
        "negative_pooled_probability_mean": float(probability_values[negative_mask].mean()),
        "utterance_ids": utterance_ids,
        "labels": labels,
        "pooled_logits": pooled_logits,
    }


def stored_clip_metrics(metrics: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"utterance_ids", "labels", "pooled_logits"}
    }


def _atomic_torch_save(payload: object, destination: Path) -> None:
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


def build_phase1d_checkpoint_payload(
    *,
    model: CausalKWSBaseline,
    optimizer: torch.optim.Optimizer,
    model_config: BaselineConfig,
    training_config: TrainingConfig,
    pooling_config: PoolingConfig,
    seed: int,
    epoch: int,
    train_metrics: dict[str, object],
    validation_metrics: dict[str, object],
    frozen_hashes: dict[str, str],
) -> dict[str, object]:
    return {
        "format_version": "phase1d-pooling-only-v1",
        "seed": seed,
        "best_epoch": epoch,
        "model_config": model_config.as_dict(),
        "training_config": training_config.as_dict(),
        "pooling_config": pooling_config.as_dict(),
        "train_metrics": stored_clip_metrics(train_metrics),
        "validation_metrics": stored_clip_metrics(validation_metrics),
        "frozen_input_sha256": frozen_hashes,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_threads": torch.get_num_threads(),
        },
    }


def train_pooling_one_seed(
    *,
    train_examples: Sequence[FeatureExample],
    validation_examples: Sequence[FeatureExample],
    pooling_config: PoolingConfig,
    seed: int,
    checkpoint_path: str | Path,
    frozen_hashes: dict[str, str],
    model_config: BaselineConfig | None = None,
    training_config: TrainingConfig | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    selected_model_config = model_config or BaselineConfig()
    selected_training_config = training_config or TrainingConfig()
    set_deterministic_runtime(seed, selected_training_config.torch_threads)
    device = torch.device("cpu")
    model = CausalKWSBaseline(selected_model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=selected_training_config.learning_rate,
        weight_decay=selected_training_config.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    train_loader, train_sampler = make_train_loader(train_examples, selected_training_config, seed)
    train_evaluation_loader = make_validation_loader(train_examples, selected_training_config)
    validation_loader = make_validation_loader(validation_examples, selected_training_config)
    best_balanced_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    destination = Path(checkpoint_path)

    for epoch in range(1, selected_training_config.max_epochs + 1):
        epoch_started = time.perf_counter()
        train_sampler.set_epoch(epoch - 1)
        model.train()
        sampled_loss_total = 0.0
        sampled_count = 0
        for batch in train_loader:
            inputs = batch["inputs"].to(device)
            labels = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            pooled_logits = pool_temporal_logits(temporal_logits, valid_lengths, pooling_config)
            loss = criterion(pooled_logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"{pooling_config.key} seed {seed} epoch {epoch}: training loss is NaN/Inf"
                )
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                selected_training_config.gradient_clip_norm,
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(
                    f"{pooling_config.key} seed {seed} epoch {epoch}: gradient is NaN/Inf"
                )
            optimizer.step()
            sampled_loss_total += float(loss.item()) * labels.numel()
            sampled_count += labels.numel()

        train_metrics = clip_metrics_for_pooling(
            model,
            train_evaluation_loader,
            pooling_config,
            device,
        )
        validation_metrics = clip_metrics_for_pooling(
            model,
            validation_loader,
            pooling_config,
            device,
        )
        epoch_metrics: dict[str, object] = {
            "epoch": epoch,
            "optimization_balanced_sampler_loss": sampled_loss_total / sampled_count,
            "train_loss": train_metrics["loss"],
            "train_positive_loss": train_metrics["positive_loss"],
            "train_negative_loss": train_metrics["negative_loss"],
            "train_balanced_loss": train_metrics["balanced_loss"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_positive_pooled_logit_mean": train_metrics["positive_pooled_logit_mean"],
            "train_negative_pooled_logit_mean": train_metrics["negative_pooled_logit_mean"],
            "validation_loss": validation_metrics["loss"],
            "validation_positive_loss": validation_metrics["positive_loss"],
            "validation_negative_loss": validation_metrics["negative_loss"],
            "validation_balanced_loss": validation_metrics["balanced_loss"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_positive_pooled_logit_mean": validation_metrics[
                "positive_pooled_logit_mean"
            ],
            "validation_negative_pooled_logit_mean": validation_metrics[
                "negative_pooled_logit_mean"
            ],
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        balanced_loss = float(validation_metrics["balanced_loss"])
        improved = balanced_loss < best_balanced_loss - selected_training_config.early_stopping_min_delta
        if improved:
            best_balanced_loss = balanced_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            _atomic_torch_save(
                build_phase1d_checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    model_config=selected_model_config,
                    training_config=selected_training_config,
                    pooling_config=pooling_config,
                    seed=seed,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    validation_metrics=validation_metrics,
                    frozen_hashes=frozen_hashes,
                ),
                destination,
            )
        else:
            epochs_without_improvement += 1
        epoch_metrics["best"] = improved
        history.append(epoch_metrics)
        if progress:
            progress(epoch_metrics)
        if epochs_without_improvement >= selected_training_config.early_stopping_patience:
            break

    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, {
        "seed": seed,
        "pooling_config": pooling_config.as_dict(),
        "checkpoint": str(destination),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_balanced_loss": best_balanced_loss,
        "history": history,
        "checkpoint_train_metrics": checkpoint["train_metrics"],
        "checkpoint_validation_metrics": checkpoint["validation_metrics"],
    }


def infer_pooling_records(
    model: CausalKWSBaseline,
    data_loader: Iterable[dict[str, object]],
    pooling_config: PoolingConfig,
    postprocess: PostprocessConfig,
    device: torch.device,
) -> list[InferenceRecord]:
    model.eval()
    records: list[InferenceRecord] = []
    with torch.no_grad():
        for batch in data_loader:
            inputs = batch["inputs"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            pooled_logits = pool_temporal_logits(temporal_logits, valid_lengths, pooling_config)
            if not torch.isfinite(temporal_logits).all() or not torch.isfinite(pooled_logits).all():
                raise RuntimeError("pooling inference produced NaN/Inf")
            for index, utterance_id in enumerate(batch["utterance_ids"]):
                valid = int(valid_lengths[index].item())
                logits = temporal_logits[index, 0, :valid].detach().cpu().numpy().astype(np.float32)
                records.append(
                    InferenceRecord(
                        utterance_id=str(utterance_id),
                        label=int(batch["labels"][index].item()),
                        duration_seconds=float(batch["durations_seconds"][index].item()),
                        pooled_logit=float(pooled_logits[index].item()),
                        temporal_logits=logits,
                        smoothed_probabilities=temporal_logits_to_smoothed_probabilities(
                            logits,
                            postprocess,
                        ),
                    )
                )
    return records
