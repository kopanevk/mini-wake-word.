"""Post-hoc checkpoint-selection diagnostic for the frozen Phase 1D/1E branches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import platform
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .evaluation import (
    InferenceRecord,
    PostprocessConfig,
    binary_roc_auc,
    det_curve,
    select_zero_validation_fa_threshold,
)
from .frame_supervised import (
    FrameSupervisedExample,
    balanced_frame_bce,
    evaluate_frame_model,
    make_frame_evaluation_loader,
    make_frame_train_loader,
)
from .models.baseline import BaselineConfig, CausalKWSBaseline
from .pooling import PoolingConfig, pool_temporal_logits
from .pooling_training import clip_metrics_for_pooling
from .training import (
    FeatureExample,
    TrainingConfig,
    make_train_loader,
    make_validation_loader,
    set_deterministic_runtime,
)


@dataclass(frozen=True)
class CheckpointSelectionConfig:
    metric: str = "validation clip max-valid-temporal-logit ROC AUC"
    direction: str = "maximize"
    patience: int = 6
    min_delta: float = 1e-4

    def __post_init__(self) -> None:
        expected = {
            "metric": "validation clip max-valid-temporal-logit ROC AUC",
            "direction": "maximize",
            "patience": 6,
            "min_delta": 1e-4,
        }
        if asdict(self) != expected:
            raise ValueError("the post-hoc checkpoint-selection protocol is frozen")

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def clip_max_frame_metrics(
    model: CausalKWSBaseline,
    loader: Iterable[dict[str, object]],
    device: torch.device,
) -> dict[str, object]:
    """The identical checkpoint metric used by both diagnostic branches."""
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    utterance_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            if not torch.isfinite(temporal_logits).all():
                raise RuntimeError("checkpoint metric produced NaN/Inf temporal logits")
            for index, valid_length in enumerate(valid_lengths.tolist()):
                valid_logits = temporal_logits[index, 0, :valid_length]
                labels.append(int(batch["labels"][index].item()))
                scores.append(float(valid_logits.max().item()))
                utterance_ids.append(str(batch["utterance_ids"][index]))
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    return {
        "count": len(labels),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "roc_auc": binary_roc_auc(labels, scores),
        "labels": labels,
        "max_valid_temporal_logits": scores,
        "utterance_ids": utterance_ids,
    }


def metric_improved(current: float, best: float, min_delta: float = 1e-4) -> bool:
    if not math.isfinite(current) or min_delta < 0:
        raise ValueError("selection metric/min_delta must be finite and valid")
    return current > best + min_delta


def should_stop(epochs_without_improvement: int, patience: int = 6) -> bool:
    if epochs_without_improvement < 0 or patience <= 0:
        raise ValueError("invalid early-stopping state")
    return epochs_without_improvement >= patience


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


def _runtime_payload() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_threads": torch.get_num_threads(),
    }


def train_topk_auc_selected_seed(
    *,
    train_examples: Sequence[FeatureExample],
    validation_examples: Sequence[FeatureExample],
    pooling_config: PoolingConfig,
    seed: int,
    checkpoint_path: str | Path,
    frozen_hashes: dict[str, str],
    model_config: BaselineConfig | None = None,
    training_config: TrainingConfig | None = None,
    selection_config: CheckpointSelectionConfig | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    """Reproduce Phase 1D TOP-K training, changing only checkpoint selection."""
    if pooling_config.kind != "topk" or pooling_config.top_k != 3:
        raise ValueError("this diagnostic permits only the frozen TOP-K(k=3) branch")
    selected_model = model_config or BaselineConfig()
    selected_training = training_config or TrainingConfig()
    selected_selection = selection_config or CheckpointSelectionConfig()
    if (
        selected_selection.patience != selected_training.early_stopping_patience
        or selected_selection.min_delta != selected_training.early_stopping_min_delta
    ):
        raise RuntimeError("selection patience/min_delta diverge from the frozen values")
    set_deterministic_runtime(seed, selected_training.torch_threads)
    device = torch.device("cpu")
    model = CausalKWSBaseline(selected_model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=selected_training.learning_rate,
        weight_decay=selected_training.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    train_loader, train_sampler = make_train_loader(train_examples, selected_training, seed)
    train_evaluation_loader = make_validation_loader(train_examples, selected_training)
    validation_loader = make_validation_loader(validation_examples, selected_training)
    destination = Path(checkpoint_path)
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, selected_training.max_epochs + 1):
        started = time.perf_counter()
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
                raise RuntimeError(f"TOP-K seed {seed} epoch {epoch}: loss is NaN/Inf")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), selected_training.gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"TOP-K seed {seed} epoch {epoch}: gradient is NaN/Inf")
            optimizer.step()
            sampled_loss_total += float(loss.item()) * labels.numel()
            sampled_count += labels.numel()

        train_metrics = clip_metrics_for_pooling(
            model, train_evaluation_loader, pooling_config, device
        )
        validation_metrics = clip_metrics_for_pooling(
            model, validation_loader, pooling_config, device
        )
        common_metrics = clip_max_frame_metrics(model, validation_loader, device)
        current_auc = float(common_metrics["roc_auc"])
        improved = metric_improved(current_auc, best_auc, selected_selection.min_delta)
        epoch_metrics: dict[str, object] = {
            "epoch": epoch,
            "optimization_balanced_sampler_loss": sampled_loss_total / sampled_count,
            "train_loss": train_metrics["loss"],
            "train_positive_loss": train_metrics["positive_loss"],
            "train_negative_loss": train_metrics["negative_loss"],
            "train_balanced_loss": train_metrics["balanced_loss"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_positive_pooled_logit_mean": train_metrics[
                "positive_pooled_logit_mean"
            ],
            "train_negative_pooled_logit_mean": train_metrics[
                "negative_pooled_logit_mean"
            ],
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
            "validation_clip_max_frame_roc_auc": current_auc,
            "epoch_seconds": time.perf_counter() - started,
            "best": improved,
        }
        if improved:
            best_auc = current_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            _atomic_torch_save(
                {
                    "format_version": "posthoc-checkpoint-selection-diagnostic-v1",
                    "branch": "topk_k3",
                    "seed": seed,
                    "best_epoch": epoch,
                    "model_config": selected_model.as_dict(),
                    "training_config": selected_training.as_dict(),
                    "pooling_config": pooling_config.as_dict(),
                    "checkpoint_selection": selected_selection.as_dict(),
                    "validation_clip_metrics": {
                        key: value
                        for key, value in validation_metrics.items()
                        if key not in {"utterance_ids", "labels", "pooled_logits"}
                    },
                    "validation_clip_max_frame_roc_auc": current_auc,
                    "frozen_input_sha256": frozen_hashes,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "runtime": _runtime_payload(),
                },
                destination,
            )
        else:
            epochs_without_improvement += 1
        history.append(epoch_metrics)
        if progress:
            progress(epoch_metrics)
        if should_stop(epochs_without_improvement, selected_selection.patience):
            break

    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_clip_max_frame_roc_auc": best_auc,
        "history": history,
    }


def train_frame_auc_selected_seed(
    *,
    train_examples: Sequence[FrameSupervisedExample],
    validation_examples: Sequence[FrameSupervisedExample],
    seed: int,
    checkpoint_path: str | Path,
    frozen_hashes: dict[str, str],
    model_config: BaselineConfig | None = None,
    training_config: TrainingConfig | None = None,
    selection_config: CheckpointSelectionConfig | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    """Reproduce Phase 1E frame training, changing only checkpoint selection."""
    selected_model = model_config or BaselineConfig()
    selected_training = training_config or TrainingConfig()
    selected_selection = selection_config or CheckpointSelectionConfig()
    if (
        selected_selection.patience != selected_training.early_stopping_patience
        or selected_selection.min_delta != selected_training.early_stopping_min_delta
    ):
        raise RuntimeError("selection patience/min_delta diverge from the frozen values")
    set_deterministic_runtime(seed, selected_training.torch_threads)
    device = torch.device("cpu")
    model = CausalKWSBaseline(selected_model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=selected_training.learning_rate,
        weight_decay=selected_training.weight_decay,
    )
    train_loader, train_sampler = make_frame_train_loader(
        train_examples, selected_training, seed
    )
    validation_loader = make_frame_evaluation_loader(validation_examples, selected_training)
    destination = Path(checkpoint_path)
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, selected_training.max_epochs + 1):
        started = time.perf_counter()
        train_sampler.set_epoch(epoch - 1)
        model.train()
        batch_losses: list[float] = []
        batch_unweighted_losses: list[float] = []
        for batch in train_loader:
            inputs = batch["inputs"].to(device)
            targets = batch["frame_targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            temporal_logits = model(inputs)
            output_lengths = model.output_lengths(input_lengths)
            loss, details = balanced_frame_bce(temporal_logits, targets, output_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(f"frame seed {seed} epoch {epoch}: loss is NaN/Inf")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), selected_training.gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"frame seed {seed} epoch {epoch}: gradient is NaN/Inf")
            optimizer.step()
            batch_losses.append(float(loss.item()))
            batch_unweighted_losses.append(float(details["unweighted_valid_frame_loss"]))

        validation_metrics = evaluate_frame_model(model, validation_loader, device)
        common_metrics = clip_max_frame_metrics(model, validation_loader, device)
        current_auc = float(common_metrics["roc_auc"])
        if not math.isclose(
            current_auc,
            float(validation_metrics["clip_max_frame_roc_auc"]),
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise RuntimeError("common/frame validation max-frame AUC implementations disagree")
        improved = metric_improved(current_auc, best_auc, selected_selection.min_delta)
        epoch_metrics: dict[str, object] = {
            "epoch": epoch,
            "train_batch_balanced_frame_loss": float(np.mean(batch_losses)),
            "train_batch_unweighted_frame_loss": float(np.mean(batch_unweighted_losses)),
            "validation_balanced_frame_loss": validation_metrics["balanced_frame_loss"],
            "validation_positive_frame_loss": validation_metrics["positive_frame_loss"],
            "validation_negative_frame_loss": validation_metrics["negative_frame_loss"],
            "validation_unweighted_frame_loss": validation_metrics[
                "unweighted_valid_frame_loss"
            ],
            "validation_frame_roc_auc": validation_metrics["frame_roc_auc"],
            "validation_clip_max_frame_roc_auc": current_auc,
            "epoch_seconds": time.perf_counter() - started,
            "best": improved,
        }
        if improved:
            best_auc = current_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            _atomic_torch_save(
                {
                    "format_version": "posthoc-checkpoint-selection-diagnostic-v1",
                    "branch": "frame_supervised",
                    "seed": seed,
                    "best_epoch": epoch,
                    "model_config": selected_model.as_dict(),
                    "training_config": selected_training.as_dict(),
                    "checkpoint_selection": selected_selection.as_dict(),
                    "loss": {
                        "criterion": "BCEWithLogitsLoss(reduction=none)",
                        "reduction": "0.5*mean(target frames) + 0.5*mean(valid background frames)",
                        "pos_weight": None,
                        "window_sampling": None,
                    },
                    "validation_frame_metrics": validation_metrics,
                    "validation_clip_max_frame_roc_auc": current_auc,
                    "frozen_input_sha256": frozen_hashes,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "runtime": _runtime_payload(),
                },
                destination,
            )
        else:
            epochs_without_improvement += 1
        history.append(epoch_metrics)
        if progress:
            progress(epoch_metrics)
        if should_stop(epochs_without_improvement, selected_selection.patience):
            break

    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_clip_max_frame_roc_auc": best_auc,
        "history": history,
    }


def validation_operating_points(
    records: Iterable[InferenceRecord],
    postprocess: PostprocessConfig,
    fa_budgets_per_hour: Sequence[float],
) -> tuple[dict[str, dict[str, float | int]], list[dict[str, float | int]]]:
    """Read fixed-budget operating points from the frozen validation DET construction."""
    records_list = list(records)
    zero_threshold = select_zero_validation_fa_threshold(records_list)
    curve = det_curve(records_list, postprocess, zero_threshold)
    points: dict[str, dict[str, float | int]] = {}
    for budget in fa_budgets_per_hour:
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("FA/hour budgets must be finite and non-negative")
        feasible = [point for point in curve if float(point["fa_per_hour"]) <= budget + 1e-12]
        if not feasible:
            raise RuntimeError(f"no validation DET point satisfies FA/hour budget {budget}")
        selected = min(
            feasible,
            key=lambda point: (
                float(point["frr"]),
                int(point["false_activations"]),
                -float(point["threshold"]),
            ),
        )
        points[format(budget, "g")] = dict(selected)
    return points, curve


def diagnostic_verdict(
    topk_mean_frr: float,
    frame_mean_frr: float,
    required_improvement_percentage_points: float = 10.0,
) -> tuple[str, float]:
    if not (0.0 <= topk_mean_frr <= 1.0 and 0.0 <= frame_mean_frr <= 1.0):
        raise ValueError("FRR values must be proportions")
    improvement_pp = 100.0 * (topk_mean_frr - frame_mean_frr)
    verdict = (
        "CHECKPOINT_SELECTION_ARTIFACT"
        if improvement_pp + 1e-12 >= required_improvement_percentage_points
        else "STOP_NEGATIVE_RESULT"
    )
    return verdict, improvement_pp
