"""Phase 1E endpoint-aligned frame supervision for the frozen causal baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import csv
import json
import math
from pathlib import Path
import platform
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .evaluation import binary_roc_auc
from .models.baseline import BaselineConfig, CausalKWSBaseline, compute_receptive_field
from .training import (
    ControlledClassBatchSampler,
    FeatureExample,
    TrainingConfig,
    set_deterministic_runtime,
)


ANNOTATION_COLUMNS = (
    "utterance_id",
    "split",
    "transcription",
    "audio_filename",
    "audio_duration_sec",
    "keyword_start_sec",
    "keyword_end_sec",
    "keyword_duration_sec",
    "status",
    "comment",
)


@dataclass(frozen=True)
class TemporalAlignmentConfig:
    sample_rate: int = 16_000
    frontend_win_samples: int = 400
    frontend_hop_samples: int = 160
    frontend_center: bool = False
    model_stem_stride: int = 2
    model_receptive_field_frontend_frames: int = 59
    endpoint_window_ms_each_side: int = 100

    def __post_init__(self) -> None:
        expected = {
            "sample_rate": 16_000,
            "frontend_win_samples": 400,
            "frontend_hop_samples": 160,
            "frontend_center": False,
            "model_stem_stride": 2,
            "model_receptive_field_frontend_frames": 59,
            "endpoint_window_ms_each_side": 100,
        }
        if asdict(self) != expected:
            raise ValueError("Phase 1E temporal alignment is frozen; create a new experiment to change it")
        receptive = compute_receptive_field(BaselineConfig())
        if receptive != {"input_frames": 59, "output_stride_frames": 2}:
            raise RuntimeError(f"frozen model receptive field changed: {receptive}")

    @property
    def endpoint_window_samples(self) -> int:
        return self.sample_rate * self.endpoint_window_ms_each_side // 1_000

    @property
    def output_hop_samples(self) -> int:
        return self.frontend_hop_samples * self.model_stem_stride

    @property
    def output_rate_hz(self) -> float:
        return self.sample_rate / self.output_hop_samples

    @property
    def waveform_receptive_field_samples(self) -> int:
        return self.frontend_win_samples + (
            self.model_receptive_field_frontend_frames - 1
        ) * self.frontend_hop_samples

    def as_dict(self) -> dict[str, int | bool | float]:
        return {
            **asdict(self),
            "endpoint_window_samples_each_side": self.endpoint_window_samples,
            "output_hop_samples": self.output_hop_samples,
            "output_rate_hz": self.output_rate_hz,
            "waveform_receptive_field_samples": self.waveform_receptive_field_samples,
            "waveform_receptive_field_ms": 1_000
            * self.waveform_receptive_field_samples
            / self.sample_rate,
        }


@dataclass(frozen=True)
class HumanTemporalAnnotation:
    utterance_id: str
    split: str
    transcription: str
    audio_duration_sec: float
    keyword_start_sec: float
    keyword_end_sec: float
    keyword_duration_sec: float
    status: str
    comment: str


@dataclass(frozen=True)
class FrameSupervisedExample:
    utterance_id: str
    features: np.ndarray
    label: int
    duration_seconds: float
    frame_targets: np.ndarray
    split: str
    keyword_start_sec: float | None = None
    keyword_end_sec: float | None = None

    def __post_init__(self) -> None:
        features = np.asarray(self.features, dtype=np.float32)
        targets = np.asarray(self.frame_targets, dtype=np.float32)
        expected_outputs = model_output_length(features.shape[0])
        if features.ndim != 2 or features.shape[1] != 40:
            raise ValueError("features must have shape [T, 40]")
        if targets.shape != (expected_outputs,) or not np.all(np.isin(targets, [0.0, 1.0])):
            raise ValueError("frame targets must be binary and match the valid model output length")
        if self.label not in (0, 1) or self.duration_seconds <= 0:
            raise ValueError("invalid clip label or duration")
        if self.label == 1:
            if self.keyword_start_sec is None or self.keyword_end_sec is None or not np.any(targets == 1):
                raise ValueError("positive example requires timestamps and positive endpoint frames")
        elif self.keyword_start_sec is not None or self.keyword_end_sec is not None or np.any(targets != 0):
            raise ValueError("negative example must have no timestamps and all-zero frame targets")
        object.__setattr__(self, "features", np.ascontiguousarray(features))
        object.__setattr__(self, "frame_targets", np.ascontiguousarray(targets))


def _ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return -(-numerator // denominator)


def timestamp_to_sample_ceiling(timestamp_sec: float, sample_rate: int = 16_000) -> int:
    if not math.isfinite(timestamp_sec) or timestamp_sec < 0 or sample_rate <= 0:
        raise ValueError("timestamp/sample rate is invalid")
    samples = Decimal(str(timestamp_sec)) * Decimal(sample_rate)
    return int(samples.to_integral_value(rounding=ROUND_CEILING))


def model_output_length(frontend_frame_count: int, stem_stride: int = 2) -> int:
    if frontend_frame_count <= 0 or stem_stride != 2:
        raise ValueError("expected a positive frontend length and frozen stem stride 2")
    return (frontend_frame_count + 1) // 2


def frontend_frame_end_sample(
    frontend_frame_index: int,
    config: TemporalAlignmentConfig | None = None,
) -> int:
    selected = config or TemporalAlignmentConfig()
    if frontend_frame_index < 0:
        raise ValueError("frontend frame index must be non-negative")
    return (
        frontend_frame_index * selected.frontend_hop_samples
        + selected.frontend_win_samples
    )


def timestamp_to_frontend_frame_index(
    timestamp_sec: float,
    frontend_frame_count: int,
    config: TemporalAlignmentConfig | None = None,
) -> int:
    """First center=False frontend frame whose right edge has observed the timestamp."""
    selected = config or TemporalAlignmentConfig()
    if frontend_frame_count <= 0:
        raise ValueError("frontend_frame_count must be positive")
    sample = timestamp_to_sample_ceiling(timestamp_sec, selected.sample_rate)
    index = max(
        0,
        _ceil_div(sample - selected.frontend_win_samples, selected.frontend_hop_samples),
    )
    if index >= frontend_frame_count:
        raise ValueError("timestamp occurs after the last available frontend frame")
    return index


def frontend_frame_to_model_output_index(
    frontend_frame_index: int,
    output_frame_count: int,
    config: TemporalAlignmentConfig | None = None,
) -> int:
    """First causal output whose current frontend index is at/after the given frame."""
    selected = config or TemporalAlignmentConfig()
    if frontend_frame_index < 0 or output_frame_count <= 0:
        raise ValueError("frame indices/counts are invalid")
    output_index = _ceil_div(frontend_frame_index, selected.model_stem_stride)
    if output_index >= output_frame_count:
        raise ValueError("frontend frame has no causal model output in this utterance")
    return output_index


def timestamp_to_model_output_index(
    timestamp_sec: float,
    frontend_frame_count: int,
    config: TemporalAlignmentConfig | None = None,
) -> int:
    selected = config or TemporalAlignmentConfig()
    frontend_index = timestamp_to_frontend_frame_index(
        timestamp_sec, frontend_frame_count, selected
    )
    return frontend_frame_to_model_output_index(
        frontend_index, model_output_length(frontend_frame_count), selected
    )


def model_output_score_sample(
    output_frame_index: int,
    config: TemporalAlignmentConfig | None = None,
) -> int:
    """Right-edge/availability sample of a causal output score."""
    selected = config or TemporalAlignmentConfig()
    if output_frame_index < 0:
        raise ValueError("output frame index must be non-negative")
    current_frontend_index = output_frame_index * selected.model_stem_stride
    return frontend_frame_end_sample(current_frontend_index, selected)


def model_output_score_time(
    output_frame_index: int,
    config: TemporalAlignmentConfig | None = None,
) -> float:
    selected = config or TemporalAlignmentConfig()
    return model_output_score_sample(output_frame_index, selected) / selected.sample_rate


def model_output_receptive_field_sample_bounds(
    output_frame_index: int,
    config: TemporalAlignmentConfig | None = None,
) -> tuple[int, int]:
    """Theoretical [start, end) waveform support; negative start denotes causal zero padding."""
    selected = config or TemporalAlignmentConfig()
    end = model_output_score_sample(output_frame_index, selected)
    start = end - selected.waveform_receptive_field_samples
    return start, end


def endpoint_target(
    keyword_end_sec: float,
    output_frame_count: int,
    config: TemporalAlignmentConfig | None = None,
) -> np.ndarray:
    selected = config or TemporalAlignmentConfig()
    if output_frame_count <= 0:
        raise ValueError("output_frame_count must be positive")
    endpoint_sample = timestamp_to_sample_ceiling(keyword_end_sec, selected.sample_rate)
    score_samples = (
        np.arange(output_frame_count, dtype=np.int64) * selected.output_hop_samples
        + selected.frontend_win_samples
    )
    targets = np.asarray(
        np.abs(score_samples - endpoint_sample) <= selected.endpoint_window_samples,
        dtype=np.float32,
    )
    if not np.any(targets):
        raise ValueError("endpoint window has no valid model output frames")
    return targets


def load_human_annotations(path: str | Path) -> dict[str, HumanTemporalAnnotation]:
    annotations: dict[str, HumanTemporalAnnotation] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != ANNOTATION_COLUMNS:
            raise ValueError(f"unexpected annotation columns: {reader.fieldnames}")
        for line_number, row in enumerate(reader, 2):
            utterance_id = row["utterance_id"]
            if utterance_id in annotations:
                raise ValueError(f"duplicate annotation ID at line {line_number}: {utterance_id}")
            numeric = {}
            for field in (
                "audio_duration_sec",
                "keyword_start_sec",
                "keyword_end_sec",
                "keyword_duration_sec",
            ):
                try:
                    numeric[field] = float(row[field])
                except ValueError as error:
                    raise ValueError(f"{utterance_id}: non-numeric {field}") from error
                if not math.isfinite(numeric[field]):
                    raise ValueError(f"{utterance_id}: non-finite {field}")
            if row["status"] != "LABELED":
                raise ValueError(f"{utterance_id}: Phase 1E training requires LABELED status")
            if not (
                0
                <= numeric["keyword_start_sec"]
                < numeric["keyword_end_sec"]
                <= numeric["audio_duration_sec"]
            ):
                raise ValueError(f"{utterance_id}: invalid timestamp bounds")
            calculated = numeric["keyword_end_sec"] - numeric["keyword_start_sec"]
            if abs(calculated - numeric["keyword_duration_sec"]) > 1e-5:
                raise ValueError(f"{utterance_id}: keyword duration does not equal END - START")
            annotations[utterance_id] = HumanTemporalAnnotation(
                utterance_id=utterance_id,
                split=row["split"],
                transcription=row["transcription"],
                audio_duration_sec=numeric["audio_duration_sec"],
                keyword_start_sec=numeric["keyword_start_sec"],
                keyword_end_sec=numeric["keyword_end_sec"],
                keyword_duration_sec=numeric["keyword_duration_sec"],
                status=row["status"],
                comment=row["comment"],
            )
    if len(annotations) != 84:
        raise ValueError(f"expected exactly 84 human annotations, got {len(annotations)}")
    split_counts = {
        split: sum(annotation.split == split for annotation in annotations.values())
        for split in ("TRAIN", "VALIDATION")
    }
    if split_counts != {"TRAIN": 65, "VALIDATION": 19}:
        raise ValueError(f"unexpected annotation split counts: {split_counts}")
    return annotations


def load_train_validation_metadata(root: str | Path, required_ids: Iterable[str]) -> dict[str, dict]:
    """Load only upstream train/validation metadata; final-test metadata is never opened."""
    root_path = Path(root)
    required = set(required_ids)
    rows: dict[str, dict] = {}
    for filename in ("farfield_train.jsonl", "farfield_validation.jsonl"):
        path = root_path / "cache" / "golos" / filename
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            utterance_id = str(row["utterance_id"])
            if utterance_id in required:
                if utterance_id in rows:
                    raise RuntimeError(f"duplicate selected metadata ID: {utterance_id}")
                rows[utterance_id] = row
    missing = sorted(required - set(rows))
    if missing:
        raise RuntimeError(f"TRAIN/VALIDATION IDs missing from allowed metadata: {missing[:3]}")
    return rows


def build_frame_supervised_examples(
    feature_examples: Sequence[FeatureExample],
    annotations: dict[str, HumanTemporalAnnotation],
    split: str,
    config: TemporalAlignmentConfig | None = None,
) -> list[FrameSupervisedExample]:
    selected = config or TemporalAlignmentConfig()
    examples: list[FrameSupervisedExample] = []
    consumed_annotations: set[str] = set()
    for feature_example in feature_examples:
        output_count = model_output_length(feature_example.features.shape[0])
        annotation = annotations.get(feature_example.utterance_id)
        if feature_example.label == 1:
            if annotation is None or annotation.split != split:
                raise RuntimeError(
                    f"missing/wrong-split human annotation: {feature_example.utterance_id}"
                )
            if abs(annotation.audio_duration_sec - feature_example.duration_seconds) > 1e-6:
                raise RuntimeError(f"annotation/audio duration mismatch: {feature_example.utterance_id}")
            timestamp_to_model_output_index(
                annotation.keyword_end_sec, feature_example.features.shape[0], selected
            )
            targets = endpoint_target(annotation.keyword_end_sec, output_count, selected)
            consumed_annotations.add(feature_example.utterance_id)
            keyword_start = annotation.keyword_start_sec
            keyword_end = annotation.keyword_end_sec
        else:
            if annotation is not None:
                raise RuntimeError(f"negative utterance unexpectedly has annotation: {feature_example.utterance_id}")
            targets = np.zeros(output_count, dtype=np.float32)
            keyword_start = None
            keyword_end = None
        examples.append(
            FrameSupervisedExample(
                utterance_id=feature_example.utterance_id,
                features=feature_example.features,
                label=feature_example.label,
                duration_seconds=feature_example.duration_seconds,
                frame_targets=targets,
                split=split,
                keyword_start_sec=keyword_start,
                keyword_end_sec=keyword_end,
            )
        )
    expected = {
        utterance_id for utterance_id, annotation in annotations.items() if annotation.split == split
    }
    if consumed_annotations != expected:
        missing = sorted(expected - consumed_annotations)
        extra = sorted(consumed_annotations - expected)
        raise RuntimeError(f"annotation/features mismatch for {split}: missing={missing[:3]} extra={extra[:3]}")
    return examples


class FrameSupervisedDataset(Dataset[FrameSupervisedExample]):
    def __init__(self, examples: Sequence[FrameSupervisedExample]) -> None:
        if not examples:
            raise ValueError("dataset must not be empty")
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> FrameSupervisedExample:
        return self.examples[index]


def collate_frame_supervised(examples: Sequence[FrameSupervisedExample]) -> dict[str, object]:
    if not examples:
        raise ValueError("cannot collate an empty frame-supervised batch")
    input_lengths = torch.tensor([example.features.shape[0] for example in examples], dtype=torch.long)
    output_lengths = torch.tensor([example.frame_targets.size for example in examples], dtype=torch.long)
    maximum_input = int(input_lengths.max().item())
    maximum_output = int(output_lengths.max().item())
    inputs = torch.zeros((len(examples), 40, maximum_input), dtype=torch.float32)
    targets = torch.zeros((len(examples), maximum_output), dtype=torch.float32)
    for index, example in enumerate(examples):
        feature_tensor = torch.from_numpy(example.features.T)
        inputs[index, :, : feature_tensor.shape[1]] = feature_tensor
        targets[index, : example.frame_targets.size] = torch.from_numpy(example.frame_targets)
    return {
        "inputs": inputs,
        "input_lengths": input_lengths,
        "output_lengths": output_lengths,
        "frame_targets": targets,
        "labels": torch.tensor([example.label for example in examples], dtype=torch.float32),
        "durations_seconds": torch.tensor(
            [example.duration_seconds for example in examples], dtype=torch.float64
        ),
        "utterance_ids": [example.utterance_id for example in examples],
    }


def make_frame_train_loader(
    examples: Sequence[FrameSupervisedExample],
    config: TrainingConfig,
    seed: int,
) -> tuple[DataLoader, ControlledClassBatchSampler]:
    sampler = ControlledClassBatchSampler([example.label for example in examples], config, seed)
    return (
        DataLoader(
            FrameSupervisedDataset(examples),
            batch_sampler=sampler,
            num_workers=config.num_workers,
            collate_fn=collate_frame_supervised,
        ),
        sampler,
    )


def make_frame_evaluation_loader(
    examples: Sequence[FrameSupervisedExample], config: TrainingConfig
) -> DataLoader:
    return DataLoader(
        FrameSupervisedDataset(examples),
        batch_size=config.validation_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_frame_supervised,
    )


def valid_output_mask(valid_lengths: torch.Tensor, maximum_length: int) -> torch.Tensor:
    if valid_lengths.ndim != 1 or maximum_length <= 0:
        raise ValueError("valid lengths/masked width are invalid")
    if torch.any(valid_lengths <= 0) or torch.any(valid_lengths > maximum_length):
        raise ValueError("valid output lengths are outside tensor width")
    return torch.arange(maximum_length, device=valid_lengths.device)[None, :] < valid_lengths[:, None]


def balanced_frame_bce(
    temporal_logits: torch.Tensor,
    frame_targets: torch.Tensor,
    valid_lengths: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Equal average of positive-target and valid background-frame BCE; padding is excluded."""
    if temporal_logits.ndim != 3 or temporal_logits.shape[1] != 1:
        raise ValueError("temporal_logits must have shape [B, 1, T]")
    logits = temporal_logits[:, 0, :]
    if frame_targets.shape != logits.shape:
        raise ValueError("frame targets/logits must have matching [B, T] shapes")
    mask = valid_output_mask(valid_lengths, logits.shape[1])
    if not torch.all((frame_targets == 0) | (frame_targets == 1)):
        raise ValueError("frame targets must be binary")
    positive_mask = mask & (frame_targets == 1)
    negative_mask = mask & (frame_targets == 0)
    positive_count = int(positive_mask.sum().item())
    negative_count = int(negative_mask.sum().item())
    if positive_count == 0 or negative_count == 0:
        raise ValueError("balanced frame BCE requires both target and background frames")
    per_frame = nn.functional.binary_cross_entropy_with_logits(
        logits, frame_targets, reduction="none"
    )
    positive_loss = per_frame[positive_mask].mean()
    negative_loss = per_frame[negative_mask].mean()
    balanced = 0.5 * (positive_loss + negative_loss)
    details: dict[str, float | int] = {
        "positive_frame_count": positive_count,
        "negative_frame_count": negative_count,
        "positive_frame_loss": float(positive_loss.detach().item()),
        "negative_frame_loss": float(negative_loss.detach().item()),
        "balanced_frame_loss": float(balanced.detach().item()),
        "unweighted_valid_frame_loss": float(per_frame[mask].mean().detach().item()),
    }
    return balanced, details


def evaluate_frame_model(
    model: CausalKWSBaseline,
    loader: Iterable[dict[str, object]],
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    positive_loss_sum = 0.0
    negative_loss_sum = 0.0
    valid_loss_sum = 0.0
    positive_count = 0
    negative_count = 0
    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    clip_labels: list[int] = []
    clip_max_scores: list[float] = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            targets = batch["frame_targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            temporal_logits = model(inputs)
            output_lengths = model.output_lengths(input_lengths)
            if not torch.equal(output_lengths.cpu(), batch["output_lengths"]):
                raise RuntimeError("model/data output lengths disagree")
            logits = temporal_logits[:, 0, :]
            mask = valid_output_mask(output_lengths, logits.shape[1])
            positive_mask = mask & (targets == 1)
            negative_mask = mask & (targets == 0)
            per_frame = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            positive_loss_sum += float(per_frame[positive_mask].sum().item())
            negative_loss_sum += float(per_frame[negative_mask].sum().item())
            valid_loss_sum += float(per_frame[mask].sum().item())
            positive_count += int(positive_mask.sum().item())
            negative_count += int(negative_mask.sum().item())
            for index, valid_length in enumerate(output_lengths.tolist()):
                valid_logits = logits[index, :valid_length].detach().cpu().numpy().astype(np.float32)
                valid_targets = targets[index, :valid_length].detach().cpu().numpy().astype(np.int64)
                logits_all.append(valid_logits)
                targets_all.append(valid_targets)
                clip_labels.append(int(batch["labels"][index].item()))
                clip_max_scores.append(float(valid_logits.max()))
    if positive_count == 0 or negative_count == 0:
        raise RuntimeError("frame evaluation requires both frame classes")
    labels = np.concatenate(targets_all)
    scores = np.concatenate(logits_all)
    positive_loss = positive_loss_sum / positive_count
    negative_loss = negative_loss_sum / negative_count
    return {
        "positive_frame_count": positive_count,
        "negative_frame_count": negative_count,
        "positive_frame_loss": positive_loss,
        "negative_frame_loss": negative_loss,
        "balanced_frame_loss": 0.5 * (positive_loss + negative_loss),
        "unweighted_valid_frame_loss": valid_loss_sum / (positive_count + negative_count),
        "frame_roc_auc": binary_roc_auc(labels, scores),
        "clip_max_frame_roc_auc": binary_roc_auc(clip_labels, clip_max_scores),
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


def train_frame_supervised_seed(
    *,
    train_examples: Sequence[FrameSupervisedExample],
    validation_examples: Sequence[FrameSupervisedExample],
    seed: int,
    checkpoint_path: str | Path,
    frozen_hashes: dict[str, str],
    alignment_config: TemporalAlignmentConfig | None = None,
    model_config: BaselineConfig | None = None,
    training_config: TrainingConfig | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[CausalKWSBaseline, dict[str, object]]:
    selected_alignment = alignment_config or TemporalAlignmentConfig()
    selected_model = model_config or BaselineConfig()
    selected_training = training_config or TrainingConfig()
    set_deterministic_runtime(seed, selected_training.torch_threads)
    device = torch.device("cpu")
    model = CausalKWSBaseline(selected_model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=selected_training.learning_rate,
        weight_decay=selected_training.weight_decay,
    )
    train_loader, train_sampler = make_frame_train_loader(train_examples, selected_training, seed)
    validation_loader = make_frame_evaluation_loader(validation_examples, selected_training)
    destination = Path(checkpoint_path)
    best_validation_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, selected_training.max_epochs + 1):
        started = time.perf_counter()
        train_sampler.set_epoch(epoch - 1)
        model.train()
        batch_losses = []
        batch_unweighted_losses = []
        for batch in train_loader:
            inputs = batch["inputs"].to(device)
            targets = batch["frame_targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            temporal_logits = model(inputs)
            output_lengths = model.output_lengths(input_lengths)
            loss, details = balanced_frame_bce(temporal_logits, targets, output_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(f"seed {seed} epoch {epoch}: frame loss is NaN/Inf")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), selected_training.gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"seed {seed} epoch {epoch}: gradient norm is NaN/Inf")
            optimizer.step()
            batch_losses.append(float(loss.item()))
            batch_unweighted_losses.append(float(details["unweighted_valid_frame_loss"]))

        validation_metrics = evaluate_frame_model(model, validation_loader, device)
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
            "validation_clip_max_frame_roc_auc": validation_metrics[
                "clip_max_frame_roc_auc"
            ],
            "epoch_seconds": time.perf_counter() - started,
        }
        balanced_validation = float(validation_metrics["balanced_frame_loss"])
        improved = (
            balanced_validation
            < best_validation_loss - selected_training.early_stopping_min_delta
        )
        if improved:
            best_validation_loss = balanced_validation
            best_epoch = epoch
            epochs_without_improvement = 0
            payload = {
                "format_version": "phase1e-frame-supervised-standard-conv-v1",
                "seed": seed,
                "best_epoch": epoch,
                "model_config": selected_model.as_dict(),
                "training_config": selected_training.as_dict(),
                "alignment_config": selected_alignment.as_dict(),
                "loss": {
                    "criterion": "BCEWithLogitsLoss(reduction=none)",
                    "balancing": "0.5 * mean(target-frame BCE) + 0.5 * mean(valid background-frame BCE)",
                    "pos_weight": None,
                    "window_sampling": None,
                },
                "validation_frame_metrics": validation_metrics,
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
            _atomic_torch_save(payload, destination)
        else:
            epochs_without_improvement += 1
        epoch_metrics["best"] = improved
        history.append(epoch_metrics)
        if progress:
            progress(epoch_metrics)
        if epochs_without_improvement >= selected_training.early_stopping_patience:
            break

    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, {
        "seed": seed,
        "checkpoint": str(destination),
        "best_epoch": best_epoch,
        "best_validation_balanced_frame_loss": best_validation_loss,
        "epochs_ran": len(history),
        "history": history,
        "checkpoint_validation_frame_metrics": checkpoint["validation_frame_metrics"],
    }
