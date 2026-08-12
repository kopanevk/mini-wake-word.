"""Deterministic Phase 1C data, batching, checkpoint, and training utilities."""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import random
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset

from .data import (
    cached_audio_path,
    ensure_cached_audio,
    load_golos_metadata,
    load_wav,
    read_manifest,
    refresh_audio_asset_urls,
    sha256_file,
)
from .evaluation import (
    binary_average_precision,
    binary_roc_auc,
    masked_length_normalized_smooth_max,
    poisson_exact_rate_interval,
)
from .frontend import FrontendConfig, FrontendStats, LogMelFrontend
from .models.baseline import BaselineConfig, CausalKWSBaseline


TARGET_TOKEN = "алиса"
PHASE1C_SEEDS = (17, 29, 43)
ALLOWED_MANIFEST_FILENAMES = ("train_ids.txt", "val_ids.txt")
FROZEN_PHASE1C_SHA256 = {
    "data/splits/train_ids.txt": "9901b365208a7384caaf40094b1349b0759b6bab901c0960d5df3ae2939a720e",
    "data/splits/val_ids.txt": "6f0b3a755a04401c55342ebed82469d22db1d44be42a3c8901e362a445db3912",
    "src/miniwakeword/frontend.py": "22214f5cb131b50652978cd82d176cec1d9e3b05a364bd4cde0479ff00338051",
    "artifacts/frontend/train_logmel_stats.npz": "91e1a9105dd37fd663fc29ed8dc006c037b407c9e6ae8a6138e5b881501c59b9",
}


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    positives_per_batch: int = 32
    tau: float = 0.5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    early_stopping_patience: int = 6
    early_stopping_min_delta: float = 1e-4
    gradient_clip_norm: float = 1.0
    validation_batch_size: int = 64
    num_workers: int = 0
    torch_threads: int = 4

    def __post_init__(self) -> None:
        expected = {
            "batch_size": 64,
            "positives_per_batch": 32,
            "tau": 0.5,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "max_epochs": 30,
            "early_stopping_patience": 6,
            "early_stopping_min_delta": 1e-4,
            "gradient_clip_norm": 1.0,
            "validation_batch_size": 64,
            "num_workers": 0,
            "torch_threads": 4,
        }
        if asdict(self) != expected:
            raise ValueError("Phase 1C training protocol is frozen; create a new experiment version to change it")

    @property
    def negatives_per_batch(self) -> int:
        return self.batch_size - self.positives_per_batch

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureExample:
    utterance_id: str
    features: np.ndarray
    label: int
    duration_seconds: float

    def __post_init__(self) -> None:
        features = np.asarray(self.features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 40 or features.shape[0] <= 0:
            raise ValueError("features must have shape [T, 40]")
        if not np.all(np.isfinite(features)):
            raise ValueError("features contain NaN/Inf")
        if self.label not in (0, 1) or self.duration_seconds <= 0:
            raise ValueError("invalid label/duration")
        object.__setattr__(self, "features", np.ascontiguousarray(features))


def phase1c_manifest_paths(root: str | Path) -> tuple[Path, Path]:
    directory = Path(root) / "data" / "splits"
    return tuple(directory / filename for filename in ALLOWED_MANIFEST_FILENAMES)  # type: ignore[return-value]


def assert_frozen_phase1c_inputs(root: str | Path) -> dict[str, str]:
    root_path = Path(root)
    observed = {}
    for relative_path, expected_hash in FROZEN_PHASE1C_SHA256.items():
        path = root_path / relative_path
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"frozen Phase 1A/1B input changed: {relative_path}: {actual_hash}")
        observed[relative_path] = actual_hash
    return observed


def load_phase1c_ids(root: str | Path) -> tuple[list[str], list[str]]:
    train_path, validation_path = phase1c_manifest_paths(root)
    train_ids = read_manifest(train_path)
    validation_ids = read_manifest(validation_path)
    overlap = set(train_ids) & set(validation_ids)
    if overlap:
        raise RuntimeError(f"TRAIN/VALIDATION IDs overlap: {sorted(overlap)[:3]}")
    return train_ids, validation_ids


def normalize_transcription(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"[0-9a-zа-яё]+", normalized))


def transcript_label(transcription: str) -> int:
    return int(TARGET_TOKEN in normalize_transcription(transcription).split())


def cache_audio_for_ids(
    utterance_ids: Sequence[str],
    metadata: dict[str, dict],
    audio_cache: str | Path,
    *,
    allow_download: bool,
    workers: int = 4,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    missing_metadata = [utterance_id for utterance_id in utterance_ids if utterance_id not in metadata]
    if missing_metadata:
        raise RuntimeError(f"manifest IDs missing from metadata: {missing_metadata[:3]}")
    uncached_rows = [
        metadata[utterance_id]
        for utterance_id in utterance_ids
        if not cached_audio_path(audio_cache, metadata[utterance_id]).exists()
    ]
    if uncached_rows and not allow_download:
        raise FileNotFoundError(
            f"{len(uncached_rows)} required TRAIN/VALIDATION WAVs are not cached; use --download-missing"
        )
    if uncached_rows:
        if progress:
            progress(f"refreshing signed URLs for {len(uncached_rows)} required utterances")
        page_count = refresh_audio_asset_urls(uncached_rows)
        if progress:
            progress(f"refreshed {page_count} TRAIN/VALIDATION dataset pages")

    def cache_one(utterance_id: str) -> tuple[str, Path]:
        row = metadata[utterance_id]
        return utterance_id, ensure_cached_audio(row, audio_cache, allow_download=allow_download)

    paths: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(cache_one, utterance_id): utterance_id for utterance_id in utterance_ids}
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            utterance_id, path = future.result()
            paths[utterance_id] = path
            if progress and (completed % 250 == 0 or completed == len(futures)):
                progress(f"required audio cache: {completed}/{len(futures)}")
    return paths


def load_feature_examples(
    utterance_ids: Sequence[str],
    metadata: dict[str, dict],
    cached_paths: dict[str, Path],
    frontend: LogMelFrontend,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[FeatureExample]:
    examples = []
    for index, utterance_id in enumerate(utterance_ids, 1):
        row = metadata[utterance_id]
        waveform, sample_rate = load_wav(cached_paths[utterance_id])
        duration = waveform.shape[1] / sample_rate
        if not math.isclose(duration, float(row["duration"]), rel_tol=0, abs_tol=1e-6):
            raise RuntimeError(f"duration mismatch for {utterance_id}: {duration} != {row['duration']}")
        features = frontend(waveform, sample_rate, normalize=True)
        examples.append(
            FeatureExample(
                utterance_id=utterance_id,
                features=features,
                label=transcript_label(str(row["transcription"])),
                duration_seconds=duration,
            )
        )
        if progress and (index % 250 == 0 or index == len(utterance_ids)):
            progress(f"frozen frontend features: {index}/{len(utterance_ids)}")
    return examples


def examples_inventory(examples: Sequence[FeatureExample]) -> dict[str, float | int]:
    positives = [example for example in examples if example.label == 1]
    negatives = [example for example in examples if example.label == 0]
    positive_hours = sum(example.duration_seconds for example in positives) / 3_600.0
    negative_hours = sum(example.duration_seconds for example in negatives) / 3_600.0
    inventory: dict[str, float | int] = {
        "total_count": len(examples),
        "total_hours": positive_hours + negative_hours,
        "positive_count": len(positives),
        "positive_hours": positive_hours,
        "negative_count": len(negatives),
        "negative_hours": negative_hours,
    }
    if negatives:
        inventory.update(
            {
                "one_event_fa_per_hour_step": 1.0 / negative_hours,
                "zero_event_approx_one_sided_95_upper_fa_per_hour": 3.0 / negative_hours,
                "zero_event_exact_two_sided_95_upper_fa_per_hour": poisson_exact_rate_interval(
                    0, negative_hours
                )[1],
            }
        )
    return inventory


class FeatureDataset(Dataset[FeatureExample]):
    def __init__(self, examples: Sequence[FeatureExample]) -> None:
        if not examples:
            raise ValueError("dataset must not be empty")
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> FeatureExample:
        return self.examples[index]


def collate_feature_examples(examples: Sequence[FeatureExample]) -> dict[str, object]:
    if not examples:
        raise ValueError("cannot collate an empty batch")
    lengths = torch.tensor([example.features.shape[0] for example in examples], dtype=torch.long)
    maximum_length = int(lengths.max().item())
    inputs = torch.zeros((len(examples), 40, maximum_length), dtype=torch.float32)
    for index, example in enumerate(examples):
        feature_tensor = torch.from_numpy(example.features.T)
        inputs[index, :, : feature_tensor.shape[1]] = feature_tensor
    return {
        "inputs": inputs,
        "input_lengths": lengths,
        "labels": torch.tensor([example.label for example in examples], dtype=torch.float32),
        "durations_seconds": torch.tensor(
            [example.duration_seconds for example in examples], dtype=torch.float64
        ),
        "utterance_ids": [example.utterance_id for example in examples],
    }


class ControlledClassBatchSampler(BatchSampler):
    """Every batch has 32 positives and 32 negatives; no loss pos_weight is used."""

    def __init__(self, labels: Sequence[int], config: TrainingConfig, seed: int) -> None:
        self.positive_indices = np.asarray([index for index, label in enumerate(labels) if label == 1])
        self.negative_indices = np.asarray([index for index, label in enumerate(labels) if label == 0])
        if self.positive_indices.size == 0 or self.negative_indices.size == 0:
            raise ValueError("controlled sampler requires both classes")
        self.config = config
        self.seed = int(seed)
        self.total_count = len(labels)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.total_count / self.config.batch_size)

    @staticmethod
    def _cycled_permutations(indices: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        pieces = []
        remaining = count
        while remaining > 0:
            permutation = rng.permutation(indices)
            take = min(remaining, permutation.size)
            pieces.append(permutation[:take])
            remaining -= take
        return np.concatenate(pieces)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        batch_count = len(self)
        negative_slots = batch_count * self.config.negatives_per_batch
        positive_slots = batch_count * self.config.positives_per_batch
        negatives = self._cycled_permutations(self.negative_indices, negative_slots, rng)
        positives = self._cycled_permutations(self.positive_indices, positive_slots, rng)
        for batch_index in range(batch_count):
            negative_start = batch_index * self.config.negatives_per_batch
            positive_start = batch_index * self.config.positives_per_batch
            batch = np.concatenate(
                [
                    positives[positive_start : positive_start + self.config.positives_per_batch],
                    negatives[negative_start : negative_start + self.config.negatives_per_batch],
                ]
            )
            yield [int(value) for value in rng.permutation(batch)]


def make_train_loader(
    examples: Sequence[FeatureExample], config: TrainingConfig, seed: int
) -> tuple[DataLoader, ControlledClassBatchSampler]:
    dataset = FeatureDataset(examples)
    sampler = ControlledClassBatchSampler([example.label for example in examples], config, seed)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers,
        collate_fn=collate_feature_examples,
    )
    return loader, sampler


def make_validation_loader(examples: Sequence[FeatureExample], config: TrainingConfig) -> DataLoader:
    return DataLoader(
        FeatureDataset(examples),
        batch_size=config.validation_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_feature_examples,
    )


def set_deterministic_runtime(seed: int, torch_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def _validation_clip_metrics(
    model: CausalKWSBaseline,
    loader: DataLoader,
    criterion: nn.BCEWithLogitsLoss,
    tau: float,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    losses = []
    labels_all = []
    logits_all = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            labels = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            pooled_logits = masked_length_normalized_smooth_max(temporal_logits, valid_lengths, tau)
            per_example_loss = criterion(pooled_logits, labels)
            if not torch.isfinite(per_example_loss).all():
                raise RuntimeError("validation loss contains NaN/Inf")
            losses.extend(per_example_loss.detach().cpu().tolist())
            labels_all.extend(labels.detach().cpu().to(torch.int64).tolist())
            logits_all.extend(pooled_logits.detach().cpu().tolist())
    loss_values = np.asarray(losses, dtype=np.float64)
    label_values = np.asarray(labels_all, dtype=np.int64)
    positive_loss = float(loss_values[label_values == 1].mean())
    negative_loss = float(loss_values[label_values == 0].mean())
    return {
        "loss": float(loss_values.mean()),
        "positive_loss": positive_loss,
        "negative_loss": negative_loss,
        "balanced_loss": 0.5 * (positive_loss + negative_loss),
        "roc_auc": binary_roc_auc(labels_all, logits_all),
        "average_precision": binary_average_precision(labels_all, logits_all),
        "labels": labels_all,
        "pooled_logits": logits_all,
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


def build_checkpoint_payload(
    *,
    model: CausalKWSBaseline,
    optimizer: torch.optim.Optimizer,
    model_config: BaselineConfig,
    training_config: TrainingConfig,
    seed: int,
    epoch: int,
    validation_metrics: dict[str, object],
    frozen_hashes: dict[str, str],
) -> dict[str, object]:
    stored_metrics = {
        key: value
        for key, value in validation_metrics.items()
        if key not in {"labels", "pooled_logits"}
    }
    return {
        "format_version": "phase1c-standard-conv-v1",
        "seed": seed,
        "best_epoch": epoch,
        "model_config": model_config.as_dict(),
        "training_config": training_config.as_dict(),
        "validation_metrics": stored_metrics,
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


def train_one_seed(
    *,
    train_examples: Sequence[FeatureExample],
    validation_examples: Sequence[FeatureExample],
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
    train_criterion = nn.BCEWithLogitsLoss()
    validation_criterion = nn.BCEWithLogitsLoss(reduction="none")
    train_loader, train_sampler = make_train_loader(train_examples, selected_training_config, seed)
    validation_loader = make_validation_loader(validation_examples, selected_training_config)
    best_balanced_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    destination = Path(checkpoint_path)
    for epoch in range(1, selected_training_config.max_epochs + 1):
        epoch_started = time.perf_counter()
        train_sampler.set_epoch(epoch - 1)
        model.train()
        running_loss = 0.0
        example_count = 0
        for batch in train_loader:
            inputs = batch["inputs"].to(device)
            labels = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            pooled_logits = masked_length_normalized_smooth_max(
                temporal_logits, valid_lengths, selected_training_config.tau
            )
            loss = train_criterion(pooled_logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"seed {seed} epoch {epoch}: training loss is NaN/Inf")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), selected_training_config.gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"seed {seed} epoch {epoch}: gradient norm is NaN/Inf")
            optimizer.step()
            running_loss += float(loss.item()) * labels.numel()
            example_count += labels.numel()
        validation_metrics = _validation_clip_metrics(
            model,
            validation_loader,
            validation_criterion,
            selected_training_config.tau,
            device,
        )
        epoch_metrics: dict[str, object] = {
            "epoch": epoch,
            "train_balanced_sampler_loss": running_loss / example_count,
            "validation_loss": validation_metrics["loss"],
            "validation_positive_loss": validation_metrics["positive_loss"],
            "validation_negative_loss": validation_metrics["negative_loss"],
            "validation_balanced_loss": validation_metrics["balanced_loss"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_average_precision": validation_metrics["average_precision"],
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(epoch_metrics)
        balanced_loss = float(validation_metrics["balanced_loss"])
        improved = balanced_loss < best_balanced_loss - selected_training_config.early_stopping_min_delta
        if improved:
            best_balanced_loss = balanced_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            payload = build_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                model_config=selected_model_config,
                training_config=selected_training_config,
                seed=seed,
                epoch=epoch,
                validation_metrics=validation_metrics,
                frozen_hashes=frozen_hashes,
            )
            _atomic_torch_save(payload, destination)
        else:
            epochs_without_improvement += 1
        epoch_metrics["best"] = improved
        if progress:
            progress(epoch_metrics)
        if epochs_without_improvement >= selected_training_config.early_stopping_patience:
            break
    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    result = {
        "seed": seed,
        "checkpoint": str(destination),
        "best_epoch": best_epoch,
        "best_validation_balanced_loss": best_balanced_loss,
        "epochs_ran": len(history),
        "history": history,
        "checkpoint_validation_metrics": checkpoint["validation_metrics"],
    }
    return model, result


def write_json(path: str | Path, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        temporary.replace(destination)
        destination.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_frozen_frontend(root: str | Path) -> LogMelFrontend:
    root_path = Path(root)
    config = FrontendConfig()
    stats = FrontendStats.load(root_path / "artifacts" / "frontend" / "train_logmel_stats.npz", config)
    expected_train_hash = FROZEN_PHASE1C_SHA256["data/splits/train_ids.txt"]
    if stats.train_manifest_sha256 != expected_train_hash:
        raise RuntimeError("frontend statistics do not belong to frozen TRAIN")
    return LogMelFrontend(config, stats)


def load_metadata(root: str | Path) -> dict[str, dict]:
    return load_golos_metadata(Path(root) / "cache" / "golos")
