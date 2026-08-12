"""Frozen helpers for the Golos farfield ``канал`` controlled KWS experiment.

The module contains no access path to the custom TEST, final FA holdout, or
phonetic-confusable manifests during model development.  Preparation code may
use the metadata-only split helpers before the protocol is frozen; training
loads only the two development JSONL snapshots.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import tempfile
import unicodedata

import numpy as np
import torch
from torch.utils.data import BatchSampler

from .evaluation import (
    InferenceRecord,
    PostprocessConfig,
    binary_average_precision,
    binary_roc_auc,
    event_indices,
    event_metrics,
    poisson_exact_rate_interval,
)
from .frontend import FrontendConfig, FrontendStats, LogMelFrontend


SOURCE = "bond005/sberdevices_golos_100h_farfield"
REVISION = "c93949f7140beef4adc404e7b54841e957f81c54"
TARGET_LEMMA = "канал"
TARGET_FORMS = (
    "канал",
    "канала",
    "каналу",
    "каналом",
    "канале",
    "каналы",
    "каналов",
    "каналам",
    "каналами",
    "каналах",
)
TARGET_FORM_SET = frozenset(TARGET_FORMS)
SPLIT_SEED = "miniwakeword-kanal-controlled-v1"
TRAINING_SEEDS = (17, 29, 43)
ASSISTANT_NAMES = frozenset(
    {"алекса", "алиса", "афина", "джой", "маруся", "салют", "сбер", "сири", "гугл"}
)
NUMBER_WORDS = frozenset(
    {
        "ноль", "один", "одна", "одно", "два", "две", "три", "четыре", "пять",
        "шесть", "семь", "восемь", "девять", "десять", "одиннадцать", "двенадцать",
        "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать",
        "восемнадцать", "девятнадцать", "двадцать", "тридцать", "сорок", "пятьдесят",
        "шестьдесят", "семьдесят", "восемьдесят", "девяносто", "сто", "двести",
        "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот",
        "девятьсот", "тысяча", "тысячи", "тысяч",
    }
)
RUSSIAN_VOWELS = frozenset("аеёиоуыэюя")
NEAR_GROUPS = ("бп", "вф", "гкх", "дт", "жшщ", "зсц", "аея", "оё", "иы", "ую", "еэ")
NEAR_PAIRS = frozenset(
    (left, right)
    for group in NEAR_GROUPS
    for left in group
    for right in group
)


@dataclass(frozen=True)
class SamplerConfig:
    batch_size: int = 64
    positives_per_batch: int = 32

    def __post_init__(self) -> None:
        if self.batch_size != 64 or self.positives_per_batch != 32:
            raise ValueError("kanal sampler is frozen at 32 positives + 32 negatives")

    @property
    def negatives_per_batch(self) -> int:
        return self.batch_size - self.positives_per_batch

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class KanalTrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    early_stopping_patience: int = 6
    early_stopping_min_delta: float = 1e-4
    gradient_clip_norm: float = 1.0
    validation_batch_size: int = 64
    num_workers: int = 0
    torch_threads: int = 4
    top_k: int = 3

    def __post_init__(self) -> None:
        expected = {
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "max_epochs": 30,
            "early_stopping_patience": 6,
            "early_stopping_min_delta": 1e-4,
            "gradient_clip_norm": 1.0,
            "validation_batch_size": 64,
            "num_workers": 0,
            "torch_threads": 4,
            "top_k": 3,
        }
        if asdict(self) != expected:
            raise ValueError("kanal training configuration is frozen")

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class AugmentationConfig:
    clean_probability: float = 0.30
    gain_only_probability: float = 0.20
    background_only_probability: float = 0.20
    gain_and_background_probability: float = 0.30
    gain_db_min: float = -6.0
    gain_db_max: float = 6.0
    snr_db_min: float = 5.0
    snr_db_max: float = 20.0
    peak_limit: float = 0.999
    rms_epsilon: float = 1e-8

    def __post_init__(self) -> None:
        probabilities = (
            self.clean_probability,
            self.gain_only_probability,
            self.background_only_probability,
            self.gain_and_background_probability,
        )
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("augmentation category probabilities must sum to one")
        if any(value < 0 for value in probabilities):
            raise ValueError("augmentation probabilities must be non-negative")
        if not self.gain_db_min < self.gain_db_max or not self.snr_db_min < self.snr_db_max:
            raise ValueError("augmentation ranges are invalid")
        if not 0 < self.peak_limit <= 1 or self.rms_epsilon <= 0:
            raise ValueError("augmentation safety constants are invalid")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointConfig:
    metric: str = "validation clip max-valid-temporal-logit ROC AUC"
    direction: str = "maximize"
    patience: int = 6
    min_delta: float = 1e-4

    def __post_init__(self) -> None:
        if (
            self.metric != "validation clip max-valid-temporal-logit ROC AUC"
            or self.direction != "maximize"
            or self.patience != 6
            or self.min_delta != 1e-4
        ):
            raise ValueError("kanal checkpoint selection is frozen")

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationGateConfig:
    primary_fa_per_hour: float = 1.0
    working_min_mean_max_frame_auc: float = 0.90
    working_min_seed_max_frame_auc: float = 0.80
    working_max_mean_primary_frr: float = 0.50
    working_max_mean_middle_primary_frr: float = 0.55
    augmentation_min_mean_frr_improvement_pp: float = 5.0
    augmentation_min_improved_seed_count: int = 2
    augmentation_max_mean_auc_drop: float = 0.01

    def __post_init__(self) -> None:
        if asdict(self) != {
            "primary_fa_per_hour": 1.0,
            "working_min_mean_max_frame_auc": 0.90,
            "working_min_seed_max_frame_auc": 0.80,
            "working_max_mean_primary_frr": 0.50,
            "working_max_mean_middle_primary_frr": 0.55,
            "augmentation_min_mean_frr_improvement_pp": 5.0,
            "augmentation_min_improved_seed_count": 2,
            "augmentation_max_mean_auc_drop": 0.01,
        }:
            raise ValueError("kanal validation gate is frozen")

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class WaveExample:
    utterance_id: str
    transcription: str
    normalized_transcription: str
    tokens: tuple[str, ...]
    target_forms_present: tuple[str, ...]
    target_position: str
    label: int
    duration_seconds: float
    audio_path: str
    sample_rate: int
    clean_features: np.ndarray

    def __post_init__(self) -> None:
        features = np.asarray(self.clean_features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 40 or not np.all(np.isfinite(features)):
            raise ValueError("WaveExample features must be finite [T, 40]")
        if (
            self.label not in (0, 1)
            or self.duration_seconds <= 0
            or self.sample_rate != 16_000
            or not self.audio_path
        ):
            raise ValueError("WaveExample label/duration/sample rate is invalid")
        if bool(self.target_forms_present) != bool(self.label):
            raise ValueError("WaveExample target forms and label disagree")
        object.__setattr__(self, "clean_features", np.ascontiguousarray(features))


class UnionFind:
    def __init__(self, count: int) -> None:
        self.parent = list(range(count))
        self.size = [1] * count

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).lower()
    normalized = "".join(
        " " if unicodedata.category(character)[0] in {"P", "S"} else character
        for character in normalized
    )
    return " ".join(normalized.split())


def transcript_tokens(value: object) -> tuple[str, ...]:
    normalized = normalize_text(value)
    return tuple(normalized.split()) if normalized else ()


def canonical_near_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    canonical: list[str] = []
    for token in tokens:
        if token in ASSISTANT_NAMES:
            value = "<assistant>"
        elif token in NUMBER_WORDS or re.fullmatch(r"\d+", token):
            value = "<number>"
        else:
            value = token
        if value == "<number>" and canonical and canonical[-1] == value:
            continue
        canonical.append(value)
    return tuple(canonical)


def stable_hash(label: str, value: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}|{label}|{value}".encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, content: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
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
            handle.write(content)
        temporary.replace(destination)
        destination.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path: str | Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: str | Path, rows: Sequence[dict[str, object]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"malformed JSONL {path}:{line_number}: {error}") from error
        if not isinstance(value, dict):
            raise RuntimeError(f"JSONL row is not an object: {path}:{line_number}")
        rows.append(value)
    return rows


def target_forms_in_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(set(tokens) & TARGET_FORM_SET))


def target_occurrence_positions(tokens: Sequence[str]) -> Counter[str]:
    positions: Counter[str] = Counter()
    for index, token in enumerate(tokens):
        if token not in TARGET_FORM_SET:
            continue
        if index == 0:
            positions["first"] += 1
        elif index == len(tokens) - 1:
            positions["last"] += 1
        else:
            positions["middle"] += 1
    return positions


def primary_target_position(tokens: Sequence[str]) -> str:
    positions = target_occurrence_positions(tokens)
    if not positions:
        return "none"
    return sorted(positions, key=lambda name: (-positions[name], {"middle": 0, "first": 1, "last": 2}[name]))[0]


def quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires values")
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability, method="linear"))


def summarize_rows(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    durations = [float(row["duration"]) for row in rows]
    positives = [row for row in rows if bool(row["label"])]
    position_counts: Counter[str] = Counter()
    for row in positives:
        position_counts.update(target_occurrence_positions(tuple(row["tokens"])))
    occurrences = sum(position_counts.values())
    return {
        "utterances": len(rows),
        "hours": sum(durations) / 3600.0,
        "positive_utterances": len(positives),
        "negative_utterances": len(rows) - len(positives),
        "positive_hours": sum(float(row["duration"]) for row in positives) / 3600.0,
        "negative_hours": sum(float(row["duration"]) for row in rows if not bool(row["label"])) / 3600.0,
        "target_occurrences": occurrences,
        "position_counts": dict(position_counts),
        "position_pct": {
            name: (100.0 * position_counts[name] / occurrences if occurrences else 0.0)
            for name in ("first", "middle", "last")
        },
        "duration_seconds": {
            "p10": quantile(durations, 0.10) if durations else None,
            "median": quantile(durations, 0.50) if durations else None,
            "p90": quantile(durations, 0.90) if durations else None,
        },
        "source_split_counts": dict(Counter(str(row["source_split"]) for row in rows)),
        "unique_normalized_transcripts": len({str(row["normalized_transcription"]) for row in rows}),
    }


def build_near_duplicate_components(rows: Sequence[dict[str, object]]) -> list[list[dict[str, object]]]:
    """Group exact/canonical duplicates and token-edit-distance-one near duplicates.

    The edit rule is deliberately narrow: canonicalized transcripts must have
    at least four tokens and differ by at most one whole-token insertion,
    deletion, or substitution.  Assistant names and number sequences are
    canonicalized first.  Transitive components are kept intact.
    """

    if not rows:
        return []
    union = UnionFind(len(rows))
    tokens_by_index = [canonical_near_tokens(tuple(row["tokens"])) for row in rows]
    exact: dict[tuple[str, ...], list[int]] = defaultdict(list)
    deletion: dict[tuple[int, tuple[str, ...]], list[int]] = defaultdict(list)
    for index, tokens in enumerate(tokens_by_index):
        exact[tokens].append(index)
        if len(tokens) >= 4:
            for token_index in range(len(tokens)):
                deletion[(len(tokens), tokens[:token_index] + tokens[token_index + 1 :])].append(index)
    for indices in exact.values():
        for index in indices[1:]:
            union.union(indices[0], index)
    # Same-length transcripts sharing a one-token deletion differ by at most
    # one substitution at that position.
    for indices in deletion.values():
        for index in indices[1:]:
            union.union(indices[0], index)
    # One insertion/deletion: a long transcript's deletion equals a shorter
    # canonical transcript.  The shorter side must still have >=4 tokens.
    for (long_length, reduced), long_indices in deletion.items():
        if long_length - 1 < 4:
            continue
        for short_index in exact.get(reduced, []):
            for long_index in long_indices:
                union.union(short_index, long_index)
    components: dict[int, list[dict[str, object]]] = defaultdict(list)
    for index, row in enumerate(rows):
        components[union.find(index)].append(row)
    result = list(components.values())
    result.sort(
        key=lambda group: stable_hash(
            "near-component",
            "|".join(sorted(str(row["utterance_id"]) for row in group)),
        )
    )
    return result


def build_exact_transcript_components(
    rows: Sequence[dict[str, object]],
) -> list[list[dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["normalized_transcription"])].append(row)
    return sorted(
        groups.values(),
        key=lambda group: stable_hash("exact-component", component_key(group)),
    )


def component_key(component: Sequence[dict[str, object]]) -> str:
    return "|".join(sorted(str(row["utterance_id"]) for row in component))


def assign_positive_components(
    components: Sequence[Sequence[dict[str, object]]],
    targets: dict[str, int],
) -> dict[str, list[dict[str, object]]]:
    assignments = {name: [] for name in targets}
    counts = {name: 0 for name in targets}
    position_targets = {
        name: Counter()
        for name in targets
    }
    global_positions: Counter[str] = Counter()
    for component in components:
        for row in component:
            global_positions.update(target_occurrence_positions(tuple(row["tokens"])))
    total_target_rows = sum(targets.values())
    for name, target in targets.items():
        for position, count in global_positions.items():
            position_targets[name][position] = count * target / total_target_rows

    ordered = sorted(
        components,
        key=lambda group: (
            -len(group),
            -sum(float(row["duration"]) for row in group),
            stable_hash("positive-component-order", component_key(group)),
        ),
    )
    for component in ordered:
        size = len(component)
        component_positions: Counter[str] = Counter()
        for row in component:
            component_positions.update(target_occurrence_positions(tuple(row["tokens"])))
        options = []
        for name, target in targets.items():
            projected = counts[name] + size
            overflow = max(0, projected - target)
            count_deficit = (target - counts[name]) / max(target, 1)
            # Current position counts are inexpensive to derive at this scale.
            current_positions: Counter[str] = Counter()
            for existing in assignments[name]:
                current_positions.update(target_occurrence_positions(tuple(existing["tokens"])))
            position_gain = sum(
                min(component_positions[position], max(0.0, position_targets[name][position] - current_positions[position]))
                for position in ("first", "middle", "last")
            )
            score = (
                overflow,
                -count_deficit,
                -position_gain,
                stable_hash(f"positive-choice:{name}", component_key(component)),
            )
            options.append((score, name))
        _, selected = min(options)
        assignments[selected].extend(component)
        counts[selected] += size
    return assignments


def _substitution_cost(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if (left, right) in NEAR_PAIRS:
        return 0.35
    if left in "ьъ" or right in "ьъ":
        return 0.45
    if {left, right} == {"й", "и"}:
        return 0.4
    return 1.0


def weighted_distance(left: str, right: str) -> float:
    previous = [float(index) for index in range(len(right) + 1)]
    for left_index, left_character in enumerate(left, 1):
        current = [float(left_index)]
        for right_index, right_character in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1.0,
                    previous[right_index] + 1.0,
                    previous[right_index - 1] + _substitution_cost(left_character, right_character),
                )
            )
        previous = current
    return previous[-1]


def grapheme_similarity(left: str, right: str) -> float:
    return 1.0 - weighted_distance(left, right) / max(len(left), len(right), 1)


def token_is_confusable(token: str) -> bool:
    if token in TARGET_FORM_SET or not re.fullmatch(r"[а-яё]+", token):
        return False
    for form in TARGET_FORMS:
        if len(form) < 4:
            continue
        if len(token) > len(form):
            prefix = token[: len(form)]
            if token.startswith(form) or grapheme_similarity(form, prefix) >= 0.90:
                return True
        length_ratio = min(len(form), len(token)) / max(len(form), len(token))
        if length_ratio >= 0.60 and grapheme_similarity(form, token) >= 0.70:
            return True
    return False


def assign_negative_components(
    components: Sequence[Sequence[dict[str, object]]],
    target_hours: dict[str, float],
) -> dict[str, list[dict[str, object]]]:
    assignments = {name: [] for name in target_hours}
    durations = {name: 0.0 for name in target_hours}
    ordered = sorted(
        components,
        key=lambda group: (
            -sum(float(row["duration"]) for row in group),
            stable_hash("negative-component-order", component_key(group)),
        ),
    )
    for component in ordered:
        seconds = sum(float(row["duration"]) for row in component)
        options = []
        for name, hours in target_hours.items():
            target_seconds = hours * 3600.0
            normalized_deficit = (target_seconds - durations[name]) / max(target_seconds, 1.0)
            projected_overflow = max(0.0, durations[name] + seconds - target_seconds) / max(target_seconds, 1.0)
            options.append(
                (
                    projected_overflow,
                    -normalized_deficit,
                    stable_hash(f"negative-choice:{name}", component_key(component)),
                    name,
                )
            )
        selected = min(options)[-1]
        assignments[selected].extend(component)
        durations[selected] += seconds
    return assignments


def ids_text(rows: Sequence[dict[str, object]]) -> str:
    source_order = {"train": 0, "validation": 1, "test": 2}
    ordered = sorted(
        rows,
        key=lambda row: (source_order[str(row["source_split"])], int(row["row_index"])),
    )
    return "".join(f"{row['utterance_id']}\n" for row in ordered)


def development_snapshot(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    allowed = {
        "utterance_id",
        "source",
        "revision",
        "config",
        "split",
        "source_split",
        "row_index",
        "transcription",
        "normalized_transcription",
        "tokens",
        "duration",
        "sample_rate",
        "channels",
        "audio_asset_url",
        "audio_reference",
        "label",
        "target_forms_present",
        "target_position",
    }
    return [
        {key: row[key] for key in sorted(allowed)}
        for row in sorted(rows, key=lambda item: str(item["utterance_id"]))
    ]


class PositiveOnceBatchSampler(BatchSampler):
    """Nine-ish balanced batches: every positive once, minimal deterministic repeat."""

    def __init__(self, labels: Sequence[int], config: SamplerConfig, seed: int) -> None:
        self.positive_indices = np.asarray([index for index, label in enumerate(labels) if label == 1], dtype=np.int64)
        self.negative_indices = np.asarray([index for index, label in enumerate(labels) if label == 0], dtype=np.int64)
        if self.positive_indices.size == 0 or self.negative_indices.size == 0:
            raise ValueError("sampler requires both classes")
        self.config = config
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.positive_indices.size / self.config.positives_per_batch)

    @staticmethod
    def _take(indices: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        pieces: list[np.ndarray] = []
        remaining = count
        while remaining:
            permutation = rng.permutation(indices)
            take = min(remaining, permutation.size)
            pieces.append(permutation[:take])
            remaining -= take
        return np.concatenate(pieces)

    def epoch_indices(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        batch_count = len(self)
        positives = self._take(
            self.positive_indices,
            batch_count * self.config.positives_per_batch,
            rng,
        )
        negatives = self._take(
            self.negative_indices,
            batch_count * self.config.negatives_per_batch,
            rng,
        )
        return positives, negatives

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        positives, negatives = self.epoch_indices()
        for batch_index in range(len(self)):
            positive_start = batch_index * self.config.positives_per_batch
            negative_start = batch_index * self.config.negatives_per_batch
            batch = np.concatenate(
                [
                    positives[positive_start : positive_start + self.config.positives_per_batch],
                    negatives[negative_start : negative_start + self.config.negatives_per_batch],
                ]
            )
            yield [int(index) for index in rng.permutation(batch)]

    def statistics(self) -> dict[str, object]:
        positives, negatives = self.epoch_indices()
        positive_counts = Counter(int(index) for index in positives)
        presentation_counts = [positive_counts[int(index)] for index in self.positive_indices]
        return {
            "epoch": self.epoch + 1,
            "total_batches": len(self),
            "unique_positives": len(positive_counts),
            "available_positives": int(self.positive_indices.size),
            "positive_presentations": int(positives.size),
            "presentations_per_positive_mean": float(np.mean(presentation_counts)),
            "presentations_per_positive_p50": float(np.quantile(presentation_counts, 0.50)),
            "presentations_per_positive_p95": float(np.quantile(presentation_counts, 0.95)),
            "unique_negatives": len(set(int(index) for index in negatives)),
            "available_negatives": int(self.negative_indices.size),
            "negative_presentations": int(negatives.size),
            "negative_coverage_fraction": len(set(int(index) for index in negatives)) / self.negative_indices.size,
        }


def deterministic_presentation_rng(seed: int, epoch: int, slot: int, utterance_id: str) -> np.random.Generator:
    digest = hashlib.sha256(
        f"kanal-augmentation-v1|{seed}|{epoch}|{slot}|{utterance_id}".encode("utf-8")
    ).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big", signed=False))


def _fit_background(background: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(background, dtype=np.float32)
    if values.size >= length:
        start = int(rng.integers(0, values.size - length + 1))
        return np.ascontiguousarray(values[start : start + length])
    offset = int(rng.integers(0, max(values.size, 1)))
    rolled = np.roll(values, -offset)
    repetitions = math.ceil(length / rolled.size)
    return np.ascontiguousarray(np.tile(rolled, repetitions)[:length])


def augment_waveform(
    foreground: WaveExample,
    foreground_waveform: np.ndarray,
    train_negatives: Sequence[WaveExample],
    background_loader: Callable[[WaveExample], np.ndarray],
    rng: np.random.Generator,
    config: AugmentationConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    draw = float(rng.random())
    clean_end = config.clean_probability
    gain_end = clean_end + config.gain_only_probability
    background_end = gain_end + config.background_only_probability
    if draw < clean_end:
        category = "clean"
        apply_gain = False
        apply_background = False
    elif draw < gain_end:
        category = "gain_only"
        apply_gain = True
        apply_background = False
    elif draw < background_end:
        category = "background_only"
        apply_gain = False
        apply_background = True
    else:
        category = "gain_and_background"
        apply_gain = True
        apply_background = True

    mixed = np.asarray(foreground_waveform, dtype=np.float32).copy()
    if mixed.ndim != 1 or mixed.size == 0 or not np.all(np.isfinite(mixed)):
        raise ValueError("foreground waveform must be finite mono audio")
    gain_db: float | None = None
    snr_db: float | None = None
    background_id: str | None = None
    if apply_gain:
        gain_db = float(rng.uniform(config.gain_db_min, config.gain_db_max))
        mixed *= np.float32(10.0 ** (gain_db / 20.0))
    if apply_background:
        candidates = [item for item in train_negatives if item.utterance_id != foreground.utterance_id]
        if not candidates:
            raise RuntimeError("no different TRAIN-negative background is available")
        background = candidates[int(rng.integers(0, len(candidates)))]
        background_id = background.utterance_id
        fitted = _fit_background(background_loader(background), mixed.size, rng)
        foreground_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
        background_rms = float(np.sqrt(np.mean(np.square(fitted, dtype=np.float64))))
        if foreground_rms <= config.rms_epsilon or background_rms <= config.rms_epsilon:
            apply_background = False
            category = "gain_only" if apply_gain else "clean_zero_energy_fallback"
            background_id = None
        else:
            snr_db = float(rng.uniform(config.snr_db_min, config.snr_db_max))
            background_scale = foreground_rms / (background_rms * 10.0 ** (snr_db / 20.0))
            mixed += fitted * np.float32(background_scale)
    peak = float(np.max(np.abs(mixed)))
    peak_rescaled = False
    if peak > config.peak_limit:
        mixed *= np.float32(config.peak_limit / peak)
        peak_rescaled = True
    if not np.all(np.isfinite(mixed)):
        raise RuntimeError("augmentation produced NaN/Inf")
    return np.ascontiguousarray(mixed), {
        "category": category,
        "gain_db": gain_db,
        "snr_db": snr_db,
        "background_utterance_id": background_id,
        "peak_rescaled": peak_rescaled,
    }


def collate_features(examples: Sequence[WaveExample], features: Sequence[np.ndarray]) -> dict[str, object]:
    if not examples or len(examples) != len(features):
        raise ValueError("feature batch is empty or mismatched")
    lengths = torch.tensor([feature.shape[0] for feature in features], dtype=torch.long)
    maximum = int(lengths.max().item())
    inputs = torch.zeros((len(features), 40, maximum), dtype=torch.float32)
    for index, feature in enumerate(features):
        values = np.asarray(feature, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 40 or not np.all(np.isfinite(values)):
            raise ValueError("batch feature must be finite [T, 40]")
        inputs[index, :, : values.shape[0]] = torch.from_numpy(values.T)
    return {
        "inputs": inputs,
        "input_lengths": lengths,
        "labels": torch.tensor([example.label for example in examples], dtype=torch.float32),
        "durations_seconds": torch.tensor([example.duration_seconds for example in examples], dtype=torch.float64),
        "utterance_ids": [example.utterance_id for example in examples],
    }


def pool_topk(temporal_logits: torch.Tensor, valid_lengths: torch.Tensor, top_k: int = 3) -> torch.Tensor:
    if temporal_logits.ndim != 3 or temporal_logits.shape[1] != 1 or top_k != 3:
        raise ValueError("expected [B,1,T] logits and frozen top_k=3")
    logits = temporal_logits[:, 0, :]
    positions = torch.arange(logits.shape[1], device=logits.device)[None, :]
    mask = positions < valid_lengths[:, None]
    masked = logits.masked_fill(~mask, -torch.inf)
    selected_k = min(top_k, logits.shape[1])
    values = torch.topk(masked, k=selected_k, dim=1).values
    counts = torch.minimum(valid_lengths, torch.full_like(valid_lengths, selected_k))
    rank_mask = torch.arange(selected_k, device=logits.device)[None, :] < counts[:, None]
    return values.masked_fill(~rank_mask, 0.0).sum(dim=1) / counts.to(logits.dtype)


def validation_clip_metrics(
    model: torch.nn.Module,
    batches: Iterable[dict[str, object]],
    device: torch.device,
) -> dict[str, object]:
    labels: list[int] = []
    pooled_scores: list[float] = []
    max_frame_scores: list[float] = []
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in batches:
            inputs = batch["inputs"].to(device)
            label_tensor = batch["labels"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            temporal_logits = model(inputs)
            valid_lengths = model.output_lengths(input_lengths)
            pooled = pool_topk(temporal_logits, valid_lengths)
            per_example_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pooled, label_tensor, reduction="none"
            )
            for index, valid_length in enumerate(valid_lengths.tolist()):
                labels.append(int(label_tensor[index].item()))
                pooled_scores.append(float(pooled[index].item()))
                max_frame_scores.append(float(temporal_logits[index, 0, :valid_length].max().item()))
                losses.append(float(per_example_loss[index].item()))
    label_array = np.asarray(labels, dtype=np.int64)
    loss_array = np.asarray(losses, dtype=np.float64)
    return {
        "count": len(labels),
        "positive_count": int(label_array.sum()),
        "negative_count": int(label_array.size - label_array.sum()),
        "loss": float(loss_array.mean()),
        "balanced_loss": 0.5 * (
            float(loss_array[label_array == 1].mean()) + float(loss_array[label_array == 0].mean())
        ),
        "clip_roc_auc": binary_roc_auc(labels, pooled_scores),
        "clip_average_precision": binary_average_precision(labels, pooled_scores),
        "max_frame_roc_auc": binary_roc_auc(labels, max_frame_scores),
        "labels": labels,
        "pooled_logits": pooled_scores,
        "max_frame_logits": max_frame_scores,
    }


def mean_sample_std(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("summary requires values")
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def select_threshold_for_fa_budget(
    records: Sequence[InferenceRecord],
    budget_fa_per_hour: float,
    postprocess: PostprocessConfig,
) -> tuple[float, dict[str, object]]:
    negatives = [record for record in records if record.label == 0]
    if not negatives or budget_fa_per_hour < 0:
        raise ValueError("FA-budget selection requires validation negatives and non-negative budget")
    negative_hours = sum(record.duration_seconds for record in negatives) / 3600.0
    maximum_events = int(math.floor(budget_fa_per_hour * negative_hours + 1e-12))
    score_values = np.unique(
        np.concatenate([record.smoothed_probabilities.astype(np.float64) for record in negatives])
    )
    thresholds = np.nextafter(score_values, np.float64(math.inf))

    def false_activations(threshold: float) -> int:
        return sum(
            len(event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames))
            for record in negatives
        )

    low = 0
    high = len(thresholds) - 1
    while low < high:
        midpoint = (low + high) // 2
        if false_activations(float(thresholds[midpoint])) <= maximum_events:
            high = midpoint
        else:
            low = midpoint + 1
    threshold = float(thresholds[low])
    metrics = event_metrics(records, threshold, postprocess)
    if int(metrics["false_activations"]) > maximum_events:
        raise RuntimeError("selected threshold violates the predeclared FA budget")
    metrics["requested_fa_budget_per_hour"] = budget_fa_per_hour
    metrics["maximum_allowed_events"] = maximum_events
    metrics["selection_rule"] = "lowest threshold with observed validation FA events <= floor(budget*T_hours)"
    return threshold, metrics


def compact_det_curve(
    records: Sequence[InferenceRecord],
    postprocess: PostprocessConfig,
    budgets: Sequence[float],
) -> list[dict[str, object]]:
    points: dict[tuple[int, int], dict[str, object]] = {}
    for budget in sorted(set(float(value) for value in budgets)):
        _, metrics = select_threshold_for_fa_budget(records, budget, postprocess)
        key = (int(metrics["false_activations"]), int(metrics["false_rejects"]))
        points[key] = metrics
    return sorted(
        points.values(),
        key=lambda item: (float(item["fa_per_hour"]), -float(item["frr"])),
    )


def position_frr(
    records: Sequence[InferenceRecord],
    metadata: dict[str, dict[str, object]],
    threshold: float,
    postprocess: PostprocessConfig,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for position in ("first", "middle", "last"):
        selected = [
            record
            for record in records
            if record.label == 1 and str(metadata[record.utterance_id]["target_position"]) == position
        ]
        if not selected:
            result[position] = {"count": 0, "false_rejects": 0, "frr": None, "wilson_95": None}
            continue
        rejects = sum(
            not event_indices(record.smoothed_probabilities, threshold, postprocess.refractory_frames)
            for record in selected
        )
        from .evaluation import wilson_interval

        result[position] = {
            "count": len(selected),
            "false_rejects": rejects,
            "frr": rejects / len(selected),
            "wilson_95": list(wilson_interval(rejects, len(selected))),
        }
    return result


def validate_protocol_hashes(
    root: Path,
    protocol: dict[str, object],
    allowed_relatives: set[str] | None = None,
) -> None:
    expected = protocol.get("frozen_input_sha256")
    if not isinstance(expected, dict):
        raise RuntimeError("protocol has no frozen_input_sha256 map")
    for relative, expected_hash in expected.items():
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise RuntimeError("invalid protocol hash entry")
        if allowed_relatives is not None and relative not in allowed_relatives:
            continue
        actual = sha256_file(root / relative)
        if actual != expected_hash:
            raise RuntimeError(f"frozen protocol input changed: {relative}: {actual} != {expected_hash}")


def compute_frontend_stats(
    rows: Sequence[dict[str, object]],
    waveform_loader: Callable[[dict[str, object]], np.ndarray],
    train_snapshot_hash: str,
) -> FrontendStats:
    config = FrontendConfig()
    frontend = LogMelFrontend(config)
    total_frames = 0
    sum_values = np.zeros(config.n_mels, dtype=np.float64)
    sum_squares = np.zeros(config.n_mels, dtype=np.float64)
    for row in rows:
        features = frontend(waveform_loader(row), 16_000, normalize=False)
        total_frames += features.shape[0]
        sum_values += features.sum(axis=0, dtype=np.float64)
        sum_squares += np.square(features, dtype=np.float64).sum(axis=0, dtype=np.float64)
    mean = sum_values / total_frames
    variance = np.maximum(sum_squares / total_frames - np.square(mean), 0.0)
    std = np.sqrt(variance)
    return FrontendStats(
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        frame_count=total_frames,
        config_sha256=config.sha256(),
        train_manifest_sha256=train_snapshot_hash,
    )


def runtime_versions() -> dict[str, object]:
    return {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_threads": torch.get_num_threads(),
    }
