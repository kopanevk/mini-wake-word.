"""Frozen helpers for the single post-hoc ``канал`` hard-negative experiment.

This module operates only on the already frozen development TRAIN and
VALIDATION snapshots.  It intentionally has no path or filename constant for
the sealed TEST, final-FA, or phonetic-confusable manifests.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
import statistics

import numpy as np
from torch.utils.data import BatchSampler

from .kanal_controlled import TARGET_FORM_SET, token_is_confusable


EXPERIMENT = "kanal-hard-negative-mining-v1"
HARD_FRACTION = 0.10
RANDOM_NEGATIVES_PER_BATCH = 16
HARD_NEGATIVES_PER_BATCH = 16
SUCCESS_IMPROVEMENT_PP = 15.0
STRONG_SUCCESS_MAX_FRR = 0.50
MATERIAL_REGRESSION_PP = 5.0


@dataclass(frozen=True)
class NegativeAudit:
    status: str
    category: str
    reason: str
    eligible: bool


def audit_negative_row(row: Mapping[str, object]) -> NegativeAudit:
    """Transcript/metadata-only audit without changing the frozen target.

    Compounds such as ``телеканал`` deliberately remain eligible negatives.
    The audit excludes only rows that violate the frozen label definition or
    whose transcript metadata are internally unusable.
    """

    tokens = tuple(str(token) for token in row.get("tokens", ()))
    normalized = str(row.get("normalized_transcription", "")).strip()
    transcription = str(row.get("transcription", "")).strip()
    if int(row.get("label", -1)) != 0:
        return NegativeAudit("LABEL_SUSPECT", "LABEL_MISMATCH", "row is not labelled negative", False)
    present = sorted(set(tokens) & TARGET_FORM_SET)
    if present:
        return NegativeAudit(
            "LABEL_SUSPECT",
            "FROZEN_TARGET_FORM_PRESENT",
            "standalone frozen target form present: " + ",".join(present),
            False,
        )
    if not transcription or not normalized or not tokens:
        return NegativeAudit("LABEL_SUSPECT", "MISSING_TRANSCRIPT", "empty transcript metadata", False)
    if normalized.split() != list(tokens):
        return NegativeAudit(
            "LABEL_SUSPECT",
            "TRANSCRIPT_TOKEN_MISMATCH",
            "normalized transcript and stored tokens disagree",
            False,
        )
    if str(row.get("source_split", row.get("split", ""))) == "test":
        return NegativeAudit("LABEL_SUSPECT", "SEALED_SOURCE", "upstream TEST row in TRAIN", False)
    try:
        duration = float(row.get("duration", 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        return NegativeAudit("LABEL_SUSPECT", "INVALID_DURATION", "invalid duration metadata", False)

    telekanal = sorted({token for token in tokens if token.startswith("телеканал")})
    if telekanal:
        return NegativeAudit(
            "AUDIT_OK",
            "FROZEN_NON_TARGET_TELEKANAL_COMPOUND",
            "eligible frozen negative compound: " + ",".join(telekanal),
            True,
        )
    kanal_strings = sorted({token for token in tokens if "канал" in token})
    if kanal_strings:
        return NegativeAudit(
            "AUDIT_OK",
            "OTHER_NON_TARGET_KANAL_STRING",
            "eligible non-target lexical item: " + ",".join(kanal_strings),
            True,
        )
    confusable = sorted({token for token in tokens if token_is_confusable(token)})
    if confusable:
        return NegativeAudit(
            "AUDIT_OK",
            "APPROXIMATE_CONFUSABLE",
            "eligible approximate confusable: " + ",".join(confusable),
            True,
        )
    return NegativeAudit("AUDIT_OK", "ORDINARY_NEGATIVE", "no transcript-only label concern", True)


def aggregate_rank_hardness(
    scores_by_seed: Mapping[int, Mapping[str, float]],
) -> list[dict[str, object]]:
    """Aggregate per-seed raw-logit rankings without calibration assumptions."""

    if len(scores_by_seed) != 3:
        raise ValueError("hardness aggregation requires exactly three CLEAN seeds")
    seed_ids = [set(scores) for scores in scores_by_seed.values()]
    if not seed_ids or any(ids != seed_ids[0] for ids in seed_ids[1:]):
        raise ValueError("all seeds must score the identical TRAIN-negative IDs")
    utterance_ids = seed_ids[0]
    if len(utterance_ids) < 2:
        raise ValueError("hardness aggregation requires at least two negatives")
    ranks: dict[int, dict[str, tuple[int, float]]] = {}
    for seed, mapping in sorted(scores_by_seed.items()):
        if any(not math.isfinite(float(value)) for value in mapping.values()):
            raise ValueError("non-finite mining score")
        ordered = sorted(mapping, key=lambda utterance_id: (-float(mapping[utterance_id]), utterance_id))
        denominator = len(ordered) - 1
        ranks[seed] = {
            utterance_id: (rank, 1.0 - (rank - 1) / denominator)
            for rank, utterance_id in enumerate(ordered, 1)
        }
    result: list[dict[str, object]] = []
    for utterance_id in utterance_ids:
        per_seed = {
            str(seed): {
                "max_temporal_logit": float(scores_by_seed[seed][utterance_id]),
                "descending_rank": ranks[seed][utterance_id][0],
                "rank_percentile": ranks[seed][utterance_id][1],
            }
            for seed in sorted(scores_by_seed)
        }
        result.append(
            {
                "utterance_id": utterance_id,
                "aggregate_rank_hardness": statistics.mean(
                    float(values["rank_percentile"]) for values in per_seed.values()
                ),
                "mean_max_temporal_logit": statistics.mean(
                    float(values["max_temporal_logit"]) for values in per_seed.values()
                ),
                "per_seed": per_seed,
            }
        )
    result.sort(
        key=lambda row: (
            -float(row["aggregate_rank_hardness"]),
            -float(row["mean_max_temporal_logit"]),
            str(row["utterance_id"]),
        )
    )
    for rank, row in enumerate(result, 1):
        row["aggregate_descending_rank"] = rank
    return result


class HardNegativeBatchSampler(BatchSampler):
    """Original positive schedule plus exact 16 random/16 hard source slots."""

    def __init__(
        self,
        labels: Sequence[int],
        utterance_ids: Sequence[str],
        hard_utterance_ids: Sequence[str],
        seed: int,
    ) -> None:
        if len(labels) != len(utterance_ids):
            raise ValueError("labels/IDs length mismatch")
        self.positive_indices = np.asarray([index for index, label in enumerate(labels) if label == 1], dtype=np.int64)
        self.negative_indices = np.asarray([index for index, label in enumerate(labels) if label == 0], dtype=np.int64)
        index_by_id = {utterance_id: index for index, utterance_id in enumerate(utterance_ids)}
        if len(index_by_id) != len(utterance_ids):
            raise ValueError("duplicate utterance IDs")
        hard_set = set(hard_utterance_ids)
        if len(hard_set) != len(hard_utterance_ids) or not hard_set:
            raise ValueError("hard pool is empty or duplicated")
        missing = hard_set - set(index_by_id)
        if missing:
            raise ValueError(f"hard IDs missing from TRAIN: {sorted(missing)[:3]}")
        if any(labels[index_by_id[utterance_id]] != 0 for utterance_id in hard_set):
            raise ValueError("hard pool contains a positive")
        self.hard_indices = np.asarray(
            [index_by_id[utterance_id] for utterance_id in sorted(hard_set)], dtype=np.int64
        )
        if not self.positive_indices.size or not self.negative_indices.size:
            raise ValueError("sampler requires both labels")
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.positive_indices.size / 32)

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

    def epoch_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        batches = len(self)
        positives = self._take(self.positive_indices, batches * 32, rng)
        random_negatives = self._take(self.negative_indices, batches * RANDOM_NEGATIVES_PER_BATCH, rng)
        hard_negatives = self._take(self.hard_indices, batches * HARD_NEGATIVES_PER_BATCH, rng)
        return positives, random_negatives, hard_negatives

    def __iter__(self) -> Iterator[list[int]]:
        permutation_rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        positives, random_negatives, hard_negatives = self.epoch_indices()
        for batch_index in range(len(self)):
            p = batch_index * 32
            r = batch_index * RANDOM_NEGATIVES_PER_BATCH
            h = batch_index * HARD_NEGATIVES_PER_BATCH
            batch = np.concatenate(
                [
                    positives[p : p + 32],
                    random_negatives[r : r + RANDOM_NEGATIVES_PER_BATCH],
                    hard_negatives[h : h + HARD_NEGATIVES_PER_BATCH],
                ]
            )
            yield [int(index) for index in permutation_rng.permutation(batch)]

    def statistics(self) -> dict[str, object]:
        positives, random_negatives, hard_negatives = self.epoch_indices()
        positive_counts = Counter(int(index) for index in positives)
        presentations = [positive_counts[int(index)] for index in self.positive_indices]
        combined = np.concatenate([random_negatives, hard_negatives])
        return {
            "epoch": self.epoch + 1,
            "total_batches": len(self),
            "positive_presentations": int(positives.size),
            "unique_positives": len(positive_counts),
            "available_positives": int(self.positive_indices.size),
            "presentations_per_positive_mean": float(np.mean(presentations)),
            "presentations_per_positive_p50": float(np.quantile(presentations, 0.50)),
            "presentations_per_positive_p95": float(np.quantile(presentations, 0.95)),
            "negative_presentations": int(combined.size),
            "random_source_slots": int(random_negatives.size),
            "hard_source_slots": int(hard_negatives.size),
            "random_source_slots_per_batch": RANDOM_NEGATIVES_PER_BATCH,
            "hard_source_slots_per_batch": HARD_NEGATIVES_PER_BATCH,
            "unique_random_source_negatives": len(set(int(index) for index in random_negatives)),
            "unique_hard_source_negatives": len(set(int(index) for index in hard_negatives)),
            "unique_negative_utterances": len(set(int(index) for index in combined)),
            "available_negatives": int(self.negative_indices.size),
            "available_hard_negatives": int(self.hard_indices.size),
        }


def distribution_summary(values: Sequence[float], probabilities: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("distribution requires finite one-dimensional values")
    return {
        f"p{probability * 100:g}": float(np.quantile(array, probability, method="linear"))
        for probability in probabilities
    } | {"mean": float(array.mean()), "maximum": float(array.max()), "count": int(array.size)}


def select_verdict(baseline_frr: Sequence[float], hard_frr: Sequence[float]) -> dict[str, object]:
    if len(baseline_frr) != 3 or len(hard_frr) != 3:
        raise ValueError("verdict requires three paired seeds")
    paired = [100.0 * (baseline - hard) for baseline, hard in zip(baseline_frr, hard_frr)]
    mean_improvement = statistics.mean(paired)
    direction_count = sum(value > 0.0 for value in paired)
    mean_hard = statistics.mean(hard_frr)
    if mean_hard <= STRONG_SUCCESS_MAX_FRR:
        verdict = "STRONG_SUCCESS"
    elif mean_improvement >= SUCCESS_IMPROVEMENT_PP and direction_count >= 2:
        verdict = "HARD_NEGATIVE_SUCCESS"
    elif mean_improvement > 0.0:
        verdict = "PARTIAL_GAIN"
    elif mean_improvement <= -MATERIAL_REGRESSION_PP:
        verdict = "REGRESSION"
    else:
        verdict = "NO_GAIN"
    return {
        "verdict": verdict,
        "baseline_mean_frr": statistics.mean(baseline_frr),
        "hard_mean_frr": mean_hard,
        "paired_improvement_percentage_points": paired,
        "mean_improvement_percentage_points": mean_improvement,
        "improvement_direction_seed_count": direction_count,
        "rules": {
            "STRONG_SUCCESS": "mean hard FRR <= 50%",
            "HARD_NEGATIVE_SUCCESS": "mean FRR improvement >=15 pp and direction holds in >=2/3 seeds",
            "PARTIAL_GAIN": "mean improvement >0 but strong/success rule not met",
            "REGRESSION": "mean FRR worsens by >=5 pp",
            "NO_GAIN": "remaining non-improving result",
        },
    }
