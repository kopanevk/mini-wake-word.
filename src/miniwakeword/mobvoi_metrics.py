"""Dual DEV metrics for ``mobvoi-rf-controlled-v1``.

Canonical Mobvoi/Kaldi semantics assigns at most one false positive to a
negative utterance.  The project metric is intentionally separate and applies
the existing causal smoothing/refractory event detector, which can emit more
than one false activation per utterance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np

from .evaluation import (
    InferenceRecord,
    PostprocessConfig,
    binary_roc_auc,
    event_indices,
    event_metrics,
    poisson_exact_rate_interval,
    temporal_logits_to_smoothed_probabilities,
    wilson_interval,
)
from .mobvoi_rf_controlled import DET_FA_PER_HOUR


@dataclass(frozen=True)
class MobvoiInferenceRecord:
    utterance_id: str
    label: int
    keyword_id: int
    duration_seconds: float
    pooled_logit: float
    temporal_logits: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.temporal_logits, dtype=np.float32)
        if not self.utterance_id or self.label not in (0, 1):
            raise ValueError("invalid utterance ID or binary label")
        if (self.label == 1 and self.keyword_id not in (0, 1)) or (
            self.label == 0 and self.keyword_id != -1
        ):
            raise ValueError("keyword_id disagrees with binary label")
        if (
            not math.isfinite(self.duration_seconds)
            or self.duration_seconds <= 0
            or not math.isfinite(self.pooled_logit)
            or values.ndim != 1
            or values.size == 0
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("invalid Mobvoi inference values")
        object.__setattr__(self, "temporal_logits", np.ascontiguousarray(values))

    @property
    def max_frame_logit(self) -> float:
        return float(np.max(self.temporal_logits))

    @property
    def max_frame_probability(self) -> float:
        value = self.max_frame_logit
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exponent = math.exp(value)
        return exponent / (1.0 + exponent)

    def as_project_record(self, postprocess: PostprocessConfig) -> InferenceRecord:
        return InferenceRecord(
            utterance_id=self.utterance_id,
            label=self.label,
            duration_seconds=self.duration_seconds,
            pooled_logit=self.pooled_logit,
            temporal_logits=self.temporal_logits,
            smoothed_probabilities=temporal_logits_to_smoothed_probabilities(
                self.temporal_logits, postprocess
            ),
        )


def _validate_records(records: Sequence[MobvoiInferenceRecord]) -> None:
    if not records:
        raise ValueError("metrics require records")
    ids = [record.utterance_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("inference utterance IDs must be unique")
    if not any(record.label == 1 for record in records):
        raise ValueError("metrics require positives")
    if not any(record.label == 0 for record in records):
        raise ValueError("metrics require negatives")


def negative_hours(records: Sequence[MobvoiInferenceRecord]) -> float:
    hours = sum(record.duration_seconds for record in records if record.label == 0) / 3_600.0
    if hours <= 0:
        raise ValueError("metrics require non-zero negative exposure")
    return hours


def canonical_mobvoi_metrics(
    records: Sequence[MobvoiInferenceRecord],
    threshold: float,
) -> dict[str, object]:
    """Reproduce the official one-binary-decision-per-utterance FP semantics."""
    _validate_records(records)
    if not math.isfinite(threshold):
        raise ValueError("canonical threshold must be finite")
    positives = [record for record in records if record.label == 1]
    negatives = [record for record in records if record.label == 0]
    false_rejects = sum(record.max_frame_probability < threshold for record in positives)
    false_positives = sum(record.max_frame_probability >= threshold for record in negatives)
    hours = negative_hours(records)
    frr_interval = wilson_interval(false_rejects, len(positives))
    fa_interval = poisson_exact_rate_interval(false_positives, hours)
    return {
        "semantics": "canonical Mobvoi/Kaldi: maximum one FP per negative utterance",
        "threshold": threshold,
        "positive_utterances": len(positives),
        "negative_utterances": len(negatives),
        "false_rejects": false_rejects,
        "false_positives": false_positives,
        "frr": false_rejects / len(positives),
        "frr_wilson_95": list(frr_interval),
        "negative_hours": hours,
        "fa_per_hour": false_positives / hours,
        "fa_per_hour_poisson_exact_95": list(fa_interval),
        "segmented_metric_label": "SEGMENTED-UTTERANCE SURROGATE",
    }


def select_canonical_threshold(
    records: Sequence[MobvoiInferenceRecord],
    budget_fa_per_hour: float,
) -> tuple[float, dict[str, object]]:
    _validate_records(records)
    if not math.isfinite(budget_fa_per_hour) or budget_fa_per_hour < 0:
        raise ValueError("FA/hour budget must be finite and non-negative")
    negatives = [record for record in records if record.label == 0]
    hours = negative_hours(records)
    maximum_false_positives = int(math.floor(budget_fa_per_hour * hours + 1e-12))
    negative_scores = np.unique(
        np.asarray([record.max_frame_probability for record in negatives], dtype=np.float64)
    )
    thresholds = np.nextafter(negative_scores, np.float64(math.inf))

    def false_positives(candidate: float) -> int:
        return sum(record.max_frame_probability >= candidate for record in negatives)

    low = 0
    high = len(thresholds) - 1
    while low < high:
        midpoint = (low + high) // 2
        if false_positives(float(thresholds[midpoint])) <= maximum_false_positives:
            high = midpoint
        else:
            low = midpoint + 1
    threshold = float(thresholds[low])
    metrics = canonical_mobvoi_metrics(records, threshold)
    if int(metrics["false_positives"]) > maximum_false_positives:
        raise RuntimeError("canonical threshold violates the integer FP budget")
    metrics["requested_fa_budget_per_hour"] = budget_fa_per_hour
    metrics["maximum_allowed_false_positives"] = maximum_false_positives
    metrics["selection_rule"] = (
        "lowest threshold immediately above a negative utterance maximum with "
        "observed FP <= floor(budget*T_neg_hours)"
    )
    return threshold, metrics


def canonical_det(
    records: Sequence[MobvoiInferenceRecord],
    budgets: Sequence[float] = DET_FA_PER_HOUR,
) -> list[dict[str, object]]:
    return [select_canonical_threshold(records, float(budget))[1] for budget in budgets]


def max_frame_roc_auc(records: Sequence[MobvoiInferenceRecord]) -> float:
    _validate_records(records)
    return binary_roc_auc(
        [record.label for record in records],
        [record.max_frame_logit for record in records],
    )


def project_records(
    records: Sequence[MobvoiInferenceRecord],
    postprocess: PostprocessConfig | None = None,
) -> list[InferenceRecord]:
    selected = postprocess or PostprocessConfig()
    return [record.as_project_record(selected) for record in records]


def select_project_threshold(
    records: Sequence[MobvoiInferenceRecord],
    budget_fa_per_hour: float,
    postprocess: PostprocessConfig | None = None,
) -> tuple[float, dict[str, object]]:
    selected = postprocess or PostprocessConfig()
    converted = project_records(records, selected)
    negatives = [record for record in converted if record.label == 0]
    hours = sum(record.duration_seconds for record in negatives) / 3_600.0
    maximum_events = int(math.floor(budget_fa_per_hour * hours + 1e-12))
    score_values = np.unique(
        np.concatenate(
            [record.smoothed_probabilities.astype(np.float64) for record in negatives]
        )
    )
    thresholds = np.nextafter(score_values, np.float64(math.inf))

    def false_activations(candidate: float) -> int:
        return sum(
            len(event_indices(record.smoothed_probabilities, candidate, selected.refractory_frames))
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
    metrics = event_metrics(converted, threshold, selected)
    if int(metrics["false_activations"]) > maximum_events:
        raise RuntimeError("project threshold violates the integer event budget")
    metrics.update(
        {
            "semantics": "project causal smoothing=5/refractory=50; multiple events allowed",
            "requested_fa_budget_per_hour": budget_fa_per_hour,
            "maximum_allowed_events": maximum_events,
            "selection_rule": (
                "lowest threshold with observed DEV events <= floor(budget*T_neg_hours)"
            ),
            "segmented_metric_label": "SEGMENTED-UTTERANCE SURROGATE",
        }
    )
    return threshold, metrics


def project_det(
    records: Sequence[MobvoiInferenceRecord],
    postprocess: PostprocessConfig | None = None,
    budgets: Sequence[float] = DET_FA_PER_HOUR,
) -> list[dict[str, object]]:
    selected = postprocess or PostprocessConfig()
    return [
        select_project_threshold(records, float(budget), selected)[1]
        for budget in budgets
    ]


def frr_slice(
    records: Sequence[MobvoiInferenceRecord],
    threshold: float,
    metadata: Mapping[str, Mapping[str, object]],
    field: str,
) -> dict[str, object]:
    positives = [record for record in records if record.label == 1]
    grouped: dict[str, list[MobvoiInferenceRecord]] = {}
    for record in positives:
        if record.utterance_id not in metadata:
            raise KeyError(f"missing slice metadata for {record.utterance_id}")
        value = str(metadata[record.utterance_id][field])
        grouped.setdefault(value, []).append(record)
    output: dict[str, object] = {}
    for value, selected in sorted(grouped.items()):
        rejects = sum(record.max_frame_probability < threshold for record in selected)
        output[value] = {
            "count": len(selected),
            "false_rejects": rejects,
            "frr": rejects / len(selected),
            "frr_wilson_95": list(wilson_interval(rejects, len(selected))),
        }
    return output


def canonical_trigger_timing(
    records: Sequence[MobvoiInferenceRecord],
    threshold: float,
) -> dict[str, object]:
    trigger_seconds: list[float] = []
    peak_seconds: list[float] = []
    trigger_to_clip_end_seconds: list[float] = []
    peak_to_clip_end_seconds: list[float] = []
    detected = 0
    for record in records:
        if record.label != 1:
            continue
        logits = record.temporal_logits.astype(np.float64)
        probabilities = np.empty_like(logits)
        nonnegative = logits >= 0
        probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
        exponent = np.exp(logits[~nonnegative])
        probabilities[~nonnegative] = exponent / (1.0 + exponent)
        peak_index = int(np.argmax(probabilities))
        peak_time = 0.025 + peak_index * 0.020
        peak_seconds.append(peak_time)
        peak_to_clip_end_seconds.append(record.duration_seconds - peak_time)
        indices = np.flatnonzero(probabilities >= threshold)
        if indices.size:
            detected += 1
            trigger_time = 0.025 + int(indices[0]) * 0.020
            trigger_seconds.append(trigger_time)
            trigger_to_clip_end_seconds.append(record.duration_seconds - trigger_time)

    def summary(values: Sequence[float]) -> dict[str, float | int] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        return {
            "count": int(array.size),
            "p10": float(np.quantile(array, 0.10)),
            "p50": float(np.quantile(array, 0.50)),
            "p90": float(np.quantile(array, 0.90)),
        }

    positive_count = sum(record.label == 1 for record in records)
    return {
        "timestamp_alignment": (
            "output k is timestamped at the right edge of frontend frame 2k: 25ms + 20ms*k"
        ),
        "positive_count": positive_count,
        "detected_count": detected,
        "trigger_seconds_from_clip_start": summary(trigger_seconds),
        "peak_seconds_from_clip_start": summary(peak_seconds),
        "trigger_seconds_before_clip_end": summary(trigger_to_clip_end_seconds),
        "peak_seconds_before_clip_end": summary(peak_to_clip_end_seconds),
        "limitation": "clip-relative timing; SLR87 provides no phrase-end alignment",
    }
