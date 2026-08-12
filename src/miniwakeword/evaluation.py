"""Validation-only inference, event postprocessing, intervals, and efficiency metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import statistics
import time
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class PostprocessConfig:
    smoothing_frames: int = 5
    refractory_frames: int = 50
    output_rate_hz: float = 50.0

    def __post_init__(self) -> None:
        if self.smoothing_frames != 5:
            raise ValueError("Phase 1C smoothing is frozen at five output frames")
        if self.refractory_frames != 50:
            raise ValueError("Phase 1C refractory period is frozen at 50 output frames")
        if self.output_rate_hz != 50.0:
            raise ValueError("Phase 1C output rate is frozen at 50 Hz")

    @property
    def smoothing_ms(self) -> float:
        return 1_000.0 * self.smoothing_frames / self.output_rate_hz

    @property
    def refractory_seconds(self) -> float:
        return self.refractory_frames / self.output_rate_hz

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class InferenceRecord:
    utterance_id: str
    label: int
    duration_seconds: float
    pooled_logit: float
    temporal_logits: np.ndarray
    smoothed_probabilities: np.ndarray

    def __post_init__(self) -> None:
        logits = np.asarray(self.temporal_logits, dtype=np.float32)
        smoothed = np.asarray(self.smoothed_probabilities, dtype=np.float32)
        if self.label not in (0, 1):
            raise ValueError("label must be zero or one")
        if self.duration_seconds <= 0 or logits.ndim != 1 or logits.size == 0:
            raise ValueError("record duration/logits are invalid")
        if logits.shape != smoothed.shape:
            raise ValueError("temporal logits and smoothed probabilities must have matching shapes")
        if not np.all(np.isfinite(logits)) or not np.all(np.isfinite(smoothed)):
            raise ValueError("inference record contains NaN/Inf")
        object.__setattr__(self, "temporal_logits", logits)
        object.__setattr__(self, "smoothed_probabilities", smoothed)


def masked_length_normalized_smooth_max(
    temporal_logits: torch.Tensor,
    valid_lengths: torch.Tensor,
    tau: float = 0.5,
) -> torch.Tensor:
    """Length-normalized smooth maximum over valid temporal positions."""
    if temporal_logits.ndim != 3 or temporal_logits.shape[1] != 1:
        raise ValueError("temporal_logits must have shape [B, 1, T]")
    if valid_lengths.ndim != 1 or valid_lengths.shape[0] != temporal_logits.shape[0]:
        raise ValueError("valid_lengths must have shape [B]")
    if tau <= 0 or torch.any(valid_lengths <= 0) or torch.any(valid_lengths > temporal_logits.shape[-1]):
        raise ValueError("tau/valid lengths are invalid")
    logits = temporal_logits[:, 0, :]
    positions = torch.arange(logits.shape[1], device=logits.device)[None, :]
    mask = positions < valid_lengths[:, None]
    scaled = (logits / tau).masked_fill(~mask, -torch.inf)
    pooled = tau * (torch.logsumexp(scaled, dim=1) - torch.log(valid_lengths.to(logits.dtype)))
    return pooled


def causal_moving_average(values: np.ndarray, window_frames: int) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or window_frames <= 0:
        raise ValueError("expected non-empty one-dimensional values and a positive window")
    cumulative = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(samples, dtype=np.float64)])
    indices = np.arange(samples.size)
    starts = np.maximum(indices + 1 - window_frames, 0)
    totals = cumulative[indices + 1] - cumulative[starts]
    counts = indices + 1 - starts
    return np.asarray(totals / counts, dtype=np.float32)


def temporal_logits_to_smoothed_probabilities(
    temporal_logits: np.ndarray,
    config: PostprocessConfig | None = None,
) -> np.ndarray:
    selected = config or PostprocessConfig()
    logits = np.asarray(temporal_logits, dtype=np.float64)
    probabilities = np.empty_like(logits)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponent = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponent / (1.0 + exponent)
    return causal_moving_average(probabilities, selected.smoothing_frames)


def event_indices(
    smoothed_probabilities: np.ndarray,
    threshold: float,
    refractory_frames: int,
) -> list[int]:
    scores = np.asarray(smoothed_probabilities)
    if scores.ndim != 1 or refractory_frames <= 0 or not math.isfinite(threshold):
        raise ValueError("invalid event postprocessing input")
    events: list[int] = []
    next_allowed = 0
    for index, score in enumerate(scores):
        if index >= next_allowed and float(score) >= threshold:
            events.append(index)
            next_allowed = index + refractory_frames
    return events


def infer_records(
    model: torch.nn.Module,
    data_loader: Iterable[dict[str, object]],
    *,
    tau: float,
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
            pooled_logits = masked_length_normalized_smooth_max(temporal_logits, valid_lengths, tau)
            if not torch.isfinite(temporal_logits).all() or not torch.isfinite(pooled_logits).all():
                raise RuntimeError("model inference produced NaN/Inf")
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
                        smoothed_probabilities=temporal_logits_to_smoothed_probabilities(logits, postprocess),
                    )
                )
    return records


def select_zero_validation_fa_threshold(records: Iterable[InferenceRecord]) -> float:
    negative_scores = [record.smoothed_probabilities for record in records if record.label == 0]
    if not negative_scores:
        raise ValueError("threshold selection requires validation negatives")
    maximum = max(float(np.max(scores)) for scores in negative_scores)
    threshold = float(np.nextafter(np.float64(maximum), np.float64(math.inf)))
    if threshold > 1.0:
        raise RuntimeError("cannot choose a probability threshold above one")
    return threshold


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if not 0 <= successes <= trials or trials <= 0 or confidence != 0.95:
        raise ValueError("Wilson implementation expects valid counts and 95% confidence")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half_width = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _regularized_gamma_p(shape: float, value: float) -> float:
    if shape <= 0 or value < 0:
        raise ValueError("regularized gamma domain error")
    if value == 0:
        return 0.0
    logarithmic_prefactor = -value + shape * math.log(value) - math.lgamma(shape)
    if value < shape + 1.0:
        term = 1.0 / shape
        total = term
        advanced_shape = shape
        for _ in range(1, 10_001):
            advanced_shape += 1.0
            term *= value / advanced_shape
            total += term
            if abs(term) <= abs(total) * 1e-14:
                return min(1.0, total * math.exp(logarithmic_prefactor))
        raise RuntimeError("gamma series failed to converge")
    tiny = 1e-300
    denominator = value + 1.0 - shape
    denominator = denominator if abs(denominator) > tiny else tiny
    c_value = 1.0 / tiny
    d_value = 1.0 / denominator
    fraction = d_value
    for index in range(1, 10_001):
        coefficient = -index * (index - shape)
        denominator += 2.0
        d_value = coefficient * d_value + denominator
        d_value = d_value if abs(d_value) > tiny else tiny
        c_value = denominator + coefficient / c_value
        c_value = c_value if abs(c_value) > tiny else tiny
        d_value = 1.0 / d_value
        delta = d_value * c_value
        fraction *= delta
        if abs(delta - 1.0) <= 1e-14:
            q_value = math.exp(logarithmic_prefactor) * fraction
            return max(0.0, min(1.0, 1.0 - q_value))
    raise RuntimeError("gamma continued fraction failed to converge")


def _chi_square_quantile(probability: float, degrees_of_freedom: float) -> float:
    if not 0.0 < probability < 1.0 or degrees_of_freedom <= 0:
        raise ValueError("invalid chi-square quantile arguments")
    low = 0.0
    high = max(1.0, degrees_of_freedom)
    while _regularized_gamma_p(degrees_of_freedom / 2.0, high / 2.0) < probability:
        high *= 2.0
    for _ in range(200):
        midpoint = (low + high) / 2.0
        cdf = _regularized_gamma_p(degrees_of_freedom / 2.0, midpoint / 2.0)
        if cdf < probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def poisson_exact_rate_interval(
    event_count: int,
    exposure_hours: float,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided exact Garwood interval in events/hour."""
    if event_count < 0 or exposure_hours <= 0 or confidence != 0.95:
        raise ValueError("Poisson interval expects valid counts/exposure and 95% confidence")
    alpha = 1.0 - confidence
    lower_events = 0.0 if event_count == 0 else 0.5 * _chi_square_quantile(alpha / 2.0, 2 * event_count)
    upper_events = 0.5 * _chi_square_quantile(1.0 - alpha / 2.0, 2 * (event_count + 1))
    return lower_events / exposure_hours, upper_events / exposure_hours


def event_metrics(
    records: Iterable[InferenceRecord],
    threshold: float,
    postprocess: PostprocessConfig | None = None,
) -> dict[str, object]:
    selected = postprocess or PostprocessConfig()
    records_list = list(records)
    positives = [record for record in records_list if record.label == 1]
    negatives = [record for record in records_list if record.label == 0]
    if not positives or not negatives:
        raise ValueError("event metrics require both positive and negative validation records")
    false_rejects = sum(
        not event_indices(record.smoothed_probabilities, threshold, selected.refractory_frames)
        for record in positives
    )
    false_activations = sum(
        len(event_indices(record.smoothed_probabilities, threshold, selected.refractory_frames))
        for record in negatives
    )
    negative_hours = sum(record.duration_seconds for record in negatives) / 3_600.0
    frr = false_rejects / len(positives)
    fa_per_hour = false_activations / negative_hours
    return {
        "threshold": threshold,
        "positive_count": len(positives),
        "false_rejects": false_rejects,
        "frr": frr,
        "frr_wilson_95": list(wilson_interval(false_rejects, len(positives))),
        "negative_count": len(negatives),
        "negative_hours": negative_hours,
        "false_activations": false_activations,
        "fa_per_hour": fa_per_hour,
        "fa_per_hour_poisson_exact_95": list(
            poisson_exact_rate_interval(false_activations, negative_hours)
        ),
    }


def validation_inventory(records: Iterable[InferenceRecord]) -> dict[str, float | int]:
    records_list = list(records)
    positives = [record for record in records_list if record.label == 1]
    negatives = [record for record in records_list if record.label == 0]
    positive_hours = sum(record.duration_seconds for record in positives) / 3_600.0
    negative_hours = sum(record.duration_seconds for record in negatives) / 3_600.0
    exact_zero_upper = poisson_exact_rate_interval(0, negative_hours)[1]
    return {
        "positive_count": len(positives),
        "positive_hours": positive_hours,
        "negative_count": len(negatives),
        "negative_hours": negative_hours,
        "one_event_fa_per_hour_step": 1.0 / negative_hours,
        "zero_event_approx_one_sided_95_upper_fa_per_hour": 3.0 / negative_hours,
        "zero_event_exact_two_sided_95_upper_fa_per_hour": exact_zero_upper,
    }


def binary_roc_auc(labels: Iterable[int], scores: Iterable[float]) -> float:
    label_values = np.asarray(list(labels), dtype=np.int64)
    score_values = np.asarray(list(scores), dtype=np.float64)
    positives = int(label_values.sum())
    negatives = label_values.size - positives
    if label_values.size != score_values.size or positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires matching scores and both classes")
    order = np.argsort(score_values, kind="mergesort")
    ranks = np.empty(score_values.size, dtype=np.float64)
    start = 0
    while start < order.size:
        stop = start + 1
        while stop < order.size and score_values[order[stop]] == score_values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    positive_rank_sum = float(ranks[label_values == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def binary_average_precision(labels: Iterable[int], scores: Iterable[float]) -> float:
    label_values = np.asarray(list(labels), dtype=np.int64)
    score_values = np.asarray(list(scores), dtype=np.float64)
    positive_count = int(label_values.sum())
    if label_values.size != score_values.size or positive_count == 0:
        raise ValueError("average precision requires matching scores and positives")
    order = np.argsort(-score_values, kind="mergesort")
    sorted_labels = label_values[order]
    sorted_scores = score_values[order]
    true_positives = 0
    seen = 0
    previous_recall = 0.0
    average_precision = 0.0
    while seen < order.size:
        stop = seen + 1
        while stop < order.size and sorted_scores[stop] == sorted_scores[seen]:
            stop += 1
        true_positives += int(sorted_labels[seen:stop].sum())
        recall = true_positives / positive_count
        precision = true_positives / stop
        average_precision += precision * (recall - previous_recall)
        previous_recall = recall
        seen = stop
    return average_precision


def det_curve(
    records: Iterable[InferenceRecord],
    postprocess: PostprocessConfig,
    selected_threshold: float,
    grid_size: int = 201,
) -> list[dict[str, float | int]]:
    records_list = list(records)
    negative_scores = np.concatenate(
        [record.smoothed_probabilities.astype(np.float64) for record in records_list if record.label == 0]
    )
    unique_negative_scores = np.unique(negative_scores)
    tail_scores = unique_negative_scores[-min(200, unique_negative_scores.size) :]
    tail_thresholds = np.nextafter(tail_scores, np.float64(math.inf))
    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 1.0, grid_size, dtype=np.float64),
                tail_thresholds,
                [selected_threshold],
            ]
        )
    )
    curve = []
    for threshold in thresholds:
        metrics = event_metrics(records_list, float(threshold), postprocess)
        curve.append(
            {
                "threshold": float(threshold),
                "frr": float(metrics["frr"]),
                "false_rejects": int(metrics["false_rejects"]),
                "fa_per_hour": float(metrics["fa_per_hour"]),
                "false_activations": int(metrics["false_activations"]),
            }
        )
    return curve


def benchmark_cpu_model(
    model: torch.nn.Module,
    input_frames: int = 100,
    warmup: int = 50,
    repetitions: int = 300,
) -> dict[str, float | int]:
    if input_frames <= 0 or warmup < 0 or repetitions <= 0:
        raise ValueError("invalid benchmark settings")
    model = model.cpu().eval()
    generator = torch.Generator(device="cpu").manual_seed(1_234)
    inputs = torch.randn((1, 40, input_frames), generator=generator)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                model(inputs)
            latencies_ms = []
            for _ in range(repetitions):
                started = time.perf_counter_ns()
                model(inputs)
                latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
    finally:
        torch.set_num_threads(previous_threads)
    ordered = sorted(latencies_ms)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    represented_audio_seconds = 0.025 + (input_frames - 1) * 0.010
    median_ms = statistics.median(ordered)
    return {
        "input_shape": [1, 40, input_frames],
        "represented_audio_seconds": represented_audio_seconds,
        "threads": 1,
        "warmup": warmup,
        "repetitions": repetitions,
        "median_latency_ms": median_ms,
        "p95_latency_ms": ordered[p95_index],
        "rtf_median": (median_ms / 1_000.0) / represented_audio_seconds,
    }


def write_det_svg(
    curve: list[dict[str, float | int]],
    selected_metrics: dict[str, object],
    path: str | Path,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    width, height = 900, 560
    left, right, top, bottom = 90, 35, 45, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_floor = 0.05
    maximum_fa = max(x_floor, max(float(point["fa_per_hour"]) for point in curve))
    x_min = math.log10(x_floor)
    x_max = math.log10(maximum_fa)
    if x_max <= x_min:
        x_max = x_min + 1.0

    def x_position(fa_per_hour: float) -> float:
        value = math.log10(max(x_floor, fa_per_hour))
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_position(frr: float) -> float:
        return top + (1.0 - frr) * plot_height

    points = " ".join(
        f"{x_position(float(point['fa_per_hour'])):.2f},{y_position(float(point['frr'])):.2f}"
        for point in curve
    )
    selected_x = x_position(float(selected_metrics["fa_per_hour"]))
    selected_y = y_position(float(selected_metrics["frr"]))
    grid = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y_value = top + fraction * plot_height
        label = 1.0 - fraction
        grid.append(
            f'<line x1="{left}" y1="{y_value:.2f}" x2="{left + plot_width}" y2="{y_value:.2f}" stroke="#d8ddd9"/>'
            f'<text x="{left - 12}" y="{y_value + 5:.2f}" text-anchor="end" font-size="13">{label:.2f}</text>'
        )
    for tick in (0.05, 0.1, 1.0, 10.0, 100.0, 1_000.0):
        if tick > maximum_fa:
            continue
        x_value = x_position(tick)
        label = f"{tick:g}"
        grid.append(
            f'<line x1="{x_value:.2f}" y1="{top}" x2="{x_value:.2f}" y2="{top + plot_height}" stroke="#e2e6e3"/>'
            f'<text x="{x_value:.2f}" y="{top + plot_height + 22}" text-anchor="middle" font-size="13">{label}</text>'
        )
    selected_label_y = selected_y + 19.0 if selected_y < top + 30.0 else selected_y - 10.0
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#f7f9f7"/>
<text x="{left}" y="27" font-family="sans-serif" font-size="18" fill="#16251c">Validation DET / threshold curve</text>
<g font-family="sans-serif" fill="#34433a">{''.join(grid)}</g>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#27362d"/>
<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#27362d"/>
<polyline points="{points}" fill="none" stroke="#187454" stroke-width="2"/>
<circle cx="{selected_x:.2f}" cy="{selected_y:.2f}" r="6" fill="#b7442e"/>
<text x="{width / 2}" y="{height - 20}" text-anchor="middle" font-family="sans-serif" font-size="14">FA/hour (log axis; 0 shown at floor 0.05)</text>
<text x="20" y="{height / 2}" transform="rotate(-90 20 {height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">clip FRR</text>
<text x="{selected_x + 10:.2f}" y="{selected_label_y:.2f}" font-family="sans-serif" font-size="13" fill="#7c2f22">validation-selected</text>
</svg>'''
    destination.write_text(svg + "\n", encoding="utf-8")
