"""Frozen components for the pre-registered ``mobvoi-rf-controlled-v1`` track.

The module deliberately separates TRAIN-only design decisions from DEV model
selection.  It reuses the existing causal Conv1D implementation and changes
only the three block dilations in the LONG_RF arm.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import asdict, dataclass
import hashlib
import math
import statistics
import time

import numpy as np
import torch

from .models.baseline import CausalKWSBaseline, compute_receptive_field


EXPERIMENT_ID = "mobvoi-rf-controlled-v1"
ORIGINAL_DILATIONS = (1, 2, 4)
RF_MENU: tuple[tuple[tuple[int, int, int], float], ...] = (
    ((1, 2, 8), 925.0),
    ((1, 3, 8), 1_005.0),
    ((1, 3, 9), 1_085.0),
    ((1, 3, 10), 1_165.0),
    ((1, 4, 10), 1_245.0),
    ((1, 4, 11), 1_325.0),
    ((1, 4, 12), 1_405.0),
)
ALLOWED_DILATIONS = frozenset({ORIGINAL_DILATIONS, *(item[0] for item in RF_MENU)})
TRAINING_SEEDS = (17, 29, 43)
DET_FA_PER_HOUR = (0.1, 0.5, 1.0, 2.0, 5.0)


class NoValidRFSchedule(RuntimeError):
    """Raised when the pre-registered candidate menu cannot satisfy TRAIN p90."""

    def __init__(self, decision: Mapping[str, object]) -> None:
        self.decision = dict(decision)
        super().__init__(
            "no pre-registered gap-free LONG_RF schedule satisfies "
            f"[{float(decision['lower_bound_ms']):.3f}, "
            f"{float(decision['upper_bound_ms']):.3f}] ms"
        )


@dataclass(frozen=True)
class MobvoiModelConfig:
    input_channels: int = 40
    channels: int = 48
    stem_kernel: int = 3
    stem_stride: int = 2
    block_kernel: int = 5
    block_dilations: tuple[int, int, int] = ORIGINAL_DILATIONS
    output_channels: int = 1

    def __post_init__(self) -> None:
        if (
            self.input_channels,
            self.channels,
            self.stem_kernel,
            self.stem_stride,
            self.block_kernel,
            self.output_channels,
        ) != (40, 48, 3, 2, 5, 1):
            raise ValueError("Mobvoi RF arms freeze the baseline at 40->48->1, k3/s2, k5")
        if self.block_dilations not in ALLOWED_DILATIONS:
            raise ValueError("dilations are outside the pre-registered RF menu")
        if self.block_dilations[0] != 1:
            raise ValueError("the first temporal-block dilation must be one")
        if not schedule_is_gap_free(self.block_dilations):
            raise ValueError("dilation schedule has temporal holes")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MobvoiTrainingConfig:
    optimizer_steps: int = 20_000
    batch_size: int = 64
    positives_per_batch: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    warmup_steps: int = 750
    dev_every_steps: int = 500
    top_k: int = 3
    run_health_loss_threshold: float = 0.65
    canonical_fa_per_hour: float = 0.5
    project_fa_per_hour: float = 1.0
    smoothing_frames: int = 5
    refractory_frames: int = 50

    def __post_init__(self) -> None:
        expected = {
            "optimizer_steps": 20_000,
            "batch_size": 64,
            "positives_per_batch": 32,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "gradient_clip_norm": 1.0,
            "warmup_steps": 750,
            "dev_every_steps": 500,
            "top_k": 3,
            "run_health_loss_threshold": 0.65,
            "canonical_fa_per_hour": 0.5,
            "project_fa_per_hour": 1.0,
            "smoothing_frames": 5,
            "refractory_frames": 50,
        }
        if asdict(self) != expected:
            raise ValueError("mobvoi-rf-controlled-v1 training configuration is frozen")

    @property
    def negatives_per_batch(self) -> int:
        return self.batch_size - self.positives_per_batch

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class BoundaryAuditConfig:
    split_seed: str = "mobvoi-rf-controlled-v1-boundary-v1"
    diagnostic_holdout_fraction: float = 0.20
    duration_auc_trigger: float = 0.70
    fixed_window_quantile: float = 0.95
    fixed_window_grid_ms: int = 100
    fixed_window_min_ms: int = 2_000
    fixed_window_max_ms: int = 3_000

    def __post_init__(self) -> None:
        if asdict(self) != {
            "split_seed": "mobvoi-rf-controlled-v1-boundary-v1",
            "diagnostic_holdout_fraction": 0.20,
            "duration_auc_trigger": 0.70,
            "fixed_window_quantile": 0.95,
            "fixed_window_grid_ms": 100,
            "fixed_window_min_ms": 2_000,
            "fixed_window_max_ms": 3_000,
        }:
            raise ValueError("boundary-shortcut audit configuration is frozen")

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass
class StreamingState:
    input_frames_seen: int
    stem_cache: torch.Tensor
    block_caches: tuple[torch.Tensor, ...]


def input_lag_support(dilations: Sequence[int]) -> frozenset[int]:
    """Return all reachable lag offsets in frontend-frame units."""
    if len(dilations) != 3 or any(int(value) <= 0 for value in dilations):
        raise ValueError("exactly three positive dilations are required")
    reachable = {0, 1, 2}  # causal k=3 stem, expressed at input-frame rate
    for dilation in dilations:
        reachable = {
            stem_lag + 2 * int(dilation) * kernel_offset
            for stem_lag in reachable
            for kernel_offset in range(5)
        }
    return frozenset(reachable)


def analytical_input_frames(dilations: Sequence[int]) -> int:
    return 3 + 8 * sum(int(value) for value in dilations)


def waveform_span_ms(dilations: Sequence[int]) -> float:
    frames = analytical_input_frames(dilations)
    return 25.0 + (frames - 1) * 10.0


def schedule_is_gap_free(dilations: Sequence[int]) -> bool:
    support = input_lag_support(dilations)
    return support == frozenset(range(analytical_input_frames(dilations)))


def select_long_rf_schedule(active_p90_seconds: float) -> dict[str, object]:
    if not math.isfinite(active_p90_seconds) or active_p90_seconds <= 0:
        raise ValueError("TRAIN active-duration p90 must be finite and positive")
    p90_ms = active_p90_seconds * 1_000.0
    lower_ms = p90_ms + 150.0 + 20.0
    upper_ms = p90_ms + 400.0
    considered: list[dict[str, object]] = []
    chosen: tuple[int, int, int] | None = None
    for dilations, declared_span_ms in RF_MENU:
        computed_span_ms = waveform_span_ms(dilations)
        if not math.isclose(computed_span_ms, declared_span_ms, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(f"RF menu declaration is wrong for {dilations}")
        gap_free = schedule_is_gap_free(dilations)
        passes = gap_free and declared_span_ms >= lower_ms and declared_span_ms <= upper_ms
        considered.append(
            {
                "dilations": list(dilations),
                "waveform_span_ms": declared_span_ms,
                "gap_free": gap_free,
                "passes_bounds": passes,
            }
        )
        if chosen is None and passes:
            chosen = dilations
    decision = {
        "combined_train_active_p90_seconds": active_p90_seconds,
        "lower_bound_ms": lower_ms,
        "upper_bound_ms": upper_ms,
        "candidate_menu": considered,
        "chosen_dilations": None if chosen is None else list(chosen),
        "chosen_waveform_span_ms": None if chosen is None else waveform_span_ms(chosen),
    }
    if chosen is None:
        raise NoValidRFSchedule(decision)
    return decision


class RFControlledCausalKWS(CausalKWSBaseline):
    """The existing causal baseline with only its three dilations parameterized."""

    def __init__(self, config: MobvoiModelConfig | None = None) -> None:
        selected = config or MobvoiModelConfig()
        # CausalKWSBaseline is intentionally reused.  Its implementation only
        # consumes these frozen fields; the old BaselineConfig remains unchanged.
        super().__init__(selected)  # type: ignore[arg-type]
        self.config = selected

    def receptive_field(self) -> dict[str, int | float]:
        frames = analytical_input_frames(self.config.block_dilations)
        return {
            "input_frames": frames,
            "output_stride_frames": 2,
            "waveform_span_ms": waveform_span_ms(self.config.block_dilations),
            "output_scores_per_second": 50.0,
        }

    def initial_streaming_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> StreamingState:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        parameter = next(self.parameters())
        selected_device = parameter.device if device is None else torch.device(device)
        selected_dtype = parameter.dtype if dtype is None else dtype
        stem_cache = torch.zeros(
            batch_size,
            self.config.input_channels,
            self.stem.left_padding,
            device=selected_device,
            dtype=selected_dtype,
        )
        block_caches = tuple(
            torch.zeros(
                batch_size,
                self.config.channels,
                block.left_padding,
                device=selected_device,
                dtype=selected_dtype,
            )
            for block in self.blocks
        )
        return StreamingState(0, stem_cache, block_caches)

    def streaming_step(
        self,
        frame: torch.Tensor,
        state: StreamingState,
    ) -> tuple[torch.Tensor | None, StreamingState]:
        if frame.ndim == 2:
            frame = frame.unsqueeze(-1)
        if frame.ndim != 3 or frame.shape[1:] != (self.config.input_channels, 1):
            raise ValueError("streaming frame must have shape [B, 40] or [B, 40, 1]")
        if frame.shape[0] != state.stem_cache.shape[0]:
            raise ValueError("streaming state batch size does not match frame")

        stem_history = torch.cat((state.stem_cache, frame), dim=-1)
        next_stem_cache = stem_history[:, :, -self.stem.left_padding :]
        emit = state.input_frames_seen % self.config.stem_stride == 0
        if not emit:
            return None, StreamingState(
                state.input_frames_seen + 1,
                next_stem_cache,
                state.block_caches,
            )

        values = torch.relu(self.stem.conv(stem_history))
        next_block_caches: list[torch.Tensor] = []
        for block, cache in zip(self.blocks, state.block_caches, strict=True):
            history = torch.cat((cache, values), dim=-1)
            next_block_caches.append(history[:, :, -block.left_padding :])
            values = torch.relu(block.conv(history))
        logit = self.head(values)
        return logit, StreamingState(
            state.input_frames_seen + 1,
            next_stem_cache,
            tuple(next_block_caches),
        )

    def streaming_forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[1] != self.config.input_channels:
            raise ValueError("inputs must have shape [B, 40, T]")
        state = self.initial_streaming_state(
            inputs.shape[0], device=inputs.device, dtype=inputs.dtype
        )
        outputs: list[torch.Tensor] = []
        for index in range(inputs.shape[-1]):
            output, state = self.streaming_step(inputs[:, :, index], state)
            if output is not None:
                outputs.append(output)
        return torch.cat(outputs, dim=-1)

    def streaming_cache_bytes(self, *, dtype_bytes: int = 4) -> int:
        if dtype_bytes <= 0:
            raise ValueError("dtype_bytes must be positive")
        values = self.config.input_channels * self.stem.left_padding
        values += sum(self.config.channels * block.left_padding for block in self.blocks)
        return values * dtype_bytes


def empirical_input_support(model: RFControlledCausalKWS) -> frozenset[int]:
    """Measure input-frame support through autograd with every ReLU active."""
    selected = copy.deepcopy(model).to(dtype=torch.float64, device="cpu").eval()
    with torch.no_grad():
        for parameter in selected.parameters():
            parameter.fill_(0.01)
    receptive_frames = int(selected.receptive_field()["input_frames"])
    output_index = receptive_frames
    latest_input = output_index * 2
    input_frames = latest_input + receptive_frames + 3
    inputs = torch.ones(
        1,
        selected.config.input_channels,
        input_frames,
        dtype=torch.float64,
        requires_grad=True,
    )
    selected(inputs)[0, 0, output_index].backward()
    assert inputs.grad is not None
    influence = inputs.grad.abs().sum(dim=1)[0]
    absolute_indices = torch.nonzero(influence > 0, as_tuple=False).flatten().tolist()
    return frozenset(latest_input - int(index) for index in absolute_indices)


@torch.no_grad()
def causal_perturbation_checks(model: RFControlledCausalKWS) -> dict[str, float | bool | int]:
    """Perturb old/out-of-window and future inputs around one reachable output."""
    selected = model.eval()
    receptive_frames = int(selected.receptive_field()["input_frames"])
    output_index = receptive_frames + 2
    latest_input = output_index * selected.config.stem_stride
    earliest_input = latest_input - receptive_frames + 1
    input_frames = latest_input + receptive_frames + 4
    values = torch.randn(2, selected.config.input_channels, input_frames)
    changed_past = values.clone()
    changed_future = values.clone()
    changed_past[:, :, :earliest_input] = 10.0 * torch.randn_like(
        changed_past[:, :, :earliest_input]
    )
    changed_future[:, :, latest_input + 1 :] = 10.0 * torch.randn_like(
        changed_future[:, :, latest_input + 1 :]
    )
    reference = selected(values)[:, :, output_index]
    past_difference = float(
        torch.max(torch.abs(reference - selected(changed_past)[:, :, output_index])).item()
    )
    future_difference = float(
        torch.max(torch.abs(reference - selected(changed_future)[:, :, output_index])).item()
    )
    return {
        "checked_output_index": output_index,
        "earliest_in_rf_input_index": earliest_input,
        "latest_in_rf_input_index": latest_input,
        "outside_rf_past_max_abs_difference": past_difference,
        "future_max_abs_difference": future_difference,
        "outside_rf_influence": past_difference != 0.0,
        "future_influence": future_difference != 0.0,
    }


@torch.no_grad()
def benchmark_streaming_steps(
    model: RFControlledCausalKWS,
    *,
    repetitions: int = 2_000,
    warmup: int = 200,
) -> dict[str, float | int]:
    if repetitions <= 0 or warmup < 0:
        raise ValueError("invalid streaming benchmark iteration counts")
    selected = model.eval()
    parameter = next(selected.parameters())
    frame = torch.zeros(1, selected.config.input_channels, device=parameter.device)
    state = selected.initial_streaming_state(1)

    def synchronize() -> None:
        if parameter.device.type == "cuda":
            torch.cuda.synchronize(parameter.device)

    for _ in range(warmup):
        _, state = selected.streaming_step(frame, state)
    timings_ms: list[float] = []
    emitted_timings_ms: list[float] = []
    for _ in range(repetitions):
        synchronize()
        started = time.perf_counter_ns()
        output, state = selected.streaming_step(frame, state)
        synchronize()
        elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
        timings_ms.append(elapsed)
        if output is not None:
            emitted_timings_ms.append(elapsed)
    return {
        "frontend_frame_steps": repetitions,
        "emitting_steps": len(emitted_timings_ms),
        "all_steps_p50_ms": float(statistics.median(timings_ms)),
        "all_steps_p95_ms": float(np.quantile(timings_ms, 0.95)),
        "emitting_steps_p50_ms": float(statistics.median(emitted_timings_ms)),
        "emitting_steps_p95_ms": float(np.quantile(emitted_timings_ms, 0.95)),
    }


def stable_fraction(seed: str, utterance_id: str) -> float:
    digest = hashlib.sha256(f"{seed}|{utterance_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def duration_diagnostic_partition(
    utterance_id: str,
    config: BoundaryAuditConfig | None = None,
) -> str:
    selected = config or BoundaryAuditConfig()
    return (
        "holdout"
        if stable_fraction(selected.split_seed, utterance_id)
        < selected.diagnostic_holdout_fraction
        else "fit"
    )


def fixed_window_ms_from_train_positive_durations(
    durations_seconds: Sequence[float],
    config: BoundaryAuditConfig | None = None,
) -> int:
    selected = config or BoundaryAuditConfig()
    values = np.asarray(durations_seconds, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("positive TRAIN durations must be a finite non-empty vector")
    raw_ms = float(np.quantile(values, selected.fixed_window_quantile)) * 1_000.0
    rounded_ms = int(math.ceil(raw_ms / selected.fixed_window_grid_ms))
    rounded_ms *= selected.fixed_window_grid_ms
    return min(selected.fixed_window_max_ms, max(selected.fixed_window_min_ms, rounded_ms))


def model_arm_summary(dilations: tuple[int, int, int]) -> dict[str, object]:
    model = RFControlledCausalKWS(MobvoiModelConfig(block_dilations=dilations))
    analytical = compute_receptive_field(model.config)  # type: ignore[arg-type]
    expected_frames = analytical_input_frames(dilations)
    if analytical != {"input_frames": expected_frames, "output_stride_frames": 2}:
        raise RuntimeError("generic and Mobvoi analytical RF calculations disagree")
    return {
        "dilations": list(dilations),
        "receptive_field": model.receptive_field(),
        "gap_free": schedule_is_gap_free(dilations),
        "parameter_count": model.parameter_count(),
        "raw_fp32_parameter_bytes": model.raw_fp32_parameter_bytes(),
        "estimated_int8_parameter_bytes": model.parameter_count(),
        "macs_per_second": model.macs_per_second(),
        "streaming_cache_fp32_bytes": model.streaming_cache_bytes(),
    }


def predeclared_verdict(
    arm_a_frr: Sequence[float],
    arm_b_frr: Sequence[float],
    arm_a_healthy: Sequence[bool],
    arm_b_healthy: Sequence[bool],
) -> dict[str, object]:
    if not all(len(values) == 3 for values in (arm_a_frr, arm_b_frr, arm_a_healthy, arm_b_healthy)):
        raise ValueError("verdict requires exactly three paired seeds per arm")
    if not all(math.isfinite(float(value)) for value in (*arm_a_frr, *arm_b_frr)):
        raise ValueError("FRR values must be finite")
    mean_a = float(np.mean(arm_a_frr))
    mean_b = float(np.mean(arm_b_frr))
    paired_improvements_pp = [100.0 * (a - b) for a, b in zip(arm_a_frr, arm_b_frr, strict=True)]
    healthy_a = sum(bool(value) for value in arm_a_healthy)
    healthy_b = sum(bool(value) for value in arm_b_healthy)
    if healthy_a < 3 or healthy_b < 3:
        verdict = "OPTIMIZATION_FAILURE"
    elif mean_a >= 0.60 and mean_b >= 0.60:
        verdict = "PIPELINE_STILL_FAILS"
    elif mean_b - mean_a >= 0.10:
        verdict = "RF_REGRESSION"
    elif mean_a - mean_b >= 0.10 and sum(value > 0 for value in paired_improvements_pp) >= 2:
        verdict = "RF_HELPED"
    elif mean_a <= 0.25 and mean_b <= 0.25 and abs(mean_a - mean_b) < 0.10:
        verdict = "RF_NOT_NEEDED"
    else:
        verdict = "INCONCLUSIVE_PREDECLARED_BOUNDARY"
    return {
        "primary_verdict": verdict,
        "pipeline_validated": healthy_b == 3 and mean_b <= 0.25,
        "arm_a_mean_frr": mean_a,
        "arm_b_mean_frr": mean_b,
        "paired_arm_b_improvement_pp": paired_improvements_pp,
        "healthy_runs": {"ORIGINAL_RF": healthy_a, "LONG_RF": healthy_b},
    }
