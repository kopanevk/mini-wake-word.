"""The single standard causal Conv1D baseline frozen for Phase 1C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BaselineConfig:
    input_channels: int = 40
    channels: int = 48
    stem_kernel: int = 3
    stem_stride: int = 2
    block_kernel: int = 5
    block_dilations: tuple[int, ...] = (1, 2, 4)
    output_channels: int = 1

    def __post_init__(self) -> None:
        if self.input_channels != 40 or self.channels != 48 or self.output_channels != 1:
            raise ValueError("Phase 1C baseline channels are frozen at 40 -> 48 -> 1")
        if self.stem_kernel != 3 or self.stem_stride != 2:
            raise ValueError("Phase 1C stem is frozen at kernel=3, stride=2")
        if self.block_kernel != 5 or self.block_dilations != (1, 2, 4):
            raise ValueError("Phase 1C blocks are frozen at kernel=5, dilations=(1,2,4)")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TemporalLayerSpec:
    name: str
    kernel_size: int
    stride: int = 1
    dilation: int = 1


def temporal_layer_specs(config: BaselineConfig | None = None) -> tuple[TemporalLayerSpec, ...]:
    selected = config or BaselineConfig()
    layers = [TemporalLayerSpec("stem", selected.stem_kernel, selected.stem_stride, 1)]
    layers.extend(
        TemporalLayerSpec(f"block_{index}", selected.block_kernel, 1, dilation)
        for index, dilation in enumerate(selected.block_dilations, 1)
    )
    layers.append(TemporalLayerSpec("head", 1, 1, 1))
    return tuple(layers)


def compute_receptive_field(config: BaselineConfig | None = None) -> dict[str, int]:
    """Return receptive field and output jump in input log-Mel frames."""
    receptive_field = 1
    input_jump = 1
    for layer in temporal_layer_specs(config):
        receptive_field += (layer.kernel_size - 1) * layer.dilation * input_jump
        input_jump *= layer.stride
    return {"input_frames": receptive_field, "output_stride_frames": input_jump}


class CausalConv1d(nn.Module):
    """Conv1d with explicit left-only temporal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            padding=0,
            bias=True,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(inputs, (self.left_padding, 0)))


class CausalKWSBaseline(nn.Module):
    """40-channel log-Mel input to one temporal logit stream."""

    def __init__(self, config: BaselineConfig | None = None) -> None:
        super().__init__()
        self.config = config or BaselineConfig()
        self.stem = CausalConv1d(
            self.config.input_channels,
            self.config.channels,
            self.config.stem_kernel,
            stride=self.config.stem_stride,
        )
        self.blocks = nn.ModuleList(
            CausalConv1d(
                self.config.channels,
                self.config.channels,
                self.config.block_kernel,
                dilation=dilation,
            )
            for dilation in self.config.block_dilations
        )
        self.head = nn.Conv1d(self.config.channels, self.config.output_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[1] != self.config.input_channels:
            raise ValueError(f"inputs must have shape [B, {self.config.input_channels}, T]")
        values = F.relu(self.stem(inputs))
        for block in self.blocks:
            values = F.relu(block(values))
        return self.head(values)

    @staticmethod
    def output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        if input_lengths.ndim != 1 or torch.any(input_lengths <= 0):
            raise ValueError("input_lengths must be a positive [B] tensor")
        return torch.div(input_lengths + 1, 2, rounding_mode="floor")

    def receptive_field(self) -> dict[str, int | float]:
        values = compute_receptive_field(self.config)
        frames = values["input_frames"]
        return {
            **values,
            "waveform_span_ms": 25.0 + (frames - 1) * 10.0,
            "output_scores_per_second": 100.0 / values["output_stride_frames"],
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def raw_fp32_parameter_bytes(self) -> int:
        return self.parameter_count() * 4

    def serialized_state_dict_bytes(self) -> int:
        buffer = io.BytesIO()
        torch.save(self.state_dict(), buffer)
        return buffer.tell()

    def macs_per_second(self, frontend_frames_per_second: float = 100.0) -> int:
        output_rate = frontend_frames_per_second / self.config.stem_stride
        stem_macs = (
            self.config.input_channels
            * self.config.channels
            * self.config.stem_kernel
            * output_rate
        )
        block_macs = sum(
            self.config.channels
            * self.config.channels
            * self.config.block_kernel
            * output_rate
            for _ in self.config.block_dilations
        )
        head_macs = self.config.channels * self.config.output_channels * output_rate
        return int(stem_macs + block_macs + head_macs)
