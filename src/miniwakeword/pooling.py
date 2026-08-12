"""The four predeclared temporal pooling variants for Phase 1D."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .evaluation import masked_length_normalized_smooth_max


@dataclass(frozen=True)
class PoolingConfig:
    key: str
    label: str
    kind: str
    tau: float | None = None
    top_k: int | None = None

    def __post_init__(self) -> None:
        if self.kind == "lse":
            if self.tau is None or self.tau <= 0 or self.top_k is not None:
                raise ValueError("LSE pooling requires only a positive tau")
        elif self.kind == "topk":
            if self.top_k is None or self.top_k <= 0 or self.tau is not None:
                raise ValueError("top-k pooling requires only a positive k")
        elif self.kind == "max":
            if self.tau is not None or self.top_k is not None:
                raise ValueError("max pooling has no tau/k")
        else:
            raise ValueError(f"unsupported pooling kind: {self.kind}")

    def as_dict(self) -> dict[str, str | float | int | None]:
        return asdict(self)


PHASE1D_POOLING_CONFIGS = (
    PoolingConfig("current_lse_tau_0_5", "A. CURRENT LSE (tau=0.5)", "lse", tau=0.5),
    PoolingConfig("sharper_lse_tau_0_1", "B. SHARPER LSE (tau=0.1)", "lse", tau=0.1),
    PoolingConfig("topk_k3", "C. TOP-K (k=3)", "topk", top_k=3),
    PoolingConfig("max", "D. MAX", "max"),
)


def pooling_config_by_key(key: str) -> PoolingConfig:
    matches = [config for config in PHASE1D_POOLING_CONFIGS if config.key == key]
    if len(matches) != 1:
        raise KeyError(f"unknown Phase 1D pooling key: {key}")
    return matches[0]


def _validated_logits_and_mask(
    temporal_logits: torch.Tensor,
    valid_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temporal_logits.ndim != 3 or temporal_logits.shape[1] != 1:
        raise ValueError("temporal_logits must have shape [B, 1, T]")
    if valid_lengths.ndim != 1 or valid_lengths.shape[0] != temporal_logits.shape[0]:
        raise ValueError("valid_lengths must have shape [B]")
    if torch.any(valid_lengths <= 0) or torch.any(valid_lengths > temporal_logits.shape[-1]):
        raise ValueError("valid lengths are outside temporal logits")
    logits = temporal_logits[:, 0, :]
    positions = torch.arange(logits.shape[1], device=logits.device)[None, :]
    return logits, positions < valid_lengths[:, None]


def pool_temporal_logits(
    temporal_logits: torch.Tensor,
    valid_lengths: torch.Tensor,
    config: PoolingConfig,
) -> torch.Tensor:
    """Pool only valid temporal logits according to one frozen Phase 1D variant."""
    if config.kind == "lse":
        assert config.tau is not None
        return masked_length_normalized_smooth_max(temporal_logits, valid_lengths, config.tau)

    logits, mask = _validated_logits_and_mask(temporal_logits, valid_lengths)
    masked = logits.masked_fill(~mask, -torch.inf)
    if config.kind == "max":
        return masked.max(dim=1).values

    assert config.kind == "topk" and config.top_k is not None
    selected_k = min(config.top_k, logits.shape[1])
    top_values = torch.topk(masked, k=selected_k, dim=1).values
    valid_top_counts = torch.minimum(
        valid_lengths,
        torch.full_like(valid_lengths, selected_k),
    )
    ranks = torch.arange(selected_k, device=logits.device)[None, :]
    valid_top_mask = ranks < valid_top_counts[:, None]
    finite_top_values = top_values.masked_fill(~valid_top_mask, 0.0)
    return finite_top_values.sum(dim=1) / valid_top_counts.to(logits.dtype)
