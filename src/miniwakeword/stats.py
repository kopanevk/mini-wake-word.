"""Online, channel-wise statistics for frozen train-set normalization."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .frontend import FrontendConfig, FrontendStats, LogMelFrontend


class ChannelStatsAccumulator:
    def __init__(self, channel_count: int) -> None:
        if channel_count <= 0:
            raise ValueError("channel_count must be positive")
        self.channel_count = channel_count
        self.frame_count = 0
        self._sum = np.zeros(channel_count, dtype=np.float64)
        self._sum_squares = np.zeros(channel_count, dtype=np.float64)

    def update(self, features: np.ndarray) -> None:
        values = np.asarray(features)
        if values.ndim != 2 or values.shape[1] != self.channel_count:
            raise ValueError(f"features must have shape [T, {self.channel_count}]")
        if values.shape[0] == 0:
            raise ValueError("features must contain at least one frame")
        if not np.all(np.isfinite(values)):
            raise ValueError("cannot accumulate NaN/Inf features")
        values64 = values.astype(np.float64, copy=False)
        self.frame_count += values.shape[0]
        self._sum += values64.sum(axis=0)
        self._sum_squares += np.square(values64).sum(axis=0)

    def finalize(
        self,
        config: FrontendConfig,
        train_manifest_sha256: str = "",
    ) -> FrontendStats:
        if self.frame_count == 0:
            raise ValueError("cannot finalize empty statistics")
        mean = self._sum / self.frame_count
        variance = np.maximum(self._sum_squares / self.frame_count - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std = np.maximum(std, config.normalization_epsilon)
        return FrontendStats(
            mean=np.asarray(mean, dtype=np.float32),
            std=np.asarray(std, dtype=np.float32),
            frame_count=self.frame_count,
            config_sha256=config.sha256(),
            train_manifest_sha256=train_manifest_sha256,
        )


def compute_stats_for_ids(
    train_ids: Iterable[str],
    feature_loader: Callable[[str], np.ndarray],
    config: FrontendConfig,
    train_manifest_sha256: str = "",
) -> FrontendStats:
    """Iterate exactly the supplied TRAIN IDs; no other manifest is consulted."""
    accumulator = ChannelStatsAccumulator(config.n_mels)
    for utterance_id in train_ids:
        accumulator.update(feature_loader(utterance_id))
    return accumulator.finalize(config, train_manifest_sha256)


def normalized_moment_check(
    ids: Iterable[str],
    waveform_loader: Callable[[str], tuple[np.ndarray, int]],
    frontend: LogMelFrontend,
) -> dict[str, float | int]:
    accumulator = ChannelStatsAccumulator(frontend.config.n_mels)
    for utterance_id in ids:
        waveform, sample_rate = waveform_loader(utterance_id)
        accumulator.update(frontend(waveform, sample_rate, normalize=True))
    if accumulator.frame_count == 0:
        raise ValueError("verification set is empty")
    mean = accumulator._sum / accumulator.frame_count
    variance = np.maximum(accumulator._sum_squares / accumulator.frame_count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    return {
        "frames": accumulator.frame_count,
        "max_abs_channel_mean": float(np.max(np.abs(mean))),
        "max_abs_channel_std_minus_one": float(np.max(np.abs(std - 1.0))),
    }
