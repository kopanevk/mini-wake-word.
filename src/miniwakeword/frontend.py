"""Streaming-compatible, model-agnostic log-Mel frontend implemented in NumPy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


FRONTEND_IMPLEMENTATION_VERSION = "phase1b-numpy-v1"


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate: int = 16_000
    win_length: int = 400
    hop_length: int = 160
    n_fft: int = 400
    n_mels: int = 40
    f_min: float = 20.0
    f_max: float = 8_000.0
    window: str = "hann_periodic"
    power: float = 2.0
    log_epsilon: float = 1e-10
    normalization_epsilon: float = 1e-5
    center: bool = False
    mel_scale: str = "slaney"
    mel_norm: str = "slaney"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.win_length <= 0 or self.hop_length <= 0 or self.n_fft <= 0:
            raise ValueError("window, hop, and FFT lengths must be positive")
        if self.n_fft < self.win_length:
            raise ValueError("n_fft must be at least win_length")
        if self.n_mels <= 0:
            raise ValueError("n_mels must be positive")
        if not 0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ValueError("expected 0 <= f_min < f_max <= Nyquist")
        if self.window != "hann_periodic":
            raise ValueError("only the explicitly specified periodic Hann window is supported")
        if self.power != 2.0:
            raise ValueError("only squared-magnitude power is supported")
        if self.center:
            raise ValueError("center=True is intentionally unsupported because it hides future context")
        if self.mel_scale != "slaney" or self.mel_norm != "slaney":
            raise ValueError("only Slaney Mel scale with Slaney area normalization is supported")

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrontendStats:
    mean: np.ndarray
    std: np.ndarray
    frame_count: int
    config_sha256: str
    train_manifest_sha256: str = ""

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
            raise ValueError("mean and std must be matching one-dimensional arrays")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError("normalization statistics must be finite")
        if np.any(std <= 0):
            raise ValueError("normalization std must be strictly positive")
        if self.frame_count <= 0:
            raise ValueError("frame_count must be positive")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @classmethod
    def load(cls, path: str | Path, config: FrontendConfig | None = None) -> "FrontendStats":
        with np.load(path, allow_pickle=False) as payload:
            stats = cls(
                mean=payload["mean"],
                std=payload["std"],
                frame_count=int(payload["frame_count"]),
                config_sha256=str(payload["config_sha256"]),
                train_manifest_sha256=str(payload["train_manifest_sha256"]),
            )
        if config is not None and stats.config_sha256 != config.sha256():
            raise ValueError("statistics were produced with a different frontend configuration")
        if stats.mean.shape != (config.n_mels if config else stats.mean.size,):
            raise ValueError("statistics channel count does not match frontend configuration")
        return stats

    def save(self, path: str | Path, **metadata: object) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "mean": np.asarray(self.mean, dtype=np.float32),
            "std": np.asarray(self.std, dtype=np.float32),
            "frame_count": np.asarray(self.frame_count, dtype=np.int64),
            "config_sha256": np.asarray(self.config_sha256),
            "train_manifest_sha256": np.asarray(self.train_manifest_sha256),
        }
        for key, value in metadata.items():
            if isinstance(value, (dict, list, tuple)):
                arrays[key] = np.asarray(json.dumps(value, ensure_ascii=False, sort_keys=True))
            else:
                arrays[key] = np.asarray(value)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                np.savez(handle, **arrays)
            temporary.replace(destination)
            destination.chmod(0o644)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


class LogMelFrontend:
    """Convert ``[samples]`` or ``[channels, samples]`` waveforms to ``[T, 40]``."""

    def __init__(self, config: FrontendConfig | None = None, stats: FrontendStats | None = None) -> None:
        self.config = config or FrontendConfig()
        if stats is not None:
            self._validate_stats(stats)
        self.stats = stats
        self._window = self._periodic_hann(self.config.win_length)
        self._mel_filterbank = self._build_mel_filterbank()

    def __call__(
        self,
        waveform: np.ndarray,
        source_sample_rate: int,
        *,
        normalize: bool | None = None,
    ) -> np.ndarray:
        mono = self.to_mono(waveform)
        if int(source_sample_rate) != self.config.sample_rate:
            mono = self._resample_mono(mono, int(source_sample_rate), self.config.sample_rate)
        features = self.log_mel(mono)
        use_normalization = self.stats is not None if normalize is None else normalize
        if use_normalization:
            if self.stats is None:
                raise ValueError("normalize=True requires frozen FrontendStats")
            features = self.apply_normalization(features, self.stats)
        return np.asarray(features, dtype=np.float32)

    @staticmethod
    def to_mono(waveform: np.ndarray) -> np.ndarray:
        values = np.asarray(waveform)
        if values.ndim not in (1, 2):
            raise ValueError("waveform must have shape [samples] or [channels, samples]")
        if values.size == 0 or (values.ndim == 2 and values.shape[0] == 0):
            raise ValueError("waveform must not be empty")
        if np.issubdtype(values.dtype, np.integer):
            info = np.iinfo(values.dtype)
            scale = float(max(abs(info.min), info.max))
            values = values.astype(np.float32) / scale
        else:
            values = values.astype(np.float32, copy=False)
        if values.ndim == 2:
            values = values.mean(axis=0, dtype=np.float32)
        return np.ascontiguousarray(values, dtype=np.float32)

    def expected_num_frames(self, sample_count_at_16khz: int) -> int:
        if sample_count_at_16khz <= 0:
            raise ValueError("sample count must be positive")
        if sample_count_at_16khz < self.config.win_length:
            return 1
        return 1 + (sample_count_at_16khz - self.config.win_length) // self.config.hop_length

    def log_mel(self, mono_16khz: np.ndarray) -> np.ndarray:
        waveform = np.asarray(mono_16khz, dtype=np.float32)
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("log_mel expects a non-empty mono waveform")
        if waveform.size < self.config.win_length:
            waveform = np.pad(waveform, (0, self.config.win_length - waveform.size), mode="constant")
        frame_count = self.expected_num_frames(waveform.size)
        frame_offsets = np.arange(frame_count, dtype=np.int64)[:, None] * self.config.hop_length
        sample_offsets = np.arange(self.config.win_length, dtype=np.int64)[None, :]
        frames = waveform[frame_offsets + sample_offsets]
        windowed = frames * self._window[None, :]
        spectrum = np.fft.rfft(windowed, n=self.config.n_fft, axis=1)
        power = np.square(spectrum.real) + np.square(spectrum.imag)
        mel_energy = power @ self._mel_filterbank
        features = np.log(np.maximum(mel_energy, self.config.log_epsilon))
        return np.asarray(features, dtype=np.float32)

    def apply_normalization(self, features: np.ndarray, stats: FrontendStats | None = None) -> np.ndarray:
        selected = stats or self.stats
        if selected is None:
            raise ValueError("frozen normalization statistics are required")
        self._validate_stats(selected)
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.config.n_mels:
            raise ValueError(f"features must have shape [T, {self.config.n_mels}]")
        denominator = np.maximum(selected.std, self.config.normalization_epsilon)
        return np.asarray((values - selected.mean[None, :]) / denominator[None, :], dtype=np.float32)

    @staticmethod
    def to_conv1d_batch(features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("single-utterance features must have shape [T, n_mels]")
        return np.ascontiguousarray(values.T[None, :, :], dtype=np.float32)

    def _validate_stats(self, stats: FrontendStats) -> None:
        if stats.mean.shape != (self.config.n_mels,):
            raise ValueError(f"normalization statistics must have shape [{self.config.n_mels}]")
        if stats.config_sha256 != self.config.sha256():
            raise ValueError("normalization statistics/configuration mismatch")

    @staticmethod
    def _periodic_hann(length: int) -> np.ndarray:
        indices = np.arange(length, dtype=np.float64)
        return np.asarray(0.5 - 0.5 * np.cos(2.0 * np.pi * indices / length), dtype=np.float32)

    @staticmethod
    def _hz_to_slaney_mel(frequency: np.ndarray) -> np.ndarray:
        frequency = np.asarray(frequency, dtype=np.float64)
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1_000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        log_step = np.log(6.4) / 27.0
        mel = (frequency - f_min) / f_sp
        logarithmic = frequency >= min_log_hz
        mel[logarithmic] = min_log_mel + np.log(frequency[logarithmic] / min_log_hz) / log_step
        return mel

    @staticmethod
    def _slaney_mel_to_hz(mel: np.ndarray) -> np.ndarray:
        mel = np.asarray(mel, dtype=np.float64)
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1_000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        log_step = np.log(6.4) / 27.0
        frequency = f_min + f_sp * mel
        logarithmic = mel >= min_log_mel
        frequency[logarithmic] = min_log_hz * np.exp(log_step * (mel[logarithmic] - min_log_mel))
        return frequency

    def _build_mel_filterbank(self) -> np.ndarray:
        fft_frequencies = np.fft.rfftfreq(self.config.n_fft, d=1.0 / self.config.sample_rate)
        mel_edges = np.linspace(
            self._hz_to_slaney_mel(np.asarray([self.config.f_min]))[0],
            self._hz_to_slaney_mel(np.asarray([self.config.f_max]))[0],
            self.config.n_mels + 2,
        )
        frequency_edges = self._slaney_mel_to_hz(mel_edges)
        weights = np.zeros((fft_frequencies.size, self.config.n_mels), dtype=np.float64)
        for mel_index in range(self.config.n_mels):
            left, center, right = frequency_edges[mel_index : mel_index + 3]
            lower = (fft_frequencies - left) / (center - left)
            upper = (right - fft_frequencies) / (right - center)
            triangle = np.maximum(0.0, np.minimum(lower, upper))
            triangle *= 2.0 / (right - left)
            weights[:, mel_index] = triangle
        if np.any(weights.sum(axis=0) <= 0):
            raise RuntimeError("at least one Mel filter has no FFT support")
        return np.asarray(weights, dtype=np.float32)

    def _resample_mono(self, waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        """Deterministic windowed-sinc resampling; dataset audio already uses 16 kHz."""
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        if source_rate == target_rate:
            return np.asarray(waveform, dtype=np.float32)
        input_values = np.asarray(waveform, dtype=np.float32)
        output_length = max(1, int(round(input_values.size * target_rate / source_rate)))
        radius = 16
        cutoff = 0.95 * min(1.0, target_rate / source_rate)
        result = np.empty(output_length, dtype=np.float32)
        offsets = np.arange(-radius + 1, radius + 1, dtype=np.int64)
        block_size = 16_384
        for start in range(0, output_length, block_size):
            stop = min(output_length, start + block_size)
            positions = np.arange(start, stop, dtype=np.float64) * source_rate / target_rate
            bases = np.floor(positions).astype(np.int64)
            indices = bases[:, None] + offsets[None, :]
            distances = positions[:, None] - indices
            valid = (indices >= 0) & (indices < input_values.size)
            window = np.where(
                np.abs(distances) < radius,
                0.5 + 0.5 * np.cos(np.pi * distances / radius),
                0.0,
            )
            kernels = cutoff * np.sinc(cutoff * distances) * window * valid
            kernels /= np.maximum(kernels.sum(axis=1, keepdims=True), 1e-12)
            samples = input_values[np.clip(indices, 0, input_values.size - 1)]
            result[start:stop] = np.sum(samples * kernels, axis=1, dtype=np.float64)
        return result
