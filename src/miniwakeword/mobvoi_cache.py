"""Split-specific float16 log-Mel shard cache for Mobvoi TRAIN/DEV only."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .data import sha256_file
from .frontend import FrontendConfig, FrontendStats, LogMelFrontend
from .kanal_controlled import write_json, write_jsonl
from .mobvoi_data import ALLOWED_DEVELOPMENT_SPLITS, _read_pcm16_mono


@dataclass(frozen=True)
class RepresentationConfig:
    kind: str
    fixed_window_ms: int | None

    def __post_init__(self) -> None:
        if self.kind not in {"natural_clips", "fixed_end_anchored"}:
            raise ValueError("unknown Mobvoi representation")
        if self.kind == "natural_clips" and self.fixed_window_ms is not None:
            raise ValueError("natural clips cannot declare a fixed window")
        if self.kind == "fixed_end_anchored" and (
            self.fixed_window_ms is None or not 2_000 <= self.fixed_window_ms <= 3_000
        ):
            raise ValueError("fixed end-anchored window must be within [2000,3000]ms")

    @property
    def fixed_samples(self) -> int | None:
        return None if self.fixed_window_ms is None else self.fixed_window_ms * 16

    def as_dict(self) -> dict[str, str | int | None]:
        return asdict(self)


def represent_waveform(waveform: np.ndarray, config: RepresentationConfig) -> np.ndarray:
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("representation requires a non-empty mono waveform")
    if config.kind == "natural_clips":
        return np.ascontiguousarray(values)
    assert config.fixed_samples is not None
    target = config.fixed_samples
    if values.size >= target:
        return np.ascontiguousarray(values[-target:])
    return np.pad(values, (target - values.size, 0), mode="constant")


class _StatsAccumulator:
    def __init__(self, channels: int) -> None:
        self.channels = channels
        self.count = 0
        self.total = np.zeros(channels, dtype=np.float64)
        self.total_square = np.zeros(channels, dtype=np.float64)

    def update(self, features: np.ndarray) -> None:
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.channels:
            raise ValueError("feature statistics shape mismatch")
        self.count += values.shape[0]
        self.total += values.sum(axis=0, dtype=np.float64)
        self.total_square += np.square(values, dtype=np.float64).sum(axis=0)

    def finish(self, config: FrontendConfig, manifest_sha256: str) -> FrontendStats:
        if self.count <= 0:
            raise RuntimeError("cannot finish empty TRAIN frontend statistics")
        mean = self.total / self.count
        variance = np.maximum(self.total_square / self.count - np.square(mean), 0.0)
        std = np.sqrt(variance)
        if np.any(std <= 0):
            raise RuntimeError("TRAIN frontend statistics contain a zero-variance channel")
        return FrontendStats(
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
            frame_count=self.count,
            config_sha256=config.sha256(),
            train_manifest_sha256=manifest_sha256,
        )


class _ShardWriter:
    def __init__(self, directory: Path, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError("shard size must be positive")
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.shard_index = -1
        self.handle = None
        self.current_bytes = 0
        self.current_frames = 0
        self.paths: list[Path] = []

    def _open_next(self) -> None:
        if self.handle is not None:
            self.handle.flush()
            self.handle.close()
        self.shard_index += 1
        path = self.directory / f"features-{self.shard_index:04d}.f16"
        if path.exists():
            raise RuntimeError(f"refusing to overwrite existing cache shard: {path}")
        self.handle = path.open("xb")
        self.paths.append(path)
        self.current_bytes = 0
        self.current_frames = 0

    def append(self, features: np.ndarray) -> tuple[str, int, int]:
        values = np.asarray(features, dtype="<f2", order="C")
        if values.ndim != 2 or values.shape[1] != 40 or values.shape[0] <= 0:
            raise ValueError("cache shard accepts non-empty [T,40] features")
        payload_bytes = values.nbytes
        if self.handle is None or (self.current_bytes and self.current_bytes + payload_bytes > self.max_bytes):
            self._open_next()
        assert self.handle is not None
        offset = self.current_frames
        self.handle.write(values.tobytes(order="C"))
        self.current_bytes += payload_bytes
        self.current_frames += values.shape[0]
        return self.paths[-1].name, offset, values.shape[0]

    def close(self) -> list[Path]:
        if self.handle is not None:
            self.handle.flush()
            self.handle.close()
            self.handle = None
        return list(self.paths)


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        value = json.loads(line)
        if not isinstance(value, dict):
            raise RuntimeError(f"JSONL row is not an object: {path}:{line_number}")
        rows.append(value)
    return rows


def build_feature_cache(
    *,
    split: str,
    manifest_path: str | Path,
    audio_dir: str | Path,
    output_dir: str | Path,
    representation: RepresentationConfig,
    frontend_config: FrontendConfig | None = None,
    train_stats_path: str | Path | None = None,
    shard_mib: int = 1_024,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    if split not in ALLOWED_DEVELOPMENT_SPLITS:
        raise ValueError("feature cache can materialize TRAIN/DEV only; TEST is sealed")
    manifest = Path(manifest_path)
    rows = read_jsonl(manifest)
    if not rows or {str(row["source_split"]) for row in rows} != {split}:
        raise RuntimeError(f"manifest does not contain exactly split={split}")
    ids = [str(row["utterance_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("manifest utterance IDs are not unique")
    config = frontend_config or FrontendConfig()
    frontend = LogMelFrontend(config)
    manifest_sha = sha256_file(manifest)
    output = Path(output_dir)
    split_output = output / split
    if split_output.exists() and any(split_output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty feature cache: {split_output}")
    output.mkdir(parents=True, exist_ok=True)
    if split == "dev":
        if train_stats_path is None:
            raise ValueError("DEV cache requires an existing TRAIN-only stats path")
        stats_path = Path(train_stats_path)
        stats = FrontendStats.load(stats_path, config)
    writer = _ShardWriter(output / split, shard_mib * 1024 * 1024)
    stats_accumulator = _StatsAccumulator(config.n_mels) if split == "train" else None
    audio_root = Path(audio_dir)
    index_rows: list[dict[str, object]] = []
    total_frames = 0
    started = time.monotonic()
    try:
        for index, row in enumerate(rows, 1):
            path = audio_root / str(row["audio_filename"])
            waveform, header = _read_pcm16_mono(path)
            if int(header["frame_count"]) != int(row["frame_count"]):
                raise RuntimeError(f"manifest/WAV frame mismatch: {path}")
            represented = represent_waveform(waveform, representation)
            features = frontend(represented, 16_000, normalize=False)
            if stats_accumulator is not None:
                stats_accumulator.update(features)
            shard, offset, frame_count = writer.append(features)
            total_frames += frame_count
            index_rows.append(
                {
                    **row,
                    "feature_shard": shard,
                    "feature_offset_frames": offset,
                    "feature_frames": frame_count,
                    "represented_samples": represented.size,
                    "represented_duration_seconds": represented.size / 16_000.0,
                }
            )
            if progress is not None and (index % 2_000 == 0 or index == len(rows)):
                progress(f"{split.upper()} feature cache {index}/{len(rows)}")
    finally:
        shard_paths = writer.close()

    index_path = output / split / "index.jsonl"
    write_jsonl(index_path, index_rows)
    if split == "train":
        assert stats_accumulator is not None
        stats = stats_accumulator.finish(config, manifest_sha)
        stats_path = output.parent / "frontend_stats" / "train_logmel_stats.npz"
        stats.save(
            stats_path,
            scope="Mobvoi official TRAIN positives+FREETEXT only",
            representation=representation.as_dict(),
            utterances=len(rows),
        )
    else:
        assert train_stats_path is not None

    shard_summary = [
        {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in shard_paths
    ]
    wall_time_seconds = time.monotonic() - started
    summary = {
        "split": split,
        "utterances": len(rows),
        "total_frames": total_frames,
        "build_wall_time_seconds": wall_time_seconds,
        "build_utterances_per_second": len(rows) / max(wall_time_seconds, 1e-9),
        "storage_dtype": "float16 raw log-Mel; normalization applied on load",
        "frontend_config": asdict(config),
        "frontend_config_sha256": config.sha256(),
        "representation": representation.as_dict(),
        "manifest_path": str(manifest),
        "manifest_sha256": manifest_sha,
        "index_sha256": sha256_file(index_path),
        "train_stats_path": str(stats_path),
        "train_stats_sha256": sha256_file(stats_path),
        "train_stats_manifest_sha256": stats.train_manifest_sha256,
        "shards": shard_summary,
        "test_materialized": False,
    }
    write_json(output / split / "summary.json", summary)
    return summary


class FeatureCache:
    def __init__(
        self,
        cache_root: str | Path,
        split: str,
        stats: FrontendStats,
        frontend_config: FrontendConfig | None = None,
    ) -> None:
        if split not in ALLOWED_DEVELOPMENT_SPLITS:
            raise ValueError("FeatureCache exposes TRAIN/DEV only")
        self.root = Path(cache_root)
        self.split = split
        self.rows = read_jsonl(self.root / split / "index.jsonl")
        self.config = frontend_config or FrontendConfig()
        self.stats = stats
        if stats.config_sha256 != self.config.sha256():
            raise ValueError("cache stats/frontend mismatch")
        self.frontend = LogMelFrontend(self.config, stats)
        self._shards: dict[str, np.memmap] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def row(self, index: int) -> dict[str, object]:
        return self.rows[index]

    def features(self, index: int) -> np.ndarray:
        row = self.rows[index]
        name = str(row["feature_shard"])
        if name not in self._shards:
            path = self.root / self.split / name
            values = np.memmap(path, mode="r", dtype="<f2")
            if values.size % 40:
                raise RuntimeError(f"feature shard byte shape is invalid: {path}")
            self._shards[name] = values.reshape(-1, 40)
        shard = self._shards[name]
        offset = int(row["feature_offset_frames"])
        length = int(row["feature_frames"])
        raw = np.asarray(shard[offset : offset + length], dtype=np.float32)
        return np.ascontiguousarray(self.frontend.apply_normalization(raw), dtype=np.float32)


def cache_identity_sha256(summary: dict[str, object]) -> str:
    payload = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
