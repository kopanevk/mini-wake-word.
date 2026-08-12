#!/usr/bin/env python3
"""Download/cache frozen TRAIN audio and build channel-wise log-Mel statistics."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.data import (  # noqa: E402
    FROZEN_MANIFEST_SHA256,
    cached_audio_path,
    ensure_cached_audio,
    load_golos_metadata,
    load_wav,
    refresh_audio_asset_urls,
    verify_frozen_manifests,
)
from miniwakeword.frontend import FRONTEND_IMPLEMENTATION_VERSION, FrontendConfig, LogMelFrontend  # noqa: E402
from miniwakeword.stats import ChannelStatsAccumulator, normalized_moment_check  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="parallel download workers")
    parser.add_argument("--no-download", action="store_true", help="require all TRAIN WAV files to be cached")
    parser.add_argument("--skip-verification", action="store_true", help="skip the second normalized TRAIN pass")
    parser.add_argument(
        "--audio-cache",
        type=Path,
        default=ROOT / "cache" / "frontend_audio",
        help="ignored raw-audio cache",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "frontend" / "train_logmel_stats.npz",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    config = FrontendConfig()
    manifests = verify_frozen_manifests(ROOT / "data" / "splits")
    train_ids = manifests["train_ids.txt"]
    metadata = load_golos_metadata(ROOT / "cache" / "golos")
    missing_ids = [utterance_id for utterance_id in train_ids if utterance_id not in metadata]
    if missing_ids:
        raise RuntimeError(f"TRAIN IDs missing from metadata: {missing_ids[:3]}")

    uncached_rows = [
        metadata[utterance_id]
        for utterance_id in train_ids
        if not cached_audio_path(args.audio_cache, metadata[utterance_id]).exists()
    ]
    if uncached_rows and not args.no_download:
        print(f"refreshing signed URLs for {len(uncached_rows)} uncached TRAIN utterances", flush=True)
        page_count = refresh_audio_asset_urls(uncached_rows)
        print(f"refreshed {page_count} dataset pages", flush=True)

    def cache_one(utterance_id: str) -> tuple[str, Path]:
        row = metadata[utterance_id]
        return utterance_id, ensure_cached_audio(row, args.audio_cache, allow_download=not args.no_download)

    cached_paths: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(cache_one, utterance_id): utterance_id for utterance_id in train_ids}
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            utterance_id, path = future.result()
            cached_paths[utterance_id] = path
            if completed % 250 == 0 or completed == len(futures):
                print(f"audio cache: {completed}/{len(futures)}", flush=True)

    frontend = LogMelFrontend(config)
    accumulator = ChannelStatsAccumulator(config.n_mels)
    total_audio_seconds = 0.0
    observed_sample_rates: set[int] = set()
    for index, utterance_id in enumerate(train_ids, 1):
        row = metadata[utterance_id]
        waveform, sample_rate = load_wav(cached_paths[utterance_id])
        duration = waveform.shape[1] / sample_rate
        if not np.isclose(duration, float(row["duration"]), atol=1e-6, rtol=0):
            raise RuntimeError(f"duration mismatch for {utterance_id}: {duration} != {row['duration']}")
        features = frontend(waveform, sample_rate, normalize=False)
        accumulator.update(features)
        total_audio_seconds += duration
        observed_sample_rates.add(sample_rate)
        if index % 250 == 0 or index == len(train_ids):
            print(f"raw log-Mel: {index}/{len(train_ids)}", flush=True)

    train_manifest_hash = FROZEN_MANIFEST_SHA256["train_ids.txt"]
    source_revisions = sorted({str(metadata[utterance_id]["revision"]) for utterance_id in train_ids})
    stats = accumulator.finalize(config, train_manifest_hash)
    stats.save(
        args.output,
        stats_version="phase1b-v1",
        frontend_implementation=FRONTEND_IMPLEMENTATION_VERSION,
        config_json=config.canonical_json(),
        train_utterance_count=len(train_ids),
        total_audio_seconds=total_audio_seconds,
        sample_rates=sorted(observed_sample_rates),
        source="bond005/sberdevices_golos_100h_farfield",
        source_revisions=source_revisions,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
    )

    verification: dict[str, float | int] | None = None
    if not args.skip_verification:
        normalized_frontend = LogMelFrontend(config, stats)

        def waveform_loader(utterance_id: str) -> tuple[np.ndarray, int]:
            return load_wav(cached_paths[utterance_id])

        verification = normalized_moment_check(train_ids, waveform_loader, normalized_frontend)
        if verification["max_abs_channel_mean"] > 2e-5:
            raise RuntimeError(f"normalized TRAIN mean check failed: {verification}")
        if verification["max_abs_channel_std_minus_one"] > 2e-5:
            raise RuntimeError(f"normalized TRAIN std check failed: {verification}")

    result = {
        "artifact": str(args.output.relative_to(ROOT)),
        "artifact_size_bytes": args.output.stat().st_size,
        "train_manifest_sha256": train_manifest_hash,
        "train_utterances": len(train_ids),
        "train_audio_hours": total_audio_seconds / 3600.0,
        "feature_frames": stats.frame_count,
        "mean_shape": list(stats.mean.shape),
        "std_shape": list(stats.std.shape),
        "mean_finite": bool(np.all(np.isfinite(stats.mean))),
        "std_finite": bool(np.all(np.isfinite(stats.std))),
        "observed_sample_rates": sorted(observed_sample_rates),
        "source_revisions": source_revisions,
        "frontend_implementation": FRONTEND_IMPLEMENTATION_VERSION,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "config": json.loads(config.canonical_json()),
        "normalized_train_verification": verification,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
