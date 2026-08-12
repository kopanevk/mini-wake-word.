#!/usr/bin/env python3
"""Render a small waveform/raw/normalized log-Mel sanity panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.data import (  # noqa: E402
    FROZEN_MANIFEST_SHA256,
    cached_audio_path,
    load_golos_metadata,
    load_wav,
    verify_frozen_manifests,
)
from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    parser.add_argument("--stats", type=Path, default=ROOT / "artifacts" / "frontend" / "train_logmel_stats.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "frontend" / "sanity.png")
    parser.add_argument("--summary", type=Path, default=ROOT / "artifacts" / "frontend" / "sanity_summary.json")
    return parser.parse_args()


def is_positive(row: dict) -> bool:
    return "алиса" in str(row.get("transcription") or "").lower().split()


def spectrogram_image(features: np.ndarray, width: int, height: int) -> Image.Image:
    values = np.asarray(features, dtype=np.float32).T
    low, high = np.percentile(values, [2.0, 98.0])
    scaled = np.clip((values - low) / max(float(high - low), 1e-6), 0.0, 1.0)
    red = np.clip(1.7 * scaled, 0.0, 1.0)
    green = np.clip(1.7 * scaled - 0.45, 0.0, 1.0)
    blue = np.clip(1.7 * scaled - 1.05, 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=-1)
    image = Image.fromarray(np.asarray(rgb[::-1] * 255.0, dtype=np.uint8), mode="RGB")
    return image.resize((width, height), resample=Image.Resampling.NEAREST)


def draw_waveform(draw: ImageDraw.ImageDraw, waveform: np.ndarray, box: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = box
    width = right - left
    mono = waveform.mean(axis=0)
    display_scale = max(float(np.max(np.abs(mono))), 1e-8)
    sample_indices = np.linspace(0, mono.size - 1, width).astype(np.int64)
    samples = np.clip(mono[sample_indices] / display_scale, -1.0, 1.0)
    center = (top + bottom) / 2
    amplitude = (bottom - top) * 0.46
    points = [(left + index, center - float(value) * amplitude) for index, value in enumerate(samples)]
    draw.line(points, fill=(29, 102, 72), width=1)
    draw.line([(left, center), (right, center)], fill=(190, 198, 193), width=1)


def main() -> None:
    args = parse_args()
    manifests = verify_frozen_manifests(ROOT / "data" / "splits")
    metadata = load_golos_metadata(ROOT / "cache" / "golos")
    config = FrontendConfig()
    stats = FrontendStats.load(args.stats, config)
    if stats.train_manifest_sha256 != FROZEN_MANIFEST_SHA256["train_ids.txt"]:
        raise RuntimeError("statistics artifact does not belong to the frozen TRAIN manifest")
    raw_frontend = LogMelFrontend(config)
    normalized_frontend = LogMelFrontend(config, stats)

    train_ids = manifests["train_ids.txt"]
    positive_id = next(utterance_id for utterance_id in train_ids if is_positive(metadata[utterance_id]))
    negative_id = next(utterance_id for utterance_id in train_ids if not is_positive(metadata[utterance_id]))
    confusable_id = manifests["confusable_ids.txt"][0]
    selections = [
        ("TRAIN positive", positive_id),
        ("TRAIN ordinary negative", negative_id),
    ]
    confusable_path = cached_audio_path(args.audio_cache, metadata[confusable_id])
    if confusable_path.exists():
        selections.append(("held-out confusable", confusable_id))

    width = 1_200
    panel_width = 1_080
    sample_height = 450
    canvas = Image.new("RGB", (width, 70 + sample_height * len(selections)), color=(247, 249, 247))
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 20), "MiniWakeWord Phase 1B frontend sanity", fill=(20, 35, 27))
    summaries = []
    for sample_index, (label, utterance_id) in enumerate(selections):
        row = metadata[utterance_id]
        path = cached_audio_path(args.audio_cache, row)
        if not path.exists():
            raise FileNotFoundError(f"sanity audio is not cached: {utterance_id}: {path}")
        waveform, sample_rate = load_wav(path)
        raw = raw_frontend(waveform, sample_rate, normalize=False)
        normalized = normalized_frontend(waveform, sample_rate, normalize=True)
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(normalized)):
            raise RuntimeError(f"non-finite frontend output for {utterance_id}")
        top = 70 + sample_index * sample_height
        draw.text(
            (30, top + 8),
            f"{label} | {utterance_id} | {waveform.shape[1] / sample_rate:.3f}s | {raw.shape}",
            fill=(20, 35, 27),
        )
        draw.text((30, top + 38), "waveform (display peak-normalized)", fill=(75, 85, 78))
        draw_waveform(draw, waveform, (90, top + 35, 90 + panel_width, top + 125))
        draw.text((30, top + 145), "raw log-Mel", fill=(75, 85, 78))
        canvas.paste(spectrogram_image(raw, panel_width, 110), (90, top + 140))
        draw.text((30, top + 275), "normalized", fill=(75, 85, 78))
        canvas.paste(spectrogram_image(normalized, panel_width, 110), (90, top + 270))
        summaries.append(
            {
                "label": label,
                "utterance_id": utterance_id,
                "source_split": row["split"],
                "transcription": row["transcription"],
                "duration_seconds": waveform.shape[1] / sample_rate,
                "source_sample_rate": sample_rate,
                "waveform_shape": list(waveform.shape),
                "raw_logmel_shape": list(raw.shape),
                "normalized_logmel_shape": list(normalized.shape),
                "finite": True,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    args.summary.write_text(
        json.dumps(
            {
                "figure": str(args.output.relative_to(ROOT)),
                "stats": str(args.stats.relative_to(ROOT)),
                "note": "Visual frontend sanity only; no class-separability conclusion is made.",
                "confusable_included": confusable_path.exists(),
                "confusable_note": (
                    "Included because the held-out WAV was already cached."
                    if confusable_path.exists()
                    else "Omitted because the held-out WAV was not locally cached; no extra evaluation audio was downloaded."
                ),
                "samples": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"wrote {args.output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
