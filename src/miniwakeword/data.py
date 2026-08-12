"""Minimal frozen-manifest and WAV access helpers for Phase 1B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

import numpy as np


FROZEN_MANIFEST_SHA256 = {
    "train_ids.txt": "9901b365208a7384caaf40094b1349b0759b6bab901c0960d5df3ae2939a720e",
    "val_ids.txt": "6f0b3a755a04401c55342ebed82469d22db1d44be42a3c8901e362a445db3912",
    "test_positive_ids.txt": "d8aab21b75342127e29c587e869261a70da846552149ffdd1da97d9eb914480c",
    "fa_negative_ids.txt": "aa2a550a658cc91377789672d1f5bbe1fe334c2e3ca912fb8c1729d634e4ddc4",
    "confusable_ids.txt": "78c4f6fa00cafb7409f1488307ae508e8b1dcc66b1554c8c0abbb4d653ddefde",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: str | Path) -> list[str]:
    ids = Path(path).read_text(encoding="utf-8").splitlines()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"manifest is empty or contains duplicate IDs: {path}")
    return ids


def verify_frozen_manifests(split_dir: str | Path) -> dict[str, list[str]]:
    directory = Path(split_dir)
    manifests: dict[str, list[str]] = {}
    for filename, expected_hash in FROZEN_MANIFEST_SHA256.items():
        path = directory / filename
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"frozen manifest changed: {path} ({actual_hash} != {expected_hash})")
        manifests[filename] = read_manifest(path)
    names = list(manifests)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = set(manifests[left]) & set(manifests[right])
            if overlap:
                raise RuntimeError(f"frozen manifests overlap: {left}/{right}: {sorted(overlap)[:3]}")
    return manifests


def load_golos_metadata(cache_dir: str | Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in sorted(Path(cache_dir).glob("farfield_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            utterance_id = row["utterance_id"]
            if utterance_id in rows:
                raise RuntimeError(f"duplicate metadata ID: {utterance_id}")
            rows[utterance_id] = row
    return rows


def cached_audio_path(audio_cache_dir: str | Path, row: dict) -> Path:
    return Path(audio_cache_dir) / row["split"] / f"{row['row_index']:06d}.wav"


def _request_bytes(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "MiniWakeWord-Phase1B/1.0"})
    last_error: Exception | None = None
    for attempt in range(10):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code == 429:
                retry_after = error.headers.get("Retry-After")
                delay = int(retry_after) if retry_after and retry_after.isdigit() else 30
                time.sleep(min(delay, 45))
                continue
            if error.code not in {408, 429} and error.code < 500:
                break
            time.sleep(min(2**attempt, 20))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"failed to download {url}: {last_error}")


def _fresh_audio_url(row: dict) -> str:
    payload = json.loads(_request_bytes(row["audio_reference"], timeout=60))
    return payload["rows"][0]["row"]["audio"][0]["src"]


def refresh_audio_asset_urls(rows: list[dict], page_size: int = 100, request_delay: float = 0.4) -> int:
    """Refresh expiring dataset-server URLs in pages without widening the audio scope."""
    if page_size <= 0 or page_size > 100:
        raise ValueError("page_size must be in [1, 100]")
    if request_delay < 0:
        raise ValueError("request_delay must be non-negative")
    groups: dict[tuple[str, str, str, int], list[dict]] = {}
    for row in rows:
        page_offset = (int(row["row_index"]) // page_size) * page_size
        key = (row["source"], row["config"], row["split"], page_offset)
        groups.setdefault(key, []).append(row)

    for (source, config, split, page_offset), selected_rows in sorted(groups.items()):
        query = urllib.parse.urlencode(
            {
                "dataset": source,
                "config": config,
                "split": split,
                "offset": page_offset,
                "length": page_size,
            }
        )
        payload = json.loads(_request_bytes(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60))
        page_assets = {
            int(item["row_idx"]): item["row"]["audio"][0]["src"]
            for item in payload["rows"]
        }
        for row in selected_rows:
            row_index = int(row["row_index"])
            if row_index not in page_assets:
                raise RuntimeError(f"refreshed page omitted row {source}/{split}/{row_index}")
            asset_url = page_assets[row_index]
            revision = str(row.get("revision") or "")
            if revision and revision not in asset_url:
                raise RuntimeError(f"dataset revision changed for {source}/{split}/{row_index}")
            row["audio_asset_url"] = asset_url
        if request_delay:
            time.sleep(request_delay)
    return len(groups)


def ensure_cached_audio(row: dict, audio_cache_dir: str | Path, allow_download: bool = True) -> Path:
    destination = cached_audio_path(audio_cache_dir, row)
    if destination.exists():
        return destination
    if not allow_download:
        raise FileNotFoundError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = _request_bytes(row["audio_asset_url"])
    except RuntimeError:
        data = _request_bytes(_fresh_audio_url(row))
    if not data.startswith(b"RIFF") or b"WAVE" not in data[:16]:
        raise RuntimeError(f"download is not a WAV file: {row['utterance_id']}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".wav.tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
    temporary.replace(destination)
    return destination


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        sample_width = handle.getsampwidth()
        frame_count = handle.getnframes()
        raw = handle.readframes(frame_count)
    if sample_width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        bytes3 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        packed = bytes3[:, 0].astype(np.int32) | (bytes3[:, 1].astype(np.int32) << 8) | (bytes3[:, 2].astype(np.int32) << 16)
        signed = np.where(packed & 0x800000, packed - 0x1000000, packed)
        values = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM sample width: {sample_width}")
    if values.size != frame_count * channels:
        raise RuntimeError(f"invalid WAV payload length: {path}")
    waveform = values.reshape(frame_count, channels).T
    return np.ascontiguousarray(waveform, dtype=np.float32), sample_rate


def wav_header_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()
