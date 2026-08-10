#!/usr/bin/env python3
"""Remote-first Phase 0 data audit for the Russian wake word ``алиса``.

The script uses only the Python standard library.  It downloads transcript rows
through the Hugging Face Dataset Viewer, reads only small WAV header ranges to
obtain exact durations, and audits the MSWC metadata/split archives without
downloading MSWC audio.

Typical full refresh:

    SSL_CERT_FILE=/etc/ssl/cert.pem python3 scripts/data_audit.py \
        --refresh --download-spotcheck

Subsequent runs reuse ``cache/`` and regenerate every file under ``reports/``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import html
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import ssl
import statistics
import struct
import tarfile
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SPOTCHECK_DIR = ROOT / "artifacts" / "audio_spotcheck"

TARGET = "алиса"
REQUESTED_VARIANTS = [
    "алиса",
    "алисе",
    "алису",
    "алисы",
    "алисой",
    "алисою",
    "лиса",
    "лариса",
    "анфиса",
    "алексей",
]
ASSISTANT_NAMES = {
    "алекса",
    "афина",
    "джой",
    "маруся",
    "салют",
    "сбер",
    "сири",
    "google",
    "гугл",
}

HF_SOURCES = [
    {
        "source": "bond005/sberdevices_golos_100h_farfield",
        "revision": "c93949f7140beef4adc404e7b54841e957f81c54",
        "domain": "farfield",
        "config": "default",
        "splits": {"train": 9570, "validation": 933, "test": 1916},
    },
    {
        "source": "bond005/sberdevices_golos_10h_crowd",
        "revision": "e634b6b810e4d30c81b4c6d8262379fe8b9f708c",
        "domain": "crowd",
        "config": "default",
        "splits": {"train": 7993, "validation": 793, "test": 9994},
    },
]

MSWC_METADATA_URL = "https://mswc.mlcommons-storage.org/metadata.json.gz"
MSWC_SPLITS_URL = "https://mswc.mlcommons-storage.org/splits/ru.tar.gz"
MSWC_METADATA_SIZE = 107_754_307
MSWC_SPLITS_SIZE = 26_170_935

USER_AGENT = "MiniWakeWord-Phase0-Audit/1.0"
SSL_CONTEXT = ssl.create_default_context()


def log(message: str) -> None:
    print(message, flush=True)


def normalize_text(text: str | None) -> str:
    """NFKC, lowercase, Unicode punctuation to spaces, collapsed whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def quantile(values: list[float], p: float) -> float | None:
    """Linear interpolation, equivalent to common type-7 quantiles."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * p
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - index) + ordered[high] * (index - low)


def descriptive(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "total_seconds": sum(values),
        "total_hours": sum(values) / 3600.0,
        "mean_seconds": statistics.fmean(values) if values else None,
        "median_seconds": statistics.median(values) if values else None,
        "p5_seconds": quantile(values, 0.05),
        "p25_seconds": quantile(values, 0.25),
        "p75_seconds": quantile(values, 0.75),
        "p95_seconds": quantile(values, 0.95),
    }


def stable_row_reference(source: str, split: str, row_index: int) -> str:
    dataset = urllib.parse.quote(source, safe="")
    return (
        "https://datasets-server.huggingface.co/rows?"
        f"dataset={dataset}&config=default&split={split}&offset={row_index}&length=1"
    )


def _request(url: str, *, headers: dict[str, str] | None = None, timeout: int = 60) -> bytes:
    request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    request = urllib.request.Request(url, headers=request_headers)
    last_error: Exception | None = None
    for attempt in range(10):
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                delay = int(retry_after) if retry_after and retry_after.isdigit() else 30
                time.sleep(min(delay, 45))
                continue
            if 500 <= exc.code < 600 and attempt < 9:
                time.sleep(min(2**attempt, 20))
                continue
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            if attempt == 9:
                break
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"GET failed after retries: {url}: {last_error}")


def fetch_json(url: str) -> dict:
    return json.loads(_request(url).decode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, output.getvalue())


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def hf_rows_url(source: str, split: str, offset: int, length: int = 100) -> str:
    return (
        "https://datasets-server.huggingface.co/rows?"
        f"dataset={urllib.parse.quote(source, safe='')}&config=default&split={split}"
        f"&offset={offset}&length={length}"
    )


def fetch_hf_rows(source: dict, split: str, workers: int, refresh_pages: bool = False) -> list[dict]:
    count = source["splits"][split]
    offsets = list(range(0, count, 100))

    def fetch_page(offset: int) -> list[dict]:
        page_cache = CACHE / "golos" / "pages" / f"{source['domain']}_{split}_{offset:07d}.json"
        if page_cache.exists() and not refresh_pages:
            return json.loads(page_cache.read_text(encoding="utf-8"))
        payload = fetch_json(hf_rows_url(source["source"], split, offset))
        page: list[dict] = []
        for item in payload["rows"]:
            row_index = int(item["row_idx"])
            row = item["row"]
            audio_cell = row.get("audio") or []
            asset_url = audio_cell[0].get("src") if audio_cell else None
            page.append(
                {
                    "source": source["source"],
                    "revision": source["revision"],
                    "domain": source["domain"],
                    "config": source["config"],
                    "split": split,
                    "row_index": row_index,
                    "utterance_id": f"{source['domain']}:{split}:{row_index}",
                    "transcription": row["transcription"],
                    "audio_asset_url": asset_url,
                    "audio_reference": stable_row_reference(source["source"], split, row_index),
                }
            )
        write_json(page_cache, page)
        return page

    pages: dict[int, list[dict]] = {}
    # Dataset Viewer rate-limits bursty clients; four page requests in flight is
    # deliberately conservative. WAV-header requests use a separate pool later.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as executor:
        future_map = {executor.submit(fetch_page, offset): offset for offset in offsets}
        for future in concurrent.futures.as_completed(future_map):
            offset = future_map[future]
            pages[offset] = future.result()
    rows = [row for offset in offsets for row in pages[offset]]
    if len(rows) != count:
        raise RuntimeError(f"Expected {count} rows for {source['domain']}/{split}, got {len(rows)}")
    if [row["row_index"] for row in rows] != list(range(count)):
        raise RuntimeError(f"Non-contiguous Dataset Viewer indices for {source['domain']}/{split}")
    return rows


def parse_wav_header(data: bytes) -> dict:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE header")
    position = 12
    fmt: tuple[int, int, int, int, int, int] | None = None
    data_size: int | None = None
    data_offset: int | None = None
    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        chunk_size = struct.unpack_from("<I", data, position + 4)[0]
        payload_position = position + 8
        if chunk_id == b"fmt " and payload_position + 16 <= len(data):
            fmt = struct.unpack_from("<HHIIHH", data, payload_position)
        elif chunk_id == b"data":
            data_size = chunk_size
            data_offset = payload_position
            break
        position = payload_position + chunk_size + (chunk_size % 2)
    if fmt is None or data_size is None:
        raise ValueError("fmt/data chunks not present in fetched header range")
    audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample = fmt
    if byte_rate <= 0:
        raise ValueError("invalid WAV byte rate")
    return {
        "duration": data_size / byte_rate,
        "sample_rate": sample_rate,
        "channels": channels,
        "bits_per_sample": bits_per_sample,
        "audio_format": audio_format,
        "byte_rate": byte_rate,
        "data_bytes": data_size,
        "data_offset": data_offset,
        "block_align": block_align,
    }


def _duration_worker(rows: list[dict]) -> list[tuple[int, dict]]:
    """Use one persistent HTTPS connection for one shard of WAV headers."""
    results: list[tuple[int, dict]] = []
    connection: http.client.HTTPSConnection | None = None

    def connect(host: str) -> http.client.HTTPSConnection:
        return http.client.HTTPSConnection(host, timeout=45, context=SSL_CONTEXT)

    for row in rows:
        url = row.get("audio_asset_url")
        if not url:
            raise RuntimeError(f"Missing audio asset URL for {row['utterance_id']}")
        parsed = urllib.parse.urlsplit(url)
        request_path = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, ""))
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                if connection is None:
                    connection = connect(parsed.netloc)
                connection.request(
                    "GET",
                    request_path,
                    headers={"Range": "bytes=0-511", "User-Agent": USER_AGENT, "Connection": "keep-alive"},
                )
                response = connection.getresponse()
                header = response.read()
                if response.status not in (200, 206):
                    raise RuntimeError(f"HTTP {response.status}")
                try:
                    metadata = parse_wav_header(header)
                except ValueError:
                    connection.close()
                    connection = connect(parsed.netloc)
                    connection.request(
                        "GET",
                        request_path,
                        headers={"Range": "bytes=0-4095", "User-Agent": USER_AGENT},
                    )
                    response = connection.getresponse()
                    header = response.read()
                    if response.status not in (200, 206):
                        raise RuntimeError(f"HTTP {response.status}")
                    metadata = parse_wav_header(header)
                results.append((row["row_index"], metadata))
                break
            except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
                last_error = exc
                if connection is not None:
                    connection.close()
                connection = None
                if attempt == 5:
                    raise RuntimeError(f"WAV header failed for {row['utterance_id']}: {last_error}")
                time.sleep(min(2**attempt, 8))
    if connection is not None:
        connection.close()
    return results


def add_wav_durations(rows: list[dict], workers: int) -> None:
    shards = [[] for _ in range(max(1, workers))]
    for index, row in enumerate(rows):
        shards[index % len(shards)].append(row)
    duration_by_index: dict[int, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as executor:
        futures = [executor.submit(_duration_worker, shard) for shard in shards if shard]
        for future in concurrent.futures.as_completed(futures):
            duration_by_index.update(future.result())
    if len(duration_by_index) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} WAV headers, got {len(duration_by_index)}")
    for row in rows:
        row.update(duration_by_index[row["row_index"]])


def load_or_fetch_golos(refresh: bool, workers: int) -> list[dict]:
    all_rows: list[dict] = []
    for source in HF_SOURCES:
        for split in source["splits"]:
            path = CACHE / "golos" / f"{source['domain']}_{split}.jsonl"
            if path.exists() and not refresh:
                rows = read_jsonl(path)
                if len(rows) != source["splits"][split] or any(row.get("duration") is None for row in rows):
                    raise RuntimeError(f"Invalid/incomplete cache: {path}; rerun with --refresh")
                log(f"cache: {source['domain']}/{split}: {len(rows)} rows")
            else:
                log(f"fetch rows: {source['domain']}/{split}")
                rows = fetch_hf_rows(source, split, workers, refresh_pages=refresh)
                log(f"fetch WAV headers: {source['domain']}/{split}: {len(rows)} range requests")
                add_wav_durations(rows, workers)
                write_jsonl(path, rows)
            all_rows.extend(rows)
    return all_rows


def ensure_download(url: str, path: Path, expected_size: int, refresh: bool) -> None:
    if path.exists() and path.stat().st_size == expected_size and not refresh:
        return
    data = _request(url, timeout=180)
    if len(data) != expected_size:
        raise RuntimeError(f"Unexpected size for {url}: expected {expected_size}, got {len(data)}")
    atomic_write_bytes(path, data)


def extract_mswc_language(metadata_path: Path, language_id: str = "ru") -> dict:
    """Extract one top-level object without materializing the 753 MB JSON."""
    marker = f'"{language_id}": {{'.encode("utf-8")
    overlap = b""
    with gzip.open(metadata_path, "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                raise KeyError(f"Language id {language_id!r} not found")
            combined = overlap + chunk
            marker_pos = combined.find(marker)
            if marker_pos < 0:
                overlap = combined[-(len(marker) - 1) :]
                continue
            object_start = marker_pos + marker.rfind(b"{")
            capture = bytearray(combined[object_start:])
            break

        depth = 0
        in_string = False
        escaped = False
        scanned = 0
        while True:
            while scanned < len(capture):
                byte = capture[scanned]
                if in_string:
                    if escaped:
                        escaped = False
                    elif byte == 92:
                        escaped = True
                    elif byte == 34:
                        in_string = False
                else:
                    if byte == 34:
                        in_string = True
                    elif byte == 123:
                        depth += 1
                    elif byte == 125:
                        depth -= 1
                        if depth == 0:
                            return json.loads(bytes(capture[: scanned + 1]))
                scanned += 1
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                raise ValueError(f"Unterminated JSON object for language id {language_id!r}")
            capture.extend(chunk)


def read_mswc_splits(path: Path) -> tuple[dict[str, collections.Counter], dict[str, list[str]], dict]:
    split_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: dict[str, list[str]] = collections.defaultdict(list)
    speakers_by_split: dict[str, set[str]] = collections.defaultdict(set)
    total_rows = 0
    invalid_rows = 0
    with tarfile.open(path, "r:gz") as archive:
        member = archive.extractfile("ru_splits.csv")
        if member is None:
            raise RuntimeError("ru_splits.csv missing from MSWC split archive")
        wrapper = io.TextIOWrapper(member, encoding="utf-8", newline="")
        for row in csv.DictReader(wrapper):
            total_rows += 1
            word = unicodedata.normalize("NFKC", row["WORD"]).lower()
            split = row["SET"].lower()
            split_counts[word][split] += 1
            if len(examples[word]) < 5:
                examples[word].append(row["LINK"])
            if row["VALID"].lower() != "true":
                invalid_rows += 1
            if row.get("SPEAKER"):
                speakers_by_split[split].add(row["SPEAKER"])
    speaker_overlap = {}
    names = sorted(speakers_by_split)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            speaker_overlap[f"{left}__{right}"] = len(speakers_by_split[left] & speakers_by_split[right])
    diagnostics = {
        "total_rows": total_rows,
        "invalid_rows": invalid_rows,
        "speaker_counts": {key: len(value) for key, value in speakers_by_split.items()},
        "speaker_overlap_counts": speaker_overlap,
    }
    return split_counts, examples, diagnostics


def load_mswc(refresh: bool) -> tuple[dict, dict[str, collections.Counter], dict[str, list[str]], dict]:
    metadata_path = CACHE / "mswc" / "metadata.json.gz"
    splits_path = CACHE / "mswc" / "ru_splits.tar.gz"
    ensure_download(MSWC_METADATA_URL, metadata_path, MSWC_METADATA_SIZE, refresh)
    ensure_download(MSWC_SPLITS_URL, splits_path, MSWC_SPLITS_SIZE, refresh)
    with gzip.open(metadata_path, "rb") as handle:
        while handle.read(8 * 1024 * 1024):
            pass
    log("MSWC metadata: gzip integrity/read pass complete")
    russian = extract_mswc_language(metadata_path, "ru")
    split_counts, examples, diagnostics = read_mswc_splits(splits_path)
    return russian, split_counts, examples, diagnostics


def annotate_golos(rows: list[dict]) -> None:
    for row in rows:
        normalized = normalize_text(row.get("transcription"))
        row_tokens = normalized.split() if normalized else []
        positions = [index for index, token in enumerate(row_tokens) if token == TARGET]
        row["normalized_transcription"] = normalized
        row["tokens"] = row_tokens
        row["target_occurrences"] = len(positions)
        row["contains_target"] = bool(positions)
        row["missing_transcription"] = row.get("transcription") is None
        row["target_first"] = bool(positions and positions[0] == 0)
        row["target_last"] = bool(positions and positions[-1] == len(row_tokens) - 1)
        row["target_middle"] = any(0 < position < len(row_tokens) - 1 for position in positions)
        if not positions:
            row["target_position"] = ""
        elif len(row_tokens) == 1:
            row["target_position"] = "only"
        elif positions[0] == 0:
            row["target_position"] = "first"
        elif positions[0] == len(row_tokens) - 1:
            row["target_position"] = "last"
        else:
            row["target_position"] = "middle"


def grouped(rows: list[dict], fields: tuple[str, ...]) -> dict[tuple, list[dict]]:
    result: dict[tuple, list[dict]] = collections.defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return dict(result)


def build_inventory(rows: list[dict]) -> list[dict]:
    inventory = []
    for (source, domain, split), group in sorted(grouped(rows, ("source", "domain", "split")).items()):
        samples = []
        for row in group[:3]:
            samples.append(
                {
                    "utterance_id": row["utterance_id"],
                    "transcription": row.get("transcription"),
                    "duration": round(row["duration"], 6),
                    "audio_reference": row["audio_reference"],
                }
            )
        inventory.append(
            {
                "source": source,
                "revision": group[0]["revision"],
                "domain": domain,
                "config": group[0]["config"],
                "split": split,
                "utterances": len(group),
                "columns_schema": "audio: Audio(16000 Hz mono); transcription: string",
                "transcription_field": "transcription",
                "duration_availability": "derived exactly from RIFF fmt/data headers via HTTP Range",
                "sample_rates": ",".join(str(value) for value in sorted({row["sample_rate"] for row in group})),
                "speaker_id_available": False,
                "session_id_available": False,
                "device_channel_metadata_available": False,
                "access_method": "Hugging Face Dataset Viewer /rows + 512-byte WAV header ranges",
                "missing_transcriptions": sum(row["missing_transcription"] for row in group),
                "metadata_examples": samples,
            }
        )
    return inventory


def build_target_metrics(rows: list[dict]) -> list[dict]:
    output = []
    for (domain, split), group in sorted(grouped(rows, ("domain", "split")).items()):
        positives = [row for row in group if row["contains_target"]]
        durations = [row["duration"] for row in positives]
        output.append(
            {
                "domain": domain,
                "split": split,
                "total_utterances": len(group),
                "missing_transcriptions": sum(row["missing_transcription"] for row in group),
                "positive_utterances": len(positives),
                "exact_occurrences": sum(row["target_occurrences"] for row in positives),
                "positive_share": len(positives) / len(group),
                "first_token_utterances": sum(row["target_first"] for row in positives),
                "middle_token_utterances": sum(row["target_middle"] for row in positives),
                "last_token_utterances": sum(row["target_last"] for row in positives),
                "multiple_occurrence_utterances": sum(row["target_occurrences"] > 1 for row in positives),
                **descriptive(durations),
            }
        )
    return output


def build_negative_metrics(rows: list[dict]) -> list[dict]:
    output = []
    for (domain, split), group in sorted(grouped(rows, ("domain", "split")).items()):
        raw_negatives = [row for row in group if not row["contains_target"]]
        known_negatives = [row for row in raw_negatives if not row["missing_transcription"]]
        raw_stats = descriptive([row["duration"] for row in raw_negatives])
        known_stats = descriptive([row["duration"] for row in known_negatives])
        output.append(
            {
                "domain": domain,
                "split": split,
                "negative_utterances_rule": len(raw_negatives),
                "missing_transcription_negatives": len(raw_negatives) - len(known_negatives),
                "usable_text_verified_negatives": len(known_negatives),
                "negative_hours_rule": raw_stats["total_hours"],
                "negative_hours": known_stats["total_hours"],
                "mean_seconds": known_stats["mean_seconds"],
                "median_seconds": known_stats["median_seconds"],
                "p5_seconds": known_stats["p5_seconds"],
                "p95_seconds": known_stats["p95_seconds"],
                "zero_fa_95pct_upper_bound_per_hour": 3 / known_stats["total_hours"] if known_stats["total_hours"] else None,
            }
        )
    return output


def build_fa_table(negative_metrics: list[dict]) -> list[dict]:
    output = []
    by_domain: dict[str, list[dict]] = collections.defaultdict(list)
    for row in negative_metrics:
        by_domain[row["domain"]].append(row)
        hours = row["negative_hours"]
        output.append(
            {
                "corpus_domain_split": f"Golos HF/{row['domain']}/{row['split']}",
                "domain": row["domain"],
                "split": row["split"],
                "negative_hours": hours,
                "three_over_t": 3 / hours if hours else None,
                "interpretation": "0 observed FA implies only an approximate 95% upper bound of 3/T",
            }
        )
    for domain, domain_rows in sorted(by_domain.items()):
        hours = sum(row["negative_hours"] for row in domain_rows)
        output.append(
            {
                "corpus_domain_split": f"Golos HF/{domain}/all audited splits",
                "domain": domain,
                "split": "all",
                "negative_hours": hours,
                "three_over_t": 3 / hours if hours else None,
                "interpretation": "capacity only; train/validation rows must not be reused as final evaluation",
            }
        )
    return output


def build_positive_rows(rows: list[dict]) -> list[dict]:
    output = []
    for row in rows:
        if not row["contains_target"]:
            continue
        output.append(
            {
                "source": row["source"],
                "domain": row["domain"],
                "split": row["split"],
                "utterance_id": row["utterance_id"],
                "transcription": row["transcription"],
                "normalized_transcription": row["normalized_transcription"],
                "duration": round(row["duration"], 6),
                "target_position": row["target_position"],
                "target_occurrences": row["target_occurrences"],
                "audio_reference": row["audio_reference"],
            }
        )
    return sorted(output, key=lambda row: (row["domain"], row["split"], row["utterance_id"]))


def build_variant_counts(rows: list[dict]) -> list[dict]:
    output = []
    for (domain, split), group in sorted(grouped(rows, ("domain", "split")).items()):
        counter = collections.Counter(token for row in group for token in row["tokens"])
        for variant in REQUESTED_VARIANTS:
            output.append(
                {
                    "token": variant,
                    "count": counter[variant],
                    "domain": domain,
                    "split": split,
                    "is_exact_target": variant == TARGET,
                }
            )
    return output


def build_hard_negatives(rows: list[dict]) -> list[dict]:
    output = []
    for (domain, split), group in sorted(grouped(rows, ("domain", "split")).items()):
        negative_rows = [row for row in group if not row["contains_target"] and not row["missing_transcription"]]
        counter: collections.Counter[str] = collections.Counter()
        examples: dict[str, list[str]] = collections.defaultdict(list)
        for row in negative_rows:
            for token in row["tokens"]:
                counter[token] += 1
                if len(examples[token]) < 3 and row["transcription"] not in examples[token]:
                    examples[token].append(row["transcription"])
        candidates = {
            token
            for token in counter
            if token != TARGET
            and (token in REQUESTED_VARIANTS or token in ASSISTANT_NAMES or levenshtein(token, TARGET) <= 2)
        }
        for token in sorted(candidates, key=lambda value: (-counter[value], value)):
            reasons = []
            if token in REQUESTED_VARIANTS:
                reasons.append("requested lexical candidate")
            distance = levenshtein(token, TARGET)
            if distance <= 2:
                reasons.append(f"spelling Levenshtein distance={distance}; acoustic similarity not established")
            if token in ASSISTANT_NAMES:
                reasons.append("other assistant/name token observed in corpus")
            output.append(
                {
                    "token": token,
                    "count": counter[token],
                    "domain": domain,
                    "split": split,
                    "examples": " | ".join(examples[token]),
                    "reason_for_candidate": "; ".join(reasons),
                }
            )
    return output


def build_duplicate_audit(rows: list[dict]) -> tuple[list[dict], dict]:
    duplicate_rows: list[dict] = []
    summary: dict = {"within_split": {}, "cross_split": {}}
    by_domain_split = grouped(rows, ("domain", "split"))
    for (domain, split), group in sorted(by_domain_split.items()):
        transcript_map: dict[str, list[dict]] = collections.defaultdict(list)
        for row in group:
            if row["normalized_transcription"]:
                transcript_map[row["normalized_transcription"]].append(row)
        duplicates = {text: items for text, items in transcript_map.items() if len(items) > 1}
        summary["within_split"][f"{domain}/{split}"] = {
            "duplicate_transcript_groups": len(duplicates),
            "utterances_in_duplicate_groups": sum(len(items) for items in duplicates.values()),
            "extra_rows_beyond_first": sum(len(items) - 1 for items in duplicates.values()),
        }
        for text, items in duplicates.items():
            duplicate_rows.append(
                {
                    "scope": "within_split",
                    "domain": domain,
                    "splits": split,
                    "normalized_transcription": text,
                    "occurrence_count": len(items),
                    "utterance_ids": " | ".join(item["utterance_id"] for item in items[:10]),
                    "example_transcriptions": " | ".join(dict.fromkeys(item["transcription"] for item in items[:5])),
                }
            )

    for domain in sorted({row["domain"] for row in rows}):
        domain_rows = [row for row in rows if row["domain"] == domain and row["normalized_transcription"]]
        transcript_map: dict[str, list[dict]] = collections.defaultdict(list)
        for row in domain_rows:
            transcript_map[row["normalized_transcription"]].append(row)
        cross = {
            text: items
            for text, items in transcript_map.items()
            if len({item["split"] for item in items}) > 1
        }
        summary["cross_split"][domain] = {
            "transcript_groups_present_in_multiple_splits": len(cross),
            "utterances_in_cross_split_groups": sum(len(items) for items in cross.values()),
        }
        for text, items in cross.items():
            duplicate_rows.append(
                {
                    "scope": "cross_split",
                    "domain": domain,
                    "splits": " | ".join(sorted({item["split"] for item in items})),
                    "normalized_transcription": text,
                    "occurrence_count": len(items),
                    "utterance_ids": " | ".join(item["utterance_id"] for item in items[:10]),
                    "example_transcriptions": " | ".join(dict.fromkeys(item["transcription"] for item in items[:5])),
                }
            )
    summary["recording_references"] = {
        "total_rows": len(rows),
        "unique_synthetic_utterance_ids": len({row["utterance_id"] for row in rows}),
        "unique_stable_row_references": len({row["audio_reference"] for row in rows}),
        "full_corpus_audio_hashes_available": False,
        "conclusion": "same-recording duplication cannot be verified without full waveforms/original recording IDs",
    }
    return duplicate_rows, summary


def build_mswc_audit(
    russian: dict,
    split_counts: dict[str, collections.Counter],
    split_examples: dict[str, list[str]],
) -> list[dict]:
    wordcounts = russian["wordcounts"]
    filenames = russian["filenames"]
    close_words = {word for word in wordcounts if levenshtein(word, TARGET) <= 2}
    words = sorted(set(REQUESTED_VARIANTS) | close_words)
    output = []
    for word in words:
        counts = split_counts.get(word, collections.Counter())
        metadata_examples = filenames.get(word, [])[:5]
        examples = split_examples.get(word, [])[:5] or [f"{word}/{name}" for name in metadata_examples]
        output.append(
            {
                "language_id": "ru",
                "language": russian["language"],
                "keyword": word,
                "requested": word in REQUESTED_VARIANTS,
                "levenshtein_distance_to_alisa": levenshtein(word, TARGET),
                "exists": word in wordcounts,
                "clip_count": wordcounts.get(word, 0),
                "train_count": counts.get("train", 0),
                "dev_count": counts.get("dev", 0),
                "test_count": counts.get("test", 0),
                "example_filenames": " | ".join(examples),
                "source_metadata": MSWC_METADATA_URL,
            }
        )
    return output


def select_spotcheck(rows: list[dict], requested_count: int) -> list[dict]:
    positives = [row for row in rows if row["contains_target"]]
    groups = grouped(positives, ("domain", "split"))
    group_keys = sorted(groups)
    if not group_keys:
        return []
    base = requested_count // len(group_keys)
    remainder = requested_count % len(group_keys)
    selected: list[dict] = []
    for group_number, key in enumerate(group_keys):
        candidates = groups[key]
        quota = min(len(candidates), base + (group_number < remainder))
        ordered = sorted(candidates, key=lambda row: row["duration"])
        choices: list[dict] = []

        # Prefer at least one non-first example whenever available.
        for position in ("middle", "last", "only", "first"):
            position_rows = [row for row in ordered if row["target_position"] == position]
            if position_rows and len(choices) < quota:
                choices.append(position_rows[len(position_rows) // 2])

        # Then cover duration extremes and quartiles.
        for fraction in (0.0, 1.0, 0.25, 0.75, 0.5, 0.1, 0.9):
            if len(choices) >= quota:
                break
            index = round((len(ordered) - 1) * fraction)
            candidate = ordered[index]
            if candidate not in choices:
                choices.append(candidate)

        # Fill deterministically while preferring distinct transcriptions.
        for candidate in ordered:
            if len(choices) >= quota:
                break
            if candidate not in choices and candidate["transcription"] not in {row["transcription"] for row in choices}:
                choices.append(candidate)
        for candidate in ordered:
            if len(choices) >= quota:
                break
            if candidate not in choices:
                choices.append(candidate)
        selected.extend(choices[:quota])
    return sorted(selected, key=lambda row: (row["domain"], row["split"], row["row_index"]))


def refresh_audio_asset(row: dict) -> str:
    payload = fetch_json(hf_rows_url(row["source"], row["split"], row["row_index"], 1))
    return payload["rows"][0]["row"]["audio"][0]["src"]


def prepare_spotcheck(rows: list[dict], count: int, download: bool) -> list[dict]:
    selected = select_spotcheck(rows, count)
    output = []
    for row in selected:
        filename = f"{row['domain']}_{row['split']}_{row['row_index']:06d}.wav"
        audio_path = SPOTCHECK_DIR / filename
        if download and not audio_path.exists():
            try:
                data = _request(row["audio_asset_url"], timeout=120)
            except RuntimeError:
                data = _request(refresh_audio_asset(row), timeout=120)
            header = parse_wav_header(data[:4096])
            if not math.isclose(header["duration"], row["duration"], rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(f"Downloaded duration mismatch for {row['utterance_id']}")
            atomic_write_bytes(audio_path, data)
        sha256 = None
        if audio_path.exists():
            sha256 = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        output.append(
            {
                "source": row["source"],
                "domain": row["domain"],
                "split": row["split"],
                "utterance_id": row["utterance_id"],
                "transcription": row["transcription"],
                "duration": round(row["duration"], 6),
                "audio_file": str(audio_path.relative_to(ROOT)),
                "expected_target_position": row["target_position"],
                "verification_status": "NEEDS_MANUAL_REVIEW",
                "sha256": sha256 or "",
            }
        )
    return output


def svg_document(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="#ffffff"/>\n'
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;fill:#172033}'
        '.title{font-size:24px;font-weight:700}.axis{font-size:12px;fill:#536078}.value{font-size:12px;font-weight:600}'
        '.grid{stroke:#dfe5ec;stroke-width:1}.axisline{stroke:#7d899d;stroke-width:1.2}</style>\n'
        f'<text x="60" y="38" class="title">{html.escape(title)}</text>\n{body}\n</svg>\n'
    )


def write_bar_chart(path: Path, title: str, labels: list[str], values: list[float], unit: str, color: str) -> None:
    width, height = 1100, 560
    left, right, top, bottom = 80, 30, 75, 125
    chart_width, chart_height = width - left - right, height - top - bottom
    maximum = max(values) if values else 1
    maximum = maximum or 1
    parts = []
    integer_axis = all(float(value).is_integer() for value in values)
    for tick in range(6):
        value = maximum * tick / 5
        y = top + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" class="grid"/>')
        tick_label = f"{value:.0f}" if integer_axis else f"{value:.2f}"
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick_label}</text>')
    slot = chart_width / max(len(labels), 1)
    bar_width = slot * 0.64
    for index, (label, value) in enumerate(zip(labels, values)):
        x = left + index * slot + (slot - bar_width) / 2
        bar_height = chart_height * value / maximum
        y = top + chart_height - bar_height
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{max(y - 7, top + 12):.1f}" text-anchor="middle" class="value">{value:.3g}</text>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{top + chart_height + 18}" text-anchor="end" transform="rotate(-35 {x + bar_width / 2:.1f} {top + chart_height + 18})" class="axis">{html.escape(label)}</text>')
    parts.append(f'<line x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" y2="{top + chart_height}" class="axisline"/>')
    parts.append(f'<text x="20" y="{top + chart_height / 2}" transform="rotate(-90 20 {top + chart_height / 2})" text-anchor="middle" class="axis">{html.escape(unit)}</text>')
    atomic_write_text(path, svg_document(width, height, "\n".join(parts), title))


def write_duration_ecdf(path: Path, rows: list[dict]) -> None:
    width, height = 1100, 650
    left, right, top, bottom = 85, 35, 80, 140
    chart_width, chart_height = width - left - right, height - top - bottom
    series = []
    colors = {("farfield", True): "#0b6e99", ("farfield", False): "#75b8d5", ("crowd", True): "#b64b2a", ("crowd", False): "#e2a17e"}
    for domain in ("farfield", "crowd"):
        for positive in (True, False):
            values = sorted(
                row["duration"]
                for row in rows
                if row["domain"] == domain
                and row["contains_target"] == positive
                and (positive or not row["missing_transcription"])
            )
            series.append((domain, positive, values))
    xmax = max(quantile(values, 0.995) or 1 for _, _, values in series)
    parts = []
    for tick in range(6):
        x = left + chart_width * tick / 5
        xvalue = xmax * tick / 5
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + chart_height}" class="grid"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + chart_height + 24}" text-anchor="middle" class="axis">{xvalue:.1f}</text>')
        y = top + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick * 20}%</text>')
    legend_x = left + 15
    for series_index, (domain, positive, values) in enumerate(series):
        points = []
        samples = 220
        for index in range(samples):
            p = index / (samples - 1)
            value = min(quantile(values, p) or 0, xmax)
            x = left + chart_width * value / xmax
            y = top + chart_height * (1 - p)
            points.append(f"{x:.1f},{y:.1f}")
        color = colors[(domain, positive)]
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
        label = f"{domain} {'positive' if positive else 'negative'}"
        lx = legend_x + series_index * 230
        parts.append(f'<line x1="{lx}" y1="{height - 28}" x2="{lx + 28}" y2="{height - 28}" stroke="{color}" stroke-width="4"/>')
        parts.append(f'<text x="{lx + 36}" y="{height - 23}" class="axis">{label}</text>')
    parts.append(f'<text x="{left + chart_width / 2}" y="{height - 82}" text-anchor="middle" class="axis">duration (seconds; x capped at pooled p99.5)</text>')
    parts.append(f'<text x="22" y="{top + chart_height / 2}" transform="rotate(-90 22 {top + chart_height / 2})" text-anchor="middle" class="axis">empirical cumulative share</text>')
    atomic_write_text(path, svg_document(width, height, "\n".join(parts), "Positive vs negative duration distributions (ECDF)"))


def write_fa_chart(path: Path, fa_rows: list[dict]) -> None:
    rows = [row for row in fa_rows if row["split"] != "all"]
    width, height = 1150, 600
    left, right, top, bottom = 85, 90, 80, 130
    chart_width, chart_height = width - left - right, height - top - bottom
    max_hours = max(row["negative_hours"] for row in rows)
    max_bound = max(row["three_over_t"] for row in rows)
    parts = []
    for tick in range(6):
        y = top + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{max_hours * tick / 5:.1f} h</text>')
        parts.append(f'<text x="{left + chart_width + 10}" y="{y + 4:.1f}" class="axis">{max_bound * tick / 5:.2f}</text>')
    slot = chart_width / len(rows)
    for index, row in enumerate(rows):
        center = left + slot * (index + 0.5)
        bar_height = chart_height * row["negative_hours"] / max_hours
        parts.append(f'<rect x="{center - slot * .23:.1f}" y="{top + chart_height - bar_height:.1f}" width="{slot * .46:.1f}" height="{bar_height:.1f}" fill="#4c78a8" rx="3"/>')
        dot_y = top + chart_height * (1 - row["three_over_t"] / max_bound)
        parts.append(f'<circle cx="{center:.1f}" cy="{dot_y:.1f}" r="6" fill="#d1495b"/>')
        label = f"{row['domain']}/{row['split']}"
        parts.append(f'<text x="{center:.1f}" y="{top + chart_height + 20}" text-anchor="end" transform="rotate(-35 {center:.1f} {top + chart_height + 20})" class="axis">{label}</text>')
    parts.append(f'<rect x="{left}" y="{height - 30}" width="20" height="12" fill="#4c78a8"/><text x="{left + 28}" y="{height - 20}" class="axis">negative hours (left axis)</text>')
    parts.append(f'<circle cx="{left + 260}" cy="{height - 24}" r="6" fill="#d1495b"/><text x="{left + 275}" y="{height - 20}" class="axis">3/T FA/hour (right axis)</text>')
    atomic_write_text(path, svg_document(width, height, "\n".join(parts), "Negative hours and zero-event 95% bound (3/T)"))


def generate_figures(
    rows: list[dict], target_metrics: list[dict], hard_negatives: list[dict], fa_rows: list[dict]
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['domain']}/{row['split']}" for row in target_metrics]
    write_bar_chart(
        FIGURES / "01_alisa_counts_by_domain_split.svg",
        "Exact «алиса» utterance counts by domain and split",
        labels,
        [row["positive_utterances"] for row in target_metrics],
        "utterances",
        "#0b6e99",
    )
    write_duration_ecdf(FIGURES / "02_duration_distributions.svg", rows)
    position_labels = []
    position_values = []
    for domain in ("farfield", "crowd"):
        domain_rows = [row for row in rows if row["domain"] == domain and row["contains_target"]]
        for position in ("first", "middle", "last", "only"):
            count = sum(row["target_position"] == position for row in domain_rows)
            if count:
                position_labels.append(f"{domain}/{position}")
                position_values.append(count)
    write_bar_chart(
        FIGURES / "03_target_position_distribution.svg",
        "Position of the first exact «алиса» token",
        position_labels,
        position_values,
        "positive utterances",
        "#b64b2a",
    )
    aggregate = collections.Counter()
    for row in hard_negatives:
        if row["token"] not in ASSISTANT_NAMES and (
            "Levenshtein" in row["reason_for_candidate"] or "requested lexical" in row["reason_for_candidate"]
        ):
            aggregate[row["token"]] += row["count"]
    top = aggregate.most_common(12)
    write_bar_chart(
        FIGURES / "04_lexical_hard_negative_counts.svg",
        "Lexical/spelling hard-negative candidate counts",
        [token for token, _ in top],
        [count for _, count in top],
        "token occurrences in target-free utterances",
        "#7a5195",
    )
    write_fa_chart(FIGURES / "05_negative_hours_and_fa_resolution.svg", fa_rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_inventory_csv(inventory: list[dict]) -> list[dict]:
    output = []
    for row in inventory:
        copy = dict(row)
        copy["metadata_examples"] = json.dumps(copy["metadata_examples"], ensure_ascii=False)
        output.append(copy)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="refresh Golos row/duration caches and MSWC files")
    parser.add_argument("--workers", type=int, default=24, help="parallel WAV-header workers (default: 24)")
    parser.add_argument("--download-spotcheck", action="store_true", help="download selected full WAV files")
    parser.add_argument("--spotcheck-count", type=int, default=24, help="number of representative positives")
    args = parser.parse_args()

    for directory in (CACHE / "golos", CACHE / "mswc", REPORTS, FIGURES, SPOTCHECK_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    golos_rows = load_or_fetch_golos(args.refresh, args.workers)
    annotate_golos(golos_rows)
    inventory = build_inventory(golos_rows)
    target_metrics = build_target_metrics(golos_rows)
    negative_metrics = build_negative_metrics(golos_rows)
    fa_rows = build_fa_table(negative_metrics)
    positive_rows = build_positive_rows(golos_rows)
    variant_counts = build_variant_counts(golos_rows)
    hard_negatives = build_hard_negatives(golos_rows)
    duplicate_rows, duplicate_summary = build_duplicate_audit(golos_rows)

    russian, mswc_split_counts, mswc_examples, mswc_diagnostics = load_mswc(args.refresh)
    mswc_rows = build_mswc_audit(russian, mswc_split_counts, mswc_examples)
    spotcheck_rows = prepare_spotcheck(golos_rows, args.spotcheck_count, args.download_spotcheck)

    write_csv(
        REPORTS / "golos_alisa_positive.csv",
        ["source", "domain", "split", "utterance_id", "transcription", "normalized_transcription", "duration", "target_position", "target_occurrences", "audio_reference"],
        positive_rows,
    )
    write_csv(
        REPORTS / "golos_hard_negative_candidates.csv",
        ["token", "count", "domain", "split", "examples", "reason_for_candidate"],
        hard_negatives,
    )
    write_csv(
        REPORTS / "mswc_ru_keyword_audit.csv",
        ["language_id", "language", "keyword", "requested", "levenshtein_distance_to_alisa", "exists", "clip_count", "train_count", "dev_count", "test_count", "example_filenames", "source_metadata"],
        mswc_rows,
    )
    write_csv(
        REPORTS / "alisa_audio_spotcheck.csv",
        ["source", "domain", "split", "utterance_id", "transcription", "duration", "audio_file", "expected_target_position", "verification_status", "sha256"],
        spotcheck_rows,
    )
    write_csv(REPORTS / "golos_inventory.csv", list(serialize_inventory_csv(inventory)[0]), serialize_inventory_csv(inventory))
    write_csv(REPORTS / "golos_target_metrics.csv", list(target_metrics[0]), target_metrics)
    write_csv(REPORTS / "golos_negative_metrics.csv", list(negative_metrics[0]), negative_metrics)
    write_csv(REPORTS / "golos_fa_hour_resolution.csv", list(fa_rows[0]), fa_rows)
    write_csv(REPORTS / "golos_variant_counts.csv", list(variant_counts[0]), variant_counts)
    write_csv(
        REPORTS / "golos_transcript_duplicates.csv",
        ["scope", "domain", "splits", "normalized_transcription", "occurrence_count", "utterance_ids", "example_transcriptions"],
        duplicate_rows,
    )

    generate_figures(golos_rows, target_metrics, hard_negatives, fa_rows)

    total_positive_hours = sum(row["total_hours"] for row in target_metrics)
    domain_positive_counts = {
        domain: sum(row["positive_utterances"] for row in target_metrics if row["domain"] == domain)
        for domain in sorted({row["domain"] for row in target_metrics})
    }
    domain_negative_hours = {
        domain: sum(row["negative_hours"] for row in negative_metrics if row["domain"] == domain)
        for domain in sorted({row["domain"] for row in negative_metrics})
    }
    target_mswc = next(row for row in mswc_rows if row["keyword"] == TARGET)
    audio_schema_counts = collections.Counter(
        (row["sample_rate"], row["channels"], row["bits_per_sample"], row["audio_format"], row["data_offset"])
        for row in golos_rows
    )
    summary = {
        "verdict": "PENDING MANUAL AUDIO CHECK",
        "audit_date": "2026-08-10",
        "target": TARGET,
        "normalization": {
            "unicode": "NFKC",
            "case": "lowercase",
            "punctuation": "all Unicode P* categories replaced by separator",
            "whitespace": "collapsed",
            "token_rule": "exact word token only; no stemming or lemmatization",
        },
        "golos": {
            "audited_rows": len(golos_rows),
            "exact_target_utterances": len(positive_rows),
            "exact_target_occurrences": sum(row["target_occurrences"] for row in positive_rows),
            "positive_hours": total_positive_hours,
            "positive_counts_by_domain": domain_positive_counts,
            "negative_hours_by_domain_conservative": domain_negative_hours,
            "inventory": inventory,
            "target_metrics": target_metrics,
            "negative_metrics": negative_metrics,
            "fa_hour_resolution": fa_rows,
            "missing_transcriptions": sum(row["missing_transcription"] for row in golos_rows),
            "audio_header_schema_counts": [
                {
                    "sample_rate": key[0],
                    "channels": key[1],
                    "bits_per_sample": key[2],
                    "audio_format": key[3],
                    "data_offset": key[4],
                    "rows": value,
                }
                for key, value in audio_schema_counts.items()
            ],
            "duplicates": duplicate_summary,
            "speaker_id_available": False,
            "session_id_available": False,
            "device_metadata_available": False,
            "published_full_official_inventory_not_text_audited": {
                "crowd_train_utterances": 979796,
                "crowd_train_hours": 1095.0,
                "crowd_test_utterances": 9994,
                "crowd_test_hours": 11.2,
                "farfield_train_utterances": 124003,
                "farfield_train_hours": 132.4,
                "farfield_test_utterances": 1916,
                "farfield_test_hours": 1.4,
                "source": "https://www.openslr.org/114/",
            },
        },
        "mswc": {
            "language_id": "ru",
            "language": russian["language"],
            "number_of_keywords": russian["number_of_words"],
            "metadata_keyword_count": len(russian["wordcounts"]),
            "target_exists": bool(target_mswc["exists"]),
            "target_clip_count": target_mswc["clip_count"],
            "download_russian_audio": "NO",
            "split_diagnostics": mswc_diagnostics,
            "metadata_url": MSWC_METADATA_URL,
            "metadata_size_bytes": (CACHE / "mswc" / "metadata.json.gz").stat().st_size,
            "metadata_sha256": sha256_file(CACHE / "mswc" / "metadata.json.gz"),
            "splits_url": MSWC_SPLITS_URL,
            "splits_size_bytes": (CACHE / "mswc" / "ru_splits.tar.gz").stat().st_size,
            "splits_sha256": sha256_file(CACHE / "mswc" / "ru_splits.tar.gz"),
        },
        "audio_spotcheck": {
            "prepared_samples": len(spotcheck_rows),
            "downloaded_samples": sum(bool(row["sha256"]) for row in spotcheck_rows),
            "verification_status": "NEEDS_MANUAL_REVIEW",
            "waveform_target_presence_confirmed": False,
        },
        "invariants": [
            "one source utterance must never cross splits after slicing or augmentation",
            "synthetic/augmented positives must never enter validation, test, or FA/hour evaluation",
            "same transcript is not treated as proof of same recording",
        ],
    }
    write_json(REPORTS / "data_audit_summary.json", summary)
    log(f"reports generated: {REPORTS}")


if __name__ == "__main__":
    main()
