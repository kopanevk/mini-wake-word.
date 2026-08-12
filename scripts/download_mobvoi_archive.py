#!/usr/bin/env python3
"""Resume a large official OpenSLR archive with verified parallel ranges.

The Mobvoi release is one flat gzip-compressed tar, so a complete TRAIN audit
eventually needs the complete archive.  This downloader keeps all audio outside
the repository, persists completed-range state, rejects non-range responses,
and accepts the result only after the publisher's MD5 matches.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import ssl
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MOBVOI_AUDIO_BYTES = 17_869_366_577
MOBVOI_AUDIO_MD5 = "fa01b74800c7c50194e4beb9fbc86a32"
DEFAULT_URL = "https://openslr.elda.org/resources/87/mobvoi_hotword_dataset.tgz"


@dataclass(frozen=True)
class DownloadState:
    url: str
    alternate_urls: tuple[str, ...]
    insecure_urls: tuple[str, ...]
    expected_bytes: int
    expected_md5: str
    chunk_bytes: int
    completed_chunks: tuple[int, ...]

    @classmethod
    def load(cls, path: Path) -> "DownloadState":
        value = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            url=str(value["url"]),
            alternate_urls=tuple(str(item) for item in value.get("alternate_urls", [])),
            insecure_urls=tuple(str(item) for item in value.get("insecure_urls", [])),
            expected_bytes=int(value["expected_bytes"]),
            expected_md5=str(value["expected_md5"]),
            chunk_bytes=int(value["chunk_bytes"]),
            completed_chunks=tuple(int(item) for item in value["completed_chunks"]),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **asdict(self),
            "alternate_urls": list(self.alternate_urls),
            "insecure_urls": list(self.insecure_urls),
            "completed_chunks": list(self.completed_chunks),
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent,
                prefix=path.name + ".",
                suffix=".tmp",
                mode="w",
                encoding="utf-8",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def chunk_bounds(index: int, chunk_bytes: int, expected_bytes: int) -> tuple[int, int]:
    start = index * chunk_bytes
    end = min(expected_bytes, start + chunk_bytes) - 1
    if start < 0 or start > end:
        raise ValueError(f"invalid chunk {index}: {start}-{end}")
    return start, end


def chunk_count(expected_bytes: int, chunk_bytes: int) -> int:
    return (expected_bytes + chunk_bytes - 1) // chunk_bytes


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_complete_seed_chunks(
    *,
    seed_path: Path,
    output_fd: int,
    expected_bytes: int,
    chunk_bytes: int,
) -> set[int]:
    if not seed_path.is_file():
        raise FileNotFoundError(seed_path)
    available = min(seed_path.stat().st_size, expected_bytes)
    complete = available // chunk_bytes
    copied: set[int] = set()
    seed_fd = os.open(seed_path, os.O_RDONLY)
    try:
        for index in range(complete):
            start, end = chunk_bounds(index, chunk_bytes, expected_bytes)
            remaining = end - start + 1
            position = start
            while remaining:
                block = os.pread(seed_fd, min(8 * 1024 * 1024, remaining), position)
                if not block:
                    raise RuntimeError(f"unexpected EOF while copying seed chunk {index}")
                written = os.pwrite(output_fd, block, position)
                if written != len(block):
                    raise RuntimeError(f"short pwrite while copying seed chunk {index}")
                position += written
                remaining -= written
            copied.add(index)
    finally:
        os.close(seed_fd)
    return copied


def _download_chunk(
    *,
    index: int,
    urls: Sequence[str],
    output_fd: int,
    expected_bytes: int,
    chunk_bytes: int,
    retries: int,
    timeout_seconds: float,
    user_agent: str,
    ssl_contexts: dict[str, ssl.SSLContext],
    url_slots: dict[str, threading.BoundedSemaphore],
) -> int:
    start, end = chunk_bounds(index, chunk_bytes, expected_bytes)
    expected_length = end - start + 1
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            url = urls[(index + attempt - 1) % len(urls)]
            with url_slots[url]:
                request = Request(
                    url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                        "User-Agent": user_agent,
                    },
                )
                with urlopen(
                    request,
                    timeout=timeout_seconds,
                    context=ssl_contexts[url],
                ) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"server ignored range for chunk {index}: HTTP {response.status}"
                        )
                    expected_content_range = f"bytes {start}-{end}/{expected_bytes}"
                    actual_content_range = response.headers.get("Content-Range")
                    if actual_content_range != expected_content_range:
                        raise RuntimeError(
                            f"chunk {index} Content-Range {actual_content_range!r}, "
                            f"expected {expected_content_range!r}"
                        )
                    position = start
                    received = 0
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        written = os.pwrite(output_fd, block, position)
                        if written != len(block):
                            raise RuntimeError(f"short pwrite for chunk {index}")
                        position += written
                        received += written
                    if received != expected_length:
                        raise RuntimeError(
                            f"chunk {index} received {received}, expected {expected_length} bytes"
                        )
            return index
        except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as error:
            last_error = error
            if attempt < retries:
                time.sleep(min(30.0, float(2 ** (attempt - 1))))
    raise RuntimeError(f"chunk {index} failed after {retries} attempts: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--alternate-url", action="append", default=[])
    parser.add_argument(
        "--insecure-url",
        action="append",
        default=[],
        help="exact official HTTPS mirror URL whose broken certificate is tolerated; MD5 remains mandatory",
    )
    parser.add_argument("--expected-bytes", type=int, default=MOBVOI_AUDIO_BYTES)
    parser.add_argument("--expected-md5", default=MOBVOI_AUDIO_MD5)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-connections-per-url", type=int, default=5)
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--seed-prefix", type=Path)
    parser.add_argument(
        "--ca-file",
        type=Path,
        default=Path("/etc/ssl/cert.pem") if Path("/etc/ssl/cert.pem").is_file() else None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    state_path = output.with_name(output.name + ".ranges.json")
    chunk_bytes = args.chunk_mib * 1024 * 1024
    if (
        args.expected_bytes <= 0
        or chunk_bytes <= 0
        or args.workers <= 0
        or args.max_connections_per_url <= 0
    ):
        raise ValueError(
            "expected bytes, chunk size, workers, and connection cap must be positive"
        )
    if output == Path("/") or output.is_dir():
        raise ValueError("output must be a specific archive file")

    expected_identity = DownloadState(
        url=args.url,
        alternate_urls=tuple(args.alternate_url),
        insecure_urls=tuple(args.insecure_url),
        expected_bytes=args.expected_bytes,
        expected_md5=args.expected_md5.lower(),
        chunk_bytes=chunk_bytes,
        completed_chunks=(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() != state_path.exists():
        raise RuntimeError(
            "archive and range-state must either both exist or both be absent; "
            "refusing an ambiguous resume"
        )

    if output.exists():
        state = DownloadState.load(state_path)
        if (
            state.url,
            state.expected_bytes,
            state.expected_md5,
            state.chunk_bytes,
        ) != (
            expected_identity.url,
            expected_identity.expected_bytes,
            expected_identity.expected_md5,
            expected_identity.chunk_bytes,
        ) or not set(state.alternate_urls).issubset(
            expected_identity.alternate_urls
        ) or not set(state.insecure_urls).issubset(expected_identity.insecure_urls):
            raise RuntimeError("existing range-state does not match requested download")
        if output.stat().st_size != args.expected_bytes:
            raise RuntimeError("existing preallocated archive has the wrong size")
        completed = set(state.completed_chunks)
        output_fd = os.open(output, os.O_RDWR)
    else:
        output_fd = os.open(output, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        os.ftruncate(output_fd, args.expected_bytes)
        completed: set[int] = set()
        if args.seed_prefix is not None:
            completed = _copy_complete_seed_chunks(
                seed_path=args.seed_prefix.expanduser().resolve(),
                output_fd=output_fd,
                expected_bytes=args.expected_bytes,
                chunk_bytes=chunk_bytes,
            )
        DownloadState(
            **{
                **asdict(expected_identity),
                "completed_chunks": tuple(sorted(completed)),
            }
        ).save(state_path)

    total_chunks = chunk_count(args.expected_bytes, chunk_bytes)
    invalid_completed = completed - set(range(total_chunks))
    if invalid_completed:
        raise RuntimeError(f"range-state has invalid chunks: {sorted(invalid_completed)}")
    pending = [index for index in range(total_chunks) if index not in completed]
    downloaded_bytes = sum(
        chunk_bounds(index, chunk_bytes, args.expected_bytes)[1]
        - chunk_bounds(index, chunk_bytes, args.expected_bytes)[0]
        + 1
        for index in completed
    )
    initial_downloaded_bytes = downloaded_bytes
    started = time.monotonic()
    print(
        f"Mobvoi archive: {len(completed)}/{total_chunks} chunks already complete; "
        f"{len(pending)} pending with {args.workers} workers",
        flush=True,
    )
    user_agent = "MiniWakeWord-mobvoi-rf-controlled-v1/1.0"
    verified_ssl_context = ssl.create_default_context(
        cafile=None if args.ca_file is None else str(args.ca_file.expanduser().resolve())
    )
    urls = (args.url, *args.alternate_url)
    insecure_urls = set(args.insecure_url)
    if not insecure_urls.issubset(urls):
        raise ValueError("every --insecure-url must exactly match a requested official mirror")
    insecure_ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    insecure_ssl_context.check_hostname = False
    insecure_ssl_context.verify_mode = ssl.CERT_NONE
    ssl_contexts = {
        url: insecure_ssl_context if url in insecure_urls else verified_ssl_context
        for url in urls
    }
    url_slots = {
        url: threading.BoundedSemaphore(args.max_connections_per_url) for url in urls
    }
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _download_chunk,
                    index=index,
                    urls=urls,
                    output_fd=output_fd,
                    expected_bytes=args.expected_bytes,
                    chunk_bytes=chunk_bytes,
                    retries=args.retries,
                    timeout_seconds=args.timeout_seconds,
                    user_agent=user_agent,
                    ssl_contexts=ssl_contexts,
                    url_slots=url_slots,
                ): index
                for index in pending
            }
            for future in as_completed(futures):
                index = future.result()
                completed.add(index)
                start, end = chunk_bounds(index, chunk_bytes, args.expected_bytes)
                downloaded_bytes += end - start + 1
                # Persist archive bytes before atomically advancing the durable
                # completed-range journal.
                os.fsync(output_fd)
                DownloadState(
                    url=args.url,
                    alternate_urls=tuple(args.alternate_url),
                    insecure_urls=tuple(args.insecure_url),
                    expected_bytes=args.expected_bytes,
                    expected_md5=args.expected_md5.lower(),
                    chunk_bytes=chunk_bytes,
                    completed_chunks=tuple(sorted(completed)),
                ).save(state_path)
                elapsed = max(time.monotonic() - started, 1e-9)
                new_bytes = downloaded_bytes - initial_downloaded_bytes
                print(
                    f"chunks {len(completed)}/{total_chunks}; "
                    f"archive {100.0 * downloaded_bytes / args.expected_bytes:.2f}%; "
                    f"session average {new_bytes / elapsed / (1024 * 1024):.2f} MiB/s",
                    flush=True,
                )
        os.fsync(output_fd)
    finally:
        os.close(output_fd)

    if len(completed) != total_chunks:
        raise RuntimeError("download ended without every range")
    actual_md5 = md5_file(output)
    if actual_md5 != args.expected_md5.lower():
        raise RuntimeError(f"MD5 mismatch: {actual_md5} != {args.expected_md5.lower()}")
    print(f"verified MD5 {actual_md5}: {output}", flush=True)


if __name__ == "__main__":
    main()
