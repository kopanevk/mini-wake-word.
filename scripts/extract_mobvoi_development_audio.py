#!/usr/bin/env python3
"""Selectively extract official Mobvoi TRAIN or DEV WAVs; never TEST."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


EXPECTED_ARCHIVE_BYTES = 17_869_366_577
EXPECTED_ARCHIVE_MD5 = "fa01b74800c7c50194e4beb9fbc86a32"
ALLOWED_SPLITS = ("train", "dev")


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_ids(resources: Path, split: str) -> set[str]:
    ids: set[str] = set()
    for prefix in ("p", "n"):
        path = resources / f"{prefix}_{split}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise RuntimeError(f"invalid official metadata: {path}")
        for row in value:
            utterance_id = str(row["utt_id"])
            if utterance_id in ids:
                raise RuntimeError(f"duplicate official {split} ID: {utterance_id}")
            ids.add(utterance_id)
    return ids


def _atomic_copy_member(source, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--resources-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=ALLOWED_SPLITS, required=True)
    parser.add_argument("--skip-md5", action="store_true")
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive = args.archive.resolve()
    if archive.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise RuntimeError("Mobvoi archive byte count does not match OpenSLR")
    md5_verified = not args.skip_md5
    if md5_verified:
        actual_md5 = md5_file(archive)
        if actual_md5 != EXPECTED_ARCHIVE_MD5:
            raise RuntimeError(f"Mobvoi archive MD5 mismatch: {actual_md5}")
    ids = _load_ids(args.resources_dir.resolve(), args.split)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = {path.stem for path in output.glob("*.wav") if path.stem in ids}
    found: set[str] = set(existing)
    with tarfile.open(archive, mode="r:gz") as handle:
        for index, member in enumerate(handle, 1):
            if not member.isfile():
                continue
            member_path = PurePosixPath(member.name)
            if member_path.name != f"{member_path.stem}.wav" or len(member_path.parts) < 2:
                continue
            utterance_id = member_path.stem
            if utterance_id not in ids or utterance_id in found:
                continue
            source = handle.extractfile(member)
            if source is None:
                raise RuntimeError(f"cannot read archive member: {member.name}")
            _atomic_copy_member(source, output / f"{utterance_id}.wav")
            found.add(utterance_id)
            if len(found) % 5_000 == 0 or len(found) == len(ids):
                print(f"{args.split.upper()} extracted {len(found)}/{len(ids)}", flush=True)
            if found == ids:
                break
    missing = ids - found
    if missing:
        raise RuntimeError(
            f"archive ended with {len(missing)} missing {args.split} WAVs; "
            f"first={sorted(missing)[:3]}"
        )
    summary = {
        "split": args.split,
        "requested_official_ids": len(ids),
        "requested_id_sha256_sorted": hashlib.sha256(
            "".join(f"{value}\n" for value in sorted(ids)).encode("utf-8")
        ).hexdigest(),
        "extracted_wavs": len(found),
        "output_dir": str(output),
        "test_extracted": False,
        "archive_path": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_md5": EXPECTED_ARCHIVE_MD5,
        "archive_md5_verified_this_invocation": md5_verified,
    }
    if args.summary_json is not None:
        _atomic_write_json(args.summary_json.resolve(), summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
