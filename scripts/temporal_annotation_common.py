"""Standard-library helpers for the frozen Phase 1E annotation inventory."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import wave


TARGET_TOKEN = "алиса"
FROZEN_ANNOTATION_MANIFESTS = {
    "TRAIN": (
        "train_ids.txt",
        "9901b365208a7384caaf40094b1349b0759b6bab901c0960d5df3ae2939a720e",
        65,
    ),
    "VALIDATION": (
        "val_ids.txt",
        "6f0b3a755a04401c55342ebed82469d22db1d44be42a3c8901e362a445db3912",
        19,
    ),
}
FROZEN_TEST_POSITIVE_MANIFEST = (
    "test_positive_ids.txt",
    "d8aab21b75342127e29c587e869261a70da846552149ffdd1da97d9eb914480c",
)
FROZEN_FA_NEGATIVE_MANIFEST = (
    "fa_negative_ids.txt",
    "aa2a550a658cc91377789672d1f5bbe1fe334c2e3ca912fb8c1729d634e4ddc4",
)


@dataclass(frozen=True)
class AnnotationSample:
    sample_number: int
    split: str
    utterance_id: str
    transcription: str
    audio_filename: str
    audio_duration_sec: float
    source_audio_path: str

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_transcription(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"[0-9a-zа-яё]+", normalized))


def is_exact_target_positive(transcription: str) -> bool:
    return TARGET_TOKEN in normalize_transcription(transcription).split()


def _read_frozen_manifest(root: Path, filename: str, expected_hash: str) -> list[str]:
    path = root / "data" / "splits" / filename
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise RuntimeError(f"frozen manifest changed: {path} ({actual_hash} != {expected_hash})")
    ids = path.read_text(encoding="utf-8").splitlines()
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError(f"manifest is empty or contains duplicate IDs: {path}")
    return ids


def _load_farfield_metadata(root: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in sorted((root / "cache" / "golos").glob("farfield_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            utterance_id = str(row["utterance_id"])
            if utterance_id in rows:
                raise RuntimeError(f"duplicate metadata ID: {utterance_id}")
            rows[utterance_id] = row
    if not rows:
        raise FileNotFoundError("no cached farfield metadata found in cache/golos")
    return rows


def _annotation_filename(phase_split: str, row: dict) -> str:
    source_split = re.sub(r"[^0-9A-Za-z_-]+", "_", str(row["split"]))
    return f"{phase_split.lower()}_{source_split}_{int(row['row_index']):06d}.wav"


def wav_header_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def load_annotation_samples(root: str | Path) -> list[AnnotationSample]:
    """Load only frozen TRAIN/VALIDATION exact positives; never opens test manifests."""
    root_path = Path(root).resolve()
    metadata = _load_farfield_metadata(root_path)
    selected: list[tuple[str, str, dict]] = []
    split_id_sets: dict[str, set[str]] = {}

    for phase_split, (filename, expected_hash, expected_positive_count) in FROZEN_ANNOTATION_MANIFESTS.items():
        manifest_ids = _read_frozen_manifest(root_path, filename, expected_hash)
        missing = [utterance_id for utterance_id in manifest_ids if utterance_id not in metadata]
        if missing:
            raise RuntimeError(f"{phase_split} IDs missing from metadata: {missing[:3]}")
        positive_ids = [
            utterance_id
            for utterance_id in manifest_ids
            if is_exact_target_positive(str(metadata[utterance_id]["transcription"]))
        ]
        if len(positive_ids) != expected_positive_count:
            raise RuntimeError(
                f"frozen {phase_split} positive count changed: "
                f"{len(positive_ids)} != {expected_positive_count}"
            )
        split_id_sets[phase_split] = set(positive_ids)
        selected.extend((phase_split, utterance_id, metadata[utterance_id]) for utterance_id in positive_ids)

    overlap = split_id_sets["TRAIN"] & split_id_sets["VALIDATION"]
    if overlap:
        raise RuntimeError(f"TRAIN/VALIDATION annotation IDs overlap: {sorted(overlap)[:3]}")

    samples: list[AnnotationSample] = []
    filenames: set[str] = set()
    for number, (phase_split, utterance_id, row) in enumerate(selected, 1):
        source_path = (
            root_path / "cache" / "frontend_audio" / str(row["split"]) / f"{int(row['row_index']):06d}.wav"
        )
        filename = _annotation_filename(phase_split, row)
        if filename in filenames:
            raise RuntimeError(f"annotation audio filename collision: {filename}")
        filenames.add(filename)
        samples.append(
            AnnotationSample(
                sample_number=number,
                split=phase_split,
                utterance_id=utterance_id,
                transcription=str(row["transcription"]),
                audio_filename=f"audio/{filename}",
                audio_duration_sec=float(row["duration"]),
                source_audio_path=str(source_path.relative_to(root_path)),
            )
        )

    if len(samples) != 84:
        raise RuntimeError(f"annotation inventory must contain 84 samples, got {len(samples)}")
    return samples


def load_frozen_test_positive_ids(root: str | Path) -> set[str]:
    """Load the final-positive IDs only as an importer/test exclusion guard."""
    filename, expected_hash = FROZEN_TEST_POSITIVE_MANIFEST
    return set(_read_frozen_manifest(Path(root).resolve(), filename, expected_hash))


def load_frozen_fa_negative_ids(root: str | Path) -> set[str]:
    """Load FA IDs only as an importer exclusion guard; this never opens audio."""
    filename, expected_hash = FROZEN_FA_NEGATIVE_MANIFEST
    return set(_read_frozen_manifest(Path(root).resolve(), filename, expected_hash))
