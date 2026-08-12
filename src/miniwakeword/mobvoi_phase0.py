"""Metadata and duration diagnostics for the MobvoiHotwords Phase-0 gate.

This module deliberately contains no dataset loader and no training entry point.  It
exists only to decide whether the frozen 605 ms model is compatible with either
official SLR87 wake phrase before gradients or a full-corpus download are allowed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
import wave

import numpy as np
import torch

from .data import load_wav, sha256_file


SPLITS = ("train", "dev", "test")
METADATA_GROUPS = tuple(f"{prefix}_{split}" for split in SPLITS for prefix in ("p", "n"))
KEYWORD_NAMES = {0: "HiXiaowen", 1: "NihaoWenwen"}
TARGET_BY_VERDICT = {0: "GO_HIXIAOWEN", 1: "GO_NIHAOWENWEN"}
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
QUANTILE_NAMES = ("p10", "p25", "median", "p75", "p90", "p95")
POSITIVE_FIELDS = frozenset(
    {
        "distance",
        "angle",
        "noise_volume",
        "gender",
        "age",
        "keyword_id",
        "utt_id",
        "noise_type",
        "speaker_id",
    }
)
NEGATIVE_FIELDS = frozenset({"utt_id", "speaker_id", "keyword_id"})
HEX_ID = re.compile(r"^[0-9a-f]{32}$")
RF_SECONDS = 0.605


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sorted_id_sha256(ids: Sequence[str]) -> str:
    payload = "".join(f"{value}\n" for value in sorted(ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_official_metadata(resources_dir: str | Path) -> dict[str, list[dict[str, object]]]:
    directory = Path(resources_dir)
    groups: dict[str, list[dict[str, object]]] = {}
    for group in METADATA_GROUPS:
        path = directory / f"{group}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"official metadata must be a non-empty JSON list: {path}")
        if not all(isinstance(row, dict) for row in payload):
            raise ValueError(f"official metadata contains a non-object row: {path}")
        groups[group] = payload
    return groups


def target_policy(keyword_id: int, selected_target_id: int) -> str:
    """Return the frozen single-target binary role for one official label."""
    if selected_target_id not in KEYWORD_NAMES:
        raise ValueError("selected target must be keyword_id 0 or 1")
    if keyword_id == selected_target_id:
        return "positive"
    if keyword_id in KEYWORD_NAMES:
        return "excluded_other_wake_word"
    if keyword_id == -1:
        return "negative"
    raise ValueError(f"unknown Mobvoi keyword_id: {keyword_id}")


def _mode(values: Sequence[object]) -> object:
    if not values:
        raise ValueError("mode requires values")
    return Counter(values).most_common(1)[0][0]


def _age_group(age: int) -> str:
    if 3 <= age <= 5:
        return "03-05"
    if 6 <= age <= 12:
        return "06-12"
    if 13 <= age <= 17:
        return "13-17"
    if 18 <= age <= 29:
        return "18-29"
    if 30 <= age <= 49:
        return "30-49"
    if 50 <= age <= 65:
        return "50-65"
    return "outside_declared_03-65"


def summarize_values(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("duration summary requires finite values")
    quantiles = np.quantile(array, QUANTILES)
    return {
        "count": int(array.size),
        **{name: float(value) for name, value in zip(QUANTILE_NAMES, quantiles, strict=True)},
        "min": float(array.min()),
        "max": float(array.max()),
    }


def audit_metadata(
    groups: Mapping[str, Sequence[Mapping[str, object]]],
    resources_dir: str | Path | None = None,
) -> dict[str, object]:
    """Validate official schemas, IDs, labels, and speaker split integrity."""
    if set(groups) != set(METADATA_GROUPS):
        raise ValueError("metadata must contain exactly p/n train/dev/test groups")

    file_summaries: dict[str, object] = {}
    utterance_sets: dict[str, set[str]] = {}
    known_speaker_sets: dict[str, set[str]] = {}
    positive_by_speaker: dict[str, list[Mapping[str, object]]] = defaultdict(list)

    for group in METADATA_GROUPS:
        rows = list(groups[group])
        positive = group.startswith("p_")
        expected_fields = POSITIVE_FIELDS if positive else NEGATIVE_FIELDS
        ids: list[str] = []
        known_speakers: list[str] = []
        missing_speaker_count = 0
        keyword_counts: Counter[int] = Counter()
        invalid_schema_rows = 0
        invalid_id_rows = 0

        for row in rows:
            if frozenset(row) != expected_fields:
                invalid_schema_rows += 1
            utterance_id = str(row.get("utt_id", ""))
            if not HEX_ID.fullmatch(utterance_id):
                invalid_id_rows += 1
            ids.append(utterance_id)
            keyword_id = int(row.get("keyword_id", -999))
            keyword_counts[keyword_id] += 1
            speaker = row.get("speaker_id")
            if speaker is None or speaker == "":
                missing_speaker_count += 1
            else:
                speaker_value = str(speaker)
                if not HEX_ID.fullmatch(speaker_value):
                    invalid_id_rows += 1
                known_speakers.append(speaker_value)
            if positive:
                if keyword_id not in KEYWORD_NAMES or speaker is None:
                    raise RuntimeError(f"invalid positive label/speaker in {group}: {utterance_id}")
                if not str(row.get("age", "")).isdigit():
                    raise RuntimeError(f"invalid positive age in {group}: {utterance_id}")
                positive_by_speaker[str(speaker)].append(row)
            elif keyword_id != -1:
                raise RuntimeError(f"invalid negative label in {group}: {utterance_id}")

        duplicate_ids = len(ids) - len(set(ids))
        if duplicate_ids or invalid_schema_rows or invalid_id_rows:
            raise RuntimeError(
                f"metadata integrity failure in {group}: duplicates={duplicate_ids}, "
                f"schema={invalid_schema_rows}, IDs={invalid_id_rows}"
            )
        utterance_sets[group] = set(ids)
        known_speaker_sets[group] = set(known_speakers)
        summary: dict[str, object] = {
            "rows": len(rows),
            "utterance_id_sha256_sorted": sorted_id_sha256(ids),
            "canonical_rows_sha256": canonical_json_sha256(sorted(rows, key=lambda row: str(row["utt_id"]))),
            "keyword_id_counts": {str(key): value for key, value in sorted(keyword_counts.items())},
            "known_speakers": len(set(known_speakers)),
            "missing_speaker_id_rows": missing_speaker_count,
        }
        if resources_dir is not None:
            path = Path(resources_dir) / f"{group}.json"
            summary["raw_file_sha256"] = sha256_file(path)
            summary["raw_file_bytes"] = path.stat().st_size
        if positive:
            summary["target_speakers"] = {
                str(target): len(
                    {
                        str(row["speaker_id"])
                        for row in rows
                        if int(row["keyword_id"]) == target
                    }
                )
                for target in KEYWORD_NAMES
            }
            for field in ("distance", "angle", "noise_type", "noise_volume", "gender", "age"):
                counts = Counter(str(row[field]) for row in rows)
                summary[f"{field}_counts"] = dict(sorted(counts.items()))
        file_summaries[group] = summary

    utterance_overlaps: dict[str, int] = {}
    speaker_overlaps: dict[str, int] = {}
    names = list(METADATA_GROUPS)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            key = f"{left}__{right}"
            utterance_overlaps[key] = len(utterance_sets[left] & utterance_sets[right])
            speaker_overlaps[key] = len(known_speaker_sets[left] & known_speaker_sets[right])
    if any(utterance_overlaps.values()):
        raise RuntimeError("official utterance IDs overlap across metadata files")
    if any(speaker_overlaps.values()):
        raise RuntimeError("known official speaker IDs overlap across metadata files")

    demographic_inconsistencies: list[dict[str, object]] = []
    nonmodal_rows = 0
    modal_ages: list[int] = []
    modal_genders: list[str] = []
    for speaker, rows in sorted(positive_by_speaker.items()):
        combinations = [(str(row["gender"]), str(row["age"])) for row in rows]
        modal_combination = _mode(combinations)
        assert isinstance(modal_combination, tuple)
        modal_genders.append(str(modal_combination[0]))
        modal_ages.append(int(modal_combination[1]))
        counts = Counter(combinations)
        if len(counts) > 1:
            nonmodal = sum(counts.values()) - counts[modal_combination]
            nonmodal_rows += nonmodal
            demographic_inconsistencies.append(
                {
                    "speaker_id": speaker,
                    "value_counts": {
                        f"{gender}/{age}": count
                        for (gender, age), count in sorted(counts.items())
                    },
                    "nonmodal_rows": nonmodal,
                }
            )

    positive_split_speakers = {
        split: known_speaker_sets[f"p_{split}"] for split in SPLITS
    }
    positive_union = set().union(*positive_split_speakers.values())
    age_group_counts = Counter(_age_group(age) for age in modal_ages)
    return {
        "metadata_groups": file_summaries,
        "total_rows": sum(len(groups[group]) for group in METADATA_GROUPS),
        "total_positive_rows": sum(len(groups[f"p_{split}"]) for split in SPLITS),
        "total_negative_rows": sum(len(groups[f"n_{split}"]) for split in SPLITS),
        "utterance_id_pairwise_overlap": utterance_overlaps,
        "known_speaker_id_pairwise_overlap": speaker_overlaps,
        "positive_speakers_by_split": {
            split: len(speakers) for split, speakers in positive_split_speakers.items()
        },
        "positive_speakers_union": len(positive_union),
        "demographics": {
            "unique_positive_speakers": len(modal_ages),
            "speaker_modal_age_years": summarize_values(modal_ages),
            "speaker_modal_age_group_counts": dict(sorted(age_group_counts.items())),
            "speaker_modal_gender_counts": dict(sorted(Counter(modal_genders).items())),
            "child_speakers_age_le_12": sum(age <= 12 for age in modal_ages),
            "speaker_ids_with_inconsistent_age_or_gender": len(demographic_inconsistencies),
            "rows_disagreeing_with_speaker_modal_demographics": nonmodal_rows,
            "inconsistencies": demographic_inconsistencies,
        },
        "schemas": {
            "positive_fields": sorted(POSITIVE_FIELDS),
            "negative_fields": sorted(NEGATIVE_FIELDS),
            "has_timestamp_or_alignment_fields": False,
        },
    }


def wav_header(path: str | Path) -> dict[str, int | float]:
    with wave.open(str(path), "rb") as handle:
        frame_count = handle.getnframes()
        sample_rate = handle.getframerate()
        return {
            "channels": handle.getnchannels(),
            "sample_rate": sample_rate,
            "sample_width_bytes": handle.getsampwidth(),
            "frame_count": frame_count,
            "duration_seconds": frame_count / sample_rate,
        }


@torch.no_grad()
def silero_speech_segments(
    waveform: np.ndarray,
    model: torch.jit.ScriptModule,
    *,
    threshold: float = 0.5,
    sample_rate: int = 16_000,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> list[tuple[int, int]]:
    """Reproduce the relevant default Silero timestamp path for short clips.

    SLR87 clips are under four seconds, so the upstream infinite max-duration
    branch is irrelevant.  The enter/exit hysteresis, minimum durations, and
    padding match ``get_speech_timestamps`` from the pinned upstream source.
    """
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or sample_rate != 16_000:
        raise ValueError("Silero Phase-0 proxy requires non-empty mono 16 kHz audio")
    if not 0.15 <= threshold <= 0.85:
        raise ValueError("VAD sensitivity threshold is outside the audited range")
    chunk_size = 512
    model.reset_states()
    probabilities: list[float] = []
    tensor = torch.from_numpy(values)
    for start in range(0, values.size, chunk_size):
        chunk = tensor[start : start + chunk_size]
        if chunk.numel() < chunk_size:
            chunk = torch.nn.functional.pad(chunk, (0, chunk_size - chunk.numel()))
        probabilities.append(float(model(chunk, sample_rate).item()))

    negative_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = sample_rate * min_speech_duration_ms / 1_000.0
    min_silence_samples = sample_rate * min_silence_duration_ms / 1_000.0
    triggered = False
    start_sample = 0
    temporary_end = 0
    segments: list[list[int]] = []
    for index, probability in enumerate(probabilities):
        current = chunk_size * index
        if probability >= threshold and temporary_end:
            temporary_end = 0
        if probability >= threshold and not triggered:
            triggered = True
            start_sample = current
            continue
        if probability < negative_threshold and triggered:
            if not temporary_end:
                temporary_end = current
            if current - temporary_end < min_silence_samples:
                continue
            if temporary_end - start_sample > min_speech_samples:
                segments.append([start_sample, temporary_end])
            triggered = False
            start_sample = 0
            temporary_end = 0
    if triggered and values.size - start_sample > min_speech_samples:
        segments.append([start_sample, values.size])

    pad = int(sample_rate * speech_pad_ms / 1_000.0)
    for index, segment in enumerate(segments):
        if index == 0:
            segment[0] = max(0, segment[0] - pad)
        if index == len(segments) - 1:
            segment[1] = min(values.size, segment[1] + pad)
            continue
        silence = segments[index + 1][0] - segment[1]
        if silence < 2 * pad:
            segment[1] += silence // 2
            segments[index + 1][0] = max(0, segments[index + 1][0] - silence // 2)
        else:
            segment[1] = min(values.size, segment[1] + pad)
            segments[index + 1][0] = max(0, segments[index + 1][0] - pad)
    return [(start, end) for start, end in segments]


def energy_active_span_seconds(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16_000,
    threshold_above_p10_db: float = 6.0,
    close_gap_ms: int = 150,
) -> float:
    """Conservative all-clips sensitivity proxy based on a robust RMS floor."""
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or sample_rate != 16_000:
        raise ValueError("energy proxy requires non-empty mono 16 kHz audio")
    window = 400
    hop = 160
    if values.size < window:
        values = np.pad(values, (0, window - values.size))
    frame_count = 1 + (values.size - window) // hop
    offsets = np.arange(frame_count, dtype=np.int64)[:, None] * hop
    samples = offsets + np.arange(window, dtype=np.int64)[None, :]
    rms = np.sqrt(np.mean(np.square(values[samples], dtype=np.float64), axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    threshold = max(float(np.quantile(db, 0.10)) + threshold_above_p10_db, float(db.max()) - 30.0)
    active = db >= threshold

    maximum_gap = max(0, int(round(close_gap_ms / 10.0)))
    index = 0
    while index < active.size:
        if active[index]:
            index += 1
            continue
        stop = index
        while stop < active.size and not active[stop]:
            stop += 1
        if index > 0 and stop < active.size and stop - index <= maximum_gap:
            active[index:stop] = True
        index = stop

    components: list[tuple[int, int]] = []
    index = 0
    while index < active.size:
        if not active[index]:
            index += 1
            continue
        stop = index
        while stop < active.size and active[stop]:
            stop += 1
        if stop - index >= 5:
            components.append((index, stop))
        index = stop
    if not components:
        return 0.0
    start, stop = max(components, key=lambda component: component[1] - component[0])
    return ((stop - 1) * hop + window - start * hop) / sample_rate


def audit_train_audio_sample(
    train_positive_rows: Sequence[Mapping[str, object]],
    audio_dir: str | Path,
    vad_model: torch.jit.ScriptModule,
) -> list[dict[str, object]]:
    """Inspect only available official TRAIN positives; DEV/TEST cannot enter."""
    directory = Path(audio_dir)
    records: list[dict[str, object]] = []
    for row in sorted(train_positive_rows, key=lambda item: str(item["utt_id"])):
        path = directory / f"{row['utt_id']}.wav"
        if not path.is_file():
            continue
        header = wav_header(path)
        waveform, sample_rate = load_wav(path)
        if header["channels"] != 1 or waveform.shape[0] != 1:
            raise RuntimeError(f"Mobvoi Phase-0 sample is not mono: {path}")
        mono = waveform[0]
        threshold_durations: dict[str, float | None] = {}
        threshold_segment_counts: dict[str, int] = {}
        for threshold in (0.35, 0.50, 0.65):
            segments = silero_speech_segments(mono, vad_model, threshold=threshold, sample_rate=sample_rate)
            durations = [(end - start) / sample_rate for start, end in segments]
            key = f"{threshold:.2f}"
            threshold_durations[key] = max(durations) if durations else None
            threshold_segment_counts[key] = len(segments)
        records.append(
            {
                "utt_id": str(row["utt_id"]),
                "speaker_id": str(row["speaker_id"]),
                "source_split": "train",
                "keyword_id": int(row["keyword_id"]),
                "keyword": KEYWORD_NAMES[int(row["keyword_id"])],
                "distance": str(row["distance"]),
                "angle": str(row["angle"]),
                "noise_type": str(row["noise_type"]),
                "noise_volume": str(row["noise_volume"]),
                "gender": str(row["gender"]),
                "age": int(str(row["age"])),
                "sample_rate": int(header["sample_rate"]),
                "channels": int(header["channels"]),
                "sample_width_bytes": int(header["sample_width_bytes"]),
                "full_clip_seconds": float(header["duration_seconds"]),
                "vad_longest_active_seconds": threshold_durations,
                "vad_segment_counts": threshold_segment_counts,
                "energy_active_span_seconds": energy_active_span_seconds(mono, sample_rate=sample_rate),
            }
        )
    if not records:
        raise RuntimeError("no p_train WAVs from the Phase-0 sample were available")
    return records


def _group_summary(
    records: Sequence[Mapping[str, object]],
    value_key: str,
    *,
    vad_threshold: str | None = None,
) -> dict[str, object]:
    def value(record: Mapping[str, object]) -> float | None:
        selected = record[value_key]
        if vad_threshold is not None:
            assert isinstance(selected, Mapping)
            selected = selected[vad_threshold]
        return None if selected is None else float(selected)

    output: dict[str, object] = {}
    for keyword_id in KEYWORD_NAMES:
        target_records = [record for record in records if int(record["keyword_id"]) == keyword_id]
        target_values = [selected for record in target_records if (selected := value(record)) is not None]
        target_key = KEYWORD_NAMES[keyword_id]
        output[target_key] = {
            **summarize_values(target_values),
            "available_clips": len(target_records),
            "missing_proxy_clips": len(target_records) - len(target_values),
            "fraction_at_or_below_rf": sum(selected <= RF_SECONDS for selected in target_values)
            / len(target_values),
            "by_distance": {},
            "by_noise_type": {},
            "by_noise_volume": {},
        }
        dimensions = {
            "by_distance": ("distance", ("1m", "3m", "5m")),
            "by_noise_type": ("noise_type", ("TV", "music")),
            "by_noise_volume": ("noise_volume", ("00db", "15db", "30db")),
        }
        for output_key, (record_key, categories) in dimensions.items():
            dimension_output = output[target_key][output_key]
            assert isinstance(dimension_output, dict)
            for category in categories:
                category_records = [
                    record for record in target_records if record[record_key] == category
                ]
                category_values = [
                    selected
                    for record in category_records
                    if (selected := value(record)) is not None
                ]
                dimension_output[category] = {
                    **summarize_values(category_values),
                    "available_clips": len(category_records),
                    "missing_proxy_clips": len(category_records) - len(category_values),
                }
    return output


def summarize_audio_sample(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    format_counts = Counter(
        (
            int(record["sample_rate"]),
            int(record["channels"]),
            int(record["sample_width_bytes"]),
        )
        for record in records
    )
    cell_counts = Counter(
        (
            str(record["keyword"]),
            str(record["distance"]),
            str(record["noise_type"]),
            str(record["noise_volume"]),
        )
        for record in records
    )
    sensitivity: dict[str, object] = {}
    for threshold in ("0.35", "0.50", "0.65"):
        sensitivity[threshold] = _group_summary(
            records, "vad_longest_active_seconds", vad_threshold=threshold
        )
    return {
        "selection": {
            "split": "official TRAIN positives only",
            "rule": "all p_train IDs present in the bounded official-archive prefix extraction",
            "clips": len(records),
            "unique_speakers": len({str(record["speaker_id"]) for record in records}),
            "sample_utterance_id_sha256_sorted": sorted_id_sha256(
                [str(record["utt_id"]) for record in records]
            ),
            "keyword_counts": dict(sorted(Counter(str(record["keyword"]) for record in records).items())),
            "distance_counts": dict(sorted(Counter(str(record["distance"]) for record in records).items())),
            "noise_type_counts": dict(sorted(Counter(str(record["noise_type"]) for record in records).items())),
            "noise_volume_counts": dict(
                sorted(Counter(str(record["noise_volume"]) for record in records).items())
            ),
            "condition_cell_count": len(cell_counts),
            "condition_cell_min_count": min(cell_counts.values()),
            "condition_cell_counts": {"/".join(key): value for key, value in sorted(cell_counts.items())},
        },
        "native_audio_formats": {
            f"{sample_rate}Hz/{channels}ch/{width * 8}bit": count
            for (sample_rate, channels, width), count in sorted(format_counts.items())
        },
        "receptive_field_seconds": RF_SECONDS,
        "full_clip_duration_seconds": _group_summary(records, "full_clip_seconds"),
        "active_speech_proxy": {
            "method": "longest contiguous Silero VAD speech segment; not forced alignment",
            "primary_threshold": 0.50,
            "primary": sensitivity["0.50"],
            "threshold_sensitivity": sensitivity,
            "all_clips_energy_sensitivity": _group_summary(records, "energy_active_span_seconds"),
        },
    }


def select_phase0_verdict(audio_summary: Mapping[str, object]) -> dict[str, object]:
    """Apply the conservative single-output RF compatibility gate."""
    active = audio_summary["active_speech_proxy"]
    assert isinstance(active, Mapping)
    primary = active["primary"]
    assert isinstance(primary, Mapping)
    compatible: list[int] = []
    details: dict[str, object] = {}
    for keyword_id, name in KEYWORD_NAMES.items():
        summary = primary[name]
        assert isinstance(summary, Mapping)
        median = float(summary["median"])
        p25 = float(summary["p25"])
        # A single temporal output cannot ingest the complete median phrase when
        # this fails.  p25 is retained as a stronger warning, not a looser pass.
        passes = median <= RF_SECONDS
        if passes:
            compatible.append(keyword_id)
        details[name] = {
            "median_seconds": median,
            "p25_seconds": p25,
            "median_over_rf": median / RF_SECONDS,
            "p25_over_rf": p25 / RF_SECONDS,
            "median_fits_single_output_rf": passes,
        }
    if not compatible:
        verdict = "STOP_RF_OR_DATA_MISMATCH"
        selected_target = None
    else:
        selected_target = min(
            compatible,
            key=lambda keyword_id: float(primary[KEYWORD_NAMES[keyword_id]]["median"]),
        )
        verdict = TARGET_BY_VERDICT[selected_target]
    return {
        "verdict": verdict,
        "selected_target_id": selected_target,
        "selected_target": None if selected_target is None else KEYWORD_NAMES[selected_target],
        "decision_rule": "primary active-speech proxy median must be <= 605 ms single-output RF",
        "targets": details,
    }


def projected_extracted_audio_bytes(
    sample_records: Sequence[Mapping[str, object]],
    *,
    total_positive_utterances: int,
    total_negative_utterances: int,
    official_approx_negative_hours: float = 220.0,
) -> dict[str, float | int]:
    if (
        not sample_records
        or total_positive_utterances <= 0
        or total_negative_utterances <= 0
        or official_approx_negative_hours <= 0
    ):
        raise ValueError("disk projection requires a sample and total count")
    bytes_per_clip = [
        44
        + int(round(float(record["full_clip_seconds"]) * int(record["sample_rate"])))
        * int(record["channels"])
        * int(record["sample_width_bytes"])
        for record in sample_records
    ]
    mean_bytes = float(np.mean(bytes_per_clip))
    projected_positive_bytes = mean_bytes * total_positive_utterances
    # OpenSLR states approximately 220 h of 16 kHz mono non-keyword audio.
    # Add the canonical PCM payload plus one 44-byte WAV header per utterance.
    projected_negative_bytes = (
        official_approx_negative_hours * 3_600.0 * 16_000 * 2
        + total_negative_utterances * 44
    )
    projected_total = projected_positive_bytes + projected_negative_bytes
    return {
        "sample_clips": len(sample_records),
        "sample_positive_mean_wav_bytes": mean_bytes,
        "projected_positive_wav_gib": projected_positive_bytes / (1024.0**3),
        "official_approx_negative_hours": official_approx_negative_hours,
        "projected_negative_wav_gib": projected_negative_bytes / (1024.0**3),
        "projected_all_wav_gib": projected_total / (1024.0**3),
        "compressed_audio_archive_gib": 17_869_366_577 / (1024.0**3),
        "projected_archive_plus_extracted_gib": (projected_total + 17_869_366_577)
        / (1024.0**3),
        "recommended_free_space_gib": 55,
        "note": "projection, not an exact tar inventory: positive mean from Phase-0 sample plus OpenSLR's ~220 h negative statement",
    }
