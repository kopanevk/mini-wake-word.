"""Official-split Mobvoi data audit and manifest helpers.

Only TRAIN data can enter architecture/cropping decisions.  DEV manifest
materialization is a separate operation that requires an already frozen
protocol, and no helper in this module materializes TEST audio.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import wave

import numpy as np
import torch

from .evaluation import binary_roc_auc
from .mobvoi_phase0 import KEYWORD_NAMES, summarize_values
from .mobvoi_rf_controlled import (
    BoundaryAuditConfig,
    NoValidRFSchedule,
    duration_diagnostic_partition,
    fixed_window_ms_from_train_positive_durations,
    select_long_rf_schedule,
)


ALLOWED_DEVELOPMENT_SPLITS = ("train", "dev")


def _read_pcm16_mono(path: Path) -> tuple[np.ndarray, dict[str, int | float]]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        compression = handle.getcomptype()
        payload = handle.readframes(frame_count)
    if (channels, sample_width, sample_rate, compression) != (1, 2, 16_000, "NONE"):
        raise RuntimeError(
            f"Mobvoi WAV must be mono PCM16 16 kHz: {path} has "
            f"{channels}ch/{sample_width * 8}bit/{sample_rate}Hz/{compression}"
        )
    samples = np.frombuffer(payload, dtype="<i2")
    if samples.size != frame_count:
        raise RuntimeError(f"WAV payload length disagrees with header: {path}")
    waveform = samples.astype(np.float32) / 32_768.0
    return waveform, {
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frame_count": frame_count,
        "duration_seconds": frame_count / sample_rate,
    }


def _rms_db(values: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(values), dtype=np.float64) + 1e-12)))


def boundary_features(waveform: np.ndarray, sample_rate: int = 16_000) -> dict[str, float | int]:
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or sample_rate != 16_000:
        raise ValueError("boundary audit requires non-empty mono 16 kHz audio")
    window = 400
    hop = 160
    padded = values if values.size >= window else np.pad(values, (0, window - values.size))
    frame_count = 1 + (padded.size - window) // hop
    starts = np.arange(frame_count, dtype=np.int64)[:, None] * hop
    indices = starts + np.arange(window, dtype=np.int64)[None, :]
    rms = np.sqrt(np.mean(np.square(padded[indices]), axis=1, dtype=np.float64) + 1e-12)
    frame_db = 20.0 * np.log10(rms + 1e-12)
    energy_threshold_db = max(
        float(np.quantile(frame_db, 0.10)) + 6.0,
        float(frame_db.max()) - 30.0,
    )
    active = frame_db >= energy_threshold_db
    active_indices = np.flatnonzero(active)
    duration_seconds = values.size / sample_rate
    if active_indices.size:
        first = int(active_indices[0])
        last = int(active_indices[-1])
        leading_seconds = first * hop / sample_rate
        active_end_seconds = min(duration_seconds, (last * hop + window) / sample_rate)
        trailing_seconds = max(0.0, duration_seconds - active_end_seconds)
        active_span_seconds = active_end_seconds - leading_seconds
    else:
        leading_seconds = duration_seconds
        trailing_seconds = duration_seconds
        active_span_seconds = 0.0

    components = 0
    previous = -2
    for index in active_indices.tolist():
        if index != previous + 1:
            components += 1
        previous = index
    edge_samples = min(values.size, int(round(0.10 * sample_rate)))
    full_rms_db = _rms_db(values)
    leading_rms_db = _rms_db(values[:edge_samples])
    trailing_rms_db = _rms_db(values[-edge_samples:])
    peak = float(np.max(np.abs(values)))
    return {
        "full_rms_dbfs": full_rms_db,
        "peak_dbfs": float(20.0 * math.log10(peak + 1e-12)),
        "leading_100ms_rms_dbfs": leading_rms_db,
        "trailing_100ms_rms_dbfs": trailing_rms_db,
        "leading_edge_minus_full_rms_db": leading_rms_db - full_rms_db,
        "trailing_edge_minus_full_rms_db": trailing_rms_db - full_rms_db,
        "leading_silence_seconds": leading_seconds,
        "trailing_silence_seconds": trailing_seconds,
        "energy_active_span_seconds": active_span_seconds,
        "energy_active_fraction": float(np.mean(active)),
        "energy_active_components": components,
        "energy_threshold_dbfs": energy_threshold_db,
        "exact_zero_fraction": float(np.mean(values == 0.0)),
    }


def _segments_from_probabilities(
    probabilities: Sequence[float],
    sample_count: int,
    *,
    threshold: float = 0.50,
    sample_rate: int = 16_000,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> list[tuple[int, int]]:
    chunk_size = 512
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
    if triggered and sample_count - start_sample > min_speech_samples:
        segments.append([start_sample, sample_count])

    pad = int(sample_rate * speech_pad_ms / 1_000.0)
    for index, segment in enumerate(segments):
        if index == 0:
            segment[0] = max(0, segment[0] - pad)
        if index == len(segments) - 1:
            segment[1] = min(sample_count, segment[1] + pad)
            continue
        silence = segments[index + 1][0] - segment[1]
        if silence < 2 * pad:
            segment[1] += silence // 2
            segments[index + 1][0] = max(0, segments[index + 1][0] - silence // 2)
        else:
            segment[1] = min(sample_count, segment[1] + pad)
            segments[index + 1][0] = max(0, segments[index + 1][0] - pad)
    return [(start, end) for start, end in segments]


@torch.no_grad()
def batched_silero_longest_durations(
    waveforms: Sequence[np.ndarray],
    model: torch.jit.ScriptModule,
) -> list[float | None]:
    if not waveforms:
        return []
    lengths = np.asarray([np.asarray(item).size for item in waveforms], dtype=np.int64)
    if np.any(lengths <= 0):
        raise ValueError("VAD batch contains empty waveform")
    chunks = int(math.ceil(int(lengths.max()) / 512))
    padded = np.zeros((len(waveforms), chunks * 512), dtype=np.float32)
    for index, waveform in enumerate(waveforms):
        values = np.asarray(waveform, dtype=np.float32)
        if values.ndim != 1:
            raise ValueError("VAD batch must contain mono waveforms")
        padded[index, : values.size] = values
    tensor = torch.from_numpy(padded.reshape(len(waveforms), chunks, 512))
    model.reset_states()
    probability_columns: list[np.ndarray] = []
    for chunk_index in range(chunks):
        output = model(tensor[:, chunk_index, :], 16_000)
        probability_columns.append(output.detach().cpu().numpy().reshape(-1))
    probabilities = np.stack(probability_columns, axis=1)
    results: list[float | None] = []
    for index, sample_count in enumerate(lengths.tolist()):
        valid_chunks = int(math.ceil(sample_count / 512))
        segments = _segments_from_probabilities(
            probabilities[index, :valid_chunks].tolist(), sample_count
        )
        durations = [(end - start) / 16_000.0 for start, end in segments]
        results.append(max(durations) if durations else None)
    return results


def _metadata_fields(row: Mapping[str, object]) -> dict[str, object]:
    keyword_id = int(row["keyword_id"])
    positive = keyword_id in KEYWORD_NAMES
    return {
        "utterance_id": str(row["utt_id"]),
        "label": int(positive),
        "keyword_id": keyword_id,
        "keyword": KEYWORD_NAMES.get(keyword_id, "FREETEXT"),
        "speaker_id": None if row.get("speaker_id") in (None, "") else str(row["speaker_id"]),
        "distance": None if not positive else str(row["distance"]),
        "angle": None if not positive else str(row["angle"]),
        "noise_type": None if not positive else str(row["noise_type"]),
        "noise_volume": None if not positive else str(row["noise_volume"]),
        "gender": None if not positive else str(row["gender"]),
        "age": None if not positive else int(str(row["age"])),
    }


def audit_train_audio(
    positive_rows: Sequence[Mapping[str, object]],
    negative_rows: Sequence[Mapping[str, object]],
    audio_dir: str | Path,
    vad_model: torch.jit.ScriptModule,
    *,
    vad_batch_size: int = 64,
    audio_workers: int = 8,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Complete TRAIN-only header/boundary audit and positive VAD proxy."""
    if vad_batch_size <= 0 or audio_workers <= 0:
        raise ValueError("VAD batch size and audio worker count must be positive")
    directory = Path(audio_dir)
    records: list[dict[str, object]] = []
    positive_records: list[dict[str, object]] = []
    vad_waveforms: list[np.ndarray] = []
    vad_records: list[dict[str, object]] = []

    def flush_vad() -> None:
        if not vad_waveforms:
            return
        durations = batched_silero_longest_durations(vad_waveforms, vad_model)
        for record, duration in zip(vad_records, durations, strict=True):
            record["silero_longest_active_seconds"] = duration
        vad_waveforms.clear()
        vad_records.clear()

    def inspect(row: Mapping[str, object]) -> tuple[np.ndarray, dict[str, int | float], dict[str, float | int]]:
        utterance_id = str(row["utt_id"])
        waveform, header = _read_pcm16_mono(directory / f"{utterance_id}.wav")
        return waveform, header, boundary_features(waveform)

    def bounded_parallel_inspection(
        rows: Sequence[Mapping[str, object]],
    ):
        batch_size = max(audio_workers * 8, 64)
        with ThreadPoolExecutor(max_workers=audio_workers) as executor:
            for start in range(0, len(rows), batch_size):
                yield from executor.map(inspect, rows[start : start + batch_size])

    sorted_positive = sorted(positive_rows, key=lambda row: str(row["utt_id"]))
    positive_inspections = bounded_parallel_inspection(sorted_positive)
    for index, (row, inspected) in enumerate(
        zip(sorted_positive, positive_inspections, strict=True), 1
    ):
        utterance_id = str(row["utt_id"])
        path = directory / f"{utterance_id}.wav"
        waveform, header, boundaries = inspected
        record = {
            **_metadata_fields(row),
            "source_split": "train",
            "audio_filename": path.name,
            **header,
            **boundaries,
            "silero_longest_active_seconds": None,
        }
        records.append(record)
        positive_records.append(record)
        vad_waveforms.append(waveform)
        vad_records.append(record)
        if len(vad_waveforms) == vad_batch_size:
            flush_vad()
        if progress is not None and (index % 2_000 == 0 or index == len(sorted_positive)):
            progress(f"TRAIN positive audit {index}/{len(sorted_positive)}")
    flush_vad()

    sorted_negative = sorted(negative_rows, key=lambda row: str(row["utt_id"]))
    negative_inspections = bounded_parallel_inspection(sorted_negative)
    for index, (row, inspected) in enumerate(
        zip(sorted_negative, negative_inspections, strict=True), 1
    ):
        utterance_id = str(row["utt_id"])
        path = directory / f"{utterance_id}.wav"
        _, header, boundaries = inspected
        records.append(
            {
                **_metadata_fields(row),
                "source_split": "train",
                "audio_filename": path.name,
                **header,
                **boundaries,
                "silero_longest_active_seconds": None,
            }
        )
        if progress is not None and (index % 5_000 == 0 or index == len(sorted_negative)):
            progress(f"TRAIN negative audit {index}/{len(sorted_negative)}")

    summary = summarize_train_audio_audit(records)
    summary["audit_execution"] = {
        "audio_workers": audio_workers,
        "vad_batch_size": vad_batch_size,
        "ordering": "lexical utterance_id; bounded thread map preserves order",
    }
    return records, summary


def _class_feature_summary(
    records: Sequence[Mapping[str, object]], field: str
) -> dict[str, object]:
    output: dict[str, object] = {}
    for label, name in ((1, "positive"), (0, "negative")):
        values = [float(row[field]) for row in records if int(row["label"]) == label]
        output[name] = summarize_values(values)
    return output


def summarize_train_audio_audit(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not records or {str(row["source_split"]) for row in records} != {"train"}:
        raise ValueError("summary accepts complete TRAIN records only")
    positives = [row for row in records if int(row["label"]) == 1]
    negatives = [row for row in records if int(row["label"]) == 0]
    if not positives or not negatives:
        raise ValueError("TRAIN audit requires positive and negative rows")

    active_by_keyword: dict[str, object] = {}
    for keyword_id, keyword in KEYWORD_NAMES.items():
        selected = [row for row in positives if int(row["keyword_id"]) == keyword_id]
        full = [float(row["duration_seconds"]) for row in selected]
        active = [
            float(row["silero_longest_active_seconds"])
            for row in selected
            if row["silero_longest_active_seconds"] is not None
        ]
        active_by_keyword[keyword] = {
            "full_clip_seconds": summarize_values(full),
            "active_speech_proxy_seconds": {
                **summarize_values(active),
                "available": len(selected),
                "missing": len(selected) - len(active),
            },
        }
    combined_active = [
        float(row["silero_longest_active_seconds"])
        for row in positives
        if row["silero_longest_active_seconds"] is not None
    ]

    boundary_config = BoundaryAuditConfig()
    fit = [
        row
        for row in records
        if duration_diagnostic_partition(str(row["utterance_id"]), boundary_config) == "fit"
    ]
    holdout = [
        row
        for row in records
        if duration_diagnostic_partition(str(row["utterance_id"]), boundary_config) == "holdout"
    ]
    fit_positive = [float(row["duration_seconds"]) for row in fit if int(row["label"]) == 1]
    fit_negative = [float(row["duration_seconds"]) for row in fit if int(row["label"]) == 0]
    if not fit_positive or not fit_negative:
        raise RuntimeError("duration diagnostic fit partition lost a class")
    direction = 1.0 if np.mean(fit_positive) >= np.mean(fit_negative) else -1.0
    holdout_labels = [int(row["label"]) for row in holdout]
    holdout_scores = [direction * float(row["duration_seconds"]) for row in holdout]
    duration_auc = binary_roc_auc(holdout_labels, holdout_scores)
    use_fixed = duration_auc >= boundary_config.duration_auc_trigger
    fixed_window_ms = (
        fixed_window_ms_from_train_positive_durations(
            [float(row["duration_seconds"]) for row in positives], boundary_config
        )
        if use_fixed
        else None
    )

    active_p90 = float(np.quantile(np.asarray(combined_active, dtype=np.float64), 0.90))
    try:
        rf_decision = select_long_rf_schedule(active_p90)
        rf_status = "GO"
        rf_error = None
    except NoValidRFSchedule as error:
        rf_status = "STOP_NO_VALID_LONG_RF_SCHEDULE"
        rf_error = str(error)
        rf_decision = error.decision

    feature_fields = (
        "duration_seconds",
        "leading_silence_seconds",
        "trailing_silence_seconds",
        "full_rms_dbfs",
        "peak_dbfs",
        "energy_active_span_seconds",
        "energy_active_fraction",
        "energy_active_components",
        "leading_edge_minus_full_rms_db",
        "trailing_edge_minus_full_rms_db",
        "exact_zero_fraction",
    )
    return {
        "scope": "official TRAIN only",
        "counts": {
            "positive": len(positives),
            "negative": len(negatives),
            "keyword_id": dict(sorted(Counter(int(row["keyword_id"]) for row in records).items())),
        },
        "native_format": "mono PCM16 16000 Hz",
        "duration_and_active_proxy": {
            "method": (
                "longest contiguous pinned Silero VAD segment at threshold=0.50, "
                "min speech=250ms, min silence=100ms, pad=30ms; not forced alignment"
            ),
            "by_keyword": active_by_keyword,
            "combined_positive_active_speech_proxy_seconds": {
                **summarize_values(combined_active),
                "available": len(positives),
                "missing": len(positives) - len(combined_active),
            },
        },
        "boundary_feature_distributions": {
            field: _class_feature_summary(records, field) for field in feature_fields
        },
        "duration_only_baseline": {
            "partition": boundary_config.as_dict(),
            "fit_count": len(fit),
            "holdout_count": len(holdout),
            "fit_positive_mean_seconds": float(np.mean(fit_positive)),
            "fit_negative_mean_seconds": float(np.mean(fit_negative)),
            "score_direction": "longer_is_positive" if direction > 0 else "shorter_is_positive",
            "holdout_roc_auc": duration_auc,
            "trigger_auc": boundary_config.duration_auc_trigger,
        },
        "representation_decision": {
            "kind": "fixed_end_anchored" if use_fixed else "natural_clips",
            "fixed_window_ms": fixed_window_ms,
            "rule": (
                "if TRAIN-only duration AUC >=0.70, use the TRAIN-positive p95 full-clip "
                "duration rounded up to 100ms and clipped to [2000,3000]ms"
            ),
        },
        "rf_design": {"status": rf_status, "error": rf_error, **rf_decision},
    }


def development_manifest_rows(
    split: str,
    positive_rows: Sequence[Mapping[str, object]],
    negative_rows: Sequence[Mapping[str, object]],
    audio_dir: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, object]]:
    if split not in ALLOWED_DEVELOPMENT_SPLITS:
        raise ValueError("only official TRAIN/DEV can be materialized; TEST is sealed")
    directory = Path(audio_dir)
    rows = sorted((*positive_rows, *negative_rows), key=lambda row: str(row["utt_id"]))
    output: list[dict[str, object]] = []
    for index, row in enumerate(rows, 1):
        utterance_id = str(row["utt_id"])
        path = directory / f"{utterance_id}.wav"
        with wave.open(str(path), "rb") as handle:
            header = {
                "sample_rate": handle.getframerate(),
                "channels": handle.getnchannels(),
                "sample_width_bytes": handle.getsampwidth(),
                "frame_count": handle.getnframes(),
            }
            compression = handle.getcomptype()
        if (
            header["sample_rate"],
            header["channels"],
            header["sample_width_bytes"],
            compression,
        ) != (16_000, 1, 2, "NONE"):
            raise RuntimeError(f"invalid Mobvoi native WAV format: {path}")
        output.append(
            {
                **_metadata_fields(row),
                "source_split": split,
                "audio_filename": path.name,
                **header,
                "duration_seconds": header["frame_count"] / header["sample_rate"],
            }
        )
        if progress is not None and (index % 5_000 == 0 or index == len(rows)):
            progress(f"{split.upper()} manifest headers {index}/{len(rows)}")
    return output
