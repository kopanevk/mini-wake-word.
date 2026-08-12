from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import wave

import numpy as np

from miniwakeword.evaluation import InferenceRecord, PostprocessConfig
from miniwakeword.kanal_controlled import (
    AugmentationConfig,
    PositiveOnceBatchSampler,
    SamplerConfig,
    TARGET_FORMS,
    WaveExample,
    augment_waveform,
    build_near_duplicate_components,
    normalize_text,
    select_threshold_for_fa_budget,
    target_forms_in_tokens,
)
from miniwakeword.frontend import FrontendConfig, FrontendStats


def _row(utterance_id: str, transcript: str) -> dict[str, object]:
    normalized = normalize_text(transcript)
    return {
        "utterance_id": utterance_id,
        "tokens": normalized.split(),
        "duration": 3.0,
    }


def _example(utterance_id: str, label: int) -> WaveExample:
    return WaveExample(
        utterance_id=utterance_id,
        transcription="канал" if label else "погода",
        normalized_transcription="канал" if label else "погода",
        tokens=("канал",) if label else ("погода",),
        target_forms_present=("канал",) if label else (),
        target_position="first" if label else "none",
        label=label,
        duration_seconds=1.0,
        audio_path=f"/{utterance_id}.wav",
        sample_rate=16_000,
        clean_features=np.zeros((10, 40), dtype=np.float32),
    )


def test_target_family_and_normalization() -> None:
    assert TARGET_FORMS == (
        "канал",
        "канала",
        "каналу",
        "каналом",
        "канале",
        "каналы",
        "каналов",
        "каналам",
        "каналами",
        "каналах",
    )
    assert normalize_text("  Каналы, пожалуйста! ") == "каналы пожалуйста"
    assert target_forms_in_tokens(("включи", "каналы")) == ("каналы",)
    assert not target_forms_in_tokens(("канализация",))


def test_near_duplicate_component_groups_one_token_variation() -> None:
    rows = [
        _row("a", "алиса включи канал россия"),
        _row("b", "салют включи канал россия"),
        _row("c", "салют включи телеканал россия"),
        _row("d", "какая сегодня погода"),
    ]
    components = build_near_duplicate_components(rows)
    id_sets = [{str(row["utterance_id"]) for row in component} for component in components]
    assert {"a", "b", "c"} in id_sets
    assert {"d"} in id_sets


def test_positive_once_sampler_has_clear_epoch_semantics() -> None:
    labels = [1] * 267 + [0] * 4_905
    sampler = PositiveOnceBatchSampler(labels, SamplerConfig(), seed=17)
    statistics = sampler.statistics()
    assert statistics["total_batches"] == 9
    assert statistics["unique_positives"] == 267
    assert statistics["positive_presentations"] == 288
    assert statistics["presentations_per_positive_p50"] == 1.0
    assert statistics["presentations_per_positive_p95"] == 2.0
    assert statistics["unique_negatives"] == 288
    assert len(list(sampler)) == 9


def test_augmentation_is_finite_and_peak_safe() -> None:
    positive = _example("positive", 1)
    negative = _example("negative", 0)
    foreground = np.sin(np.linspace(0, 40, 16_000, dtype=np.float32)) * 0.8
    background = np.cos(np.linspace(0, 30, 12_000, dtype=np.float32)) * 0.7
    output, details = augment_waveform(
        positive,
        foreground,
        [negative],
        lambda _: background,
        np.random.default_rng(9),
        AugmentationConfig(
            clean_probability=0.0,
            gain_only_probability=0.0,
            background_only_probability=0.0,
            gain_and_background_probability=1.0,
        ),
    )
    assert output.shape == foreground.shape
    assert np.all(np.isfinite(output))
    assert np.max(np.abs(output)) <= 0.999001
    assert details["category"] == "gain_and_background"
    assert 5.0 <= float(details["snr_db"]) <= 20.0
    assert details["background_utterance_id"] == "negative"


def test_fa_budget_threshold_obeys_integer_event_budget() -> None:
    records = [
        InferenceRecord(
            utterance_id="p",
            label=1,
            duration_seconds=3_600.0,
            pooled_logit=0.0,
            temporal_logits=np.asarray([0.0, 0.0], dtype=np.float32),
            smoothed_probabilities=np.asarray([0.4, 0.9], dtype=np.float32),
        ),
        InferenceRecord(
            utterance_id="n",
            label=0,
            duration_seconds=3_600.0,
            pooled_logit=0.0,
            temporal_logits=np.asarray([0.0, 0.0], dtype=np.float32),
            smoothed_probabilities=np.asarray([0.2, 0.8], dtype=np.float32),
        ),
    ]
    _, zero = select_threshold_for_fa_budget(records, 0.0, PostprocessConfig())
    _, one = select_threshold_for_fa_budget(records, 1.0, PostprocessConfig())
    assert zero["false_activations"] == 0
    assert one["false_activations"] <= 1
    assert one["frr"] <= zero["frr"]


def test_clean_and_augmented_training_smoke() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_kanal_controlled.py"
    specification = importlib.util.spec_from_file_location("kanal_run_smoke", script_path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.frontend_stats_global = FrontendStats(
        mean=np.zeros(40, dtype=np.float32),
        std=np.ones(40, dtype=np.float32),
        frame_count=100,
        config_sha256=FrontendConfig().sha256(),
        train_manifest_sha256="synthetic",
    )
    generator = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        audio_path = root / "audio.wav"
        samples = np.asarray(0.1 * np.sin(np.linspace(0, 100, 8_000)), dtype=np.float32)
        pcm = np.asarray(np.clip(samples, -1, 1) * 32767, dtype="<i2")
        with wave.open(str(audio_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16_000)
            handle.writeframes(pcm.tobytes())

        def example(index: int, label: int) -> WaveExample:
            features = generator.normal(label * 0.25, 1.0, (48, 40)).astype(np.float32)
            return WaveExample(
                utterance_id=f"u{index}",
                transcription="канал" if label else "погода",
                normalized_transcription="канал" if label else "погода",
                tokens=("канал",) if label else ("погода",),
                target_forms_present=("канал",) if label else (),
                target_position="first" if label else "none",
                label=label,
                duration_seconds=0.5,
                audio_path=str(audio_path),
                sample_rate=16_000,
                clean_features=features,
            )

        train = [example(index, 1) for index in range(33)] + [example(100 + index, 0) for index in range(64)]
        validation = [example(300 + index, index % 2) for index in range(8)]
        for arm in ("CLEAN_BASELINE", "ACOUSTIC_AUGMENTATION"):
            _, result = module.train_one_run(
                arm=arm,
                seed=17,
                train_examples=train,
                validation_examples=validation,
                output=root,
                protocol_sha256="synthetic",
            )
            assert 1 <= result["selected_epoch"] <= 30
            assert 1 <= result["epochs_ran"] <= 30
            assert Path(root / ("clean" if arm == "CLEAN_BASELINE" else "augmented") / "checkpoints" / "seed_17.pt").exists()
