from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from miniwakeword.mobvoi_phase0 import (
    METADATA_GROUPS,
    RF_SECONDS,
    audit_metadata,
    energy_active_span_seconds,
    select_phase0_verdict,
    sorted_id_sha256,
    summarize_values,
    target_policy,
    wav_header,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline


def _hex(value: int) -> str:
    return f"{value:032x}"


def _positive(utterance: int, speaker: int, keyword: int) -> dict[str, object]:
    return {
        "distance": "1m",
        "angle": "000",
        "noise_volume": "00db",
        "gender": "f",
        "age": "008",
        "keyword_id": keyword,
        "utt_id": _hex(utterance),
        "noise_type": "TV",
        "speaker_id": _hex(speaker),
    }


def _negative(utterance: int, speaker: int | None) -> dict[str, object]:
    return {"utt_id": _hex(utterance), "speaker_id": None if speaker is None else _hex(speaker), "keyword_id": -1}


def _groups() -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    value = 1
    for split_index, split in enumerate(("train", "dev", "test"), 1):
        result[f"p_{split}"] = [
            _positive(value, 100 + split_index, 0),
            _positive(value + 1, 100 + split_index, 1),
        ]
        value += 2
        result[f"n_{split}"] = [_negative(value, 200 + split_index), _negative(value + 1, None)]
        value += 2
    assert set(result) == set(METADATA_GROUPS)
    return result


def test_metadata_audit_enforces_disjoint_official_splits() -> None:
    summary = audit_metadata(_groups())
    assert summary["positive_speakers_by_split"] == {"train": 1, "dev": 1, "test": 1}
    assert summary["positive_speakers_union"] == 3
    assert not any(summary["utterance_id_pairwise_overlap"].values())
    assert not any(summary["known_speaker_id_pairwise_overlap"].values())


def test_metadata_audit_rejects_utterance_overlap() -> None:
    groups = _groups()
    groups["p_dev"][0]["utt_id"] = groups["p_train"][0]["utt_id"]
    try:
        audit_metadata(groups)
    except RuntimeError as error:
        assert "utterance IDs overlap" in str(error)
    else:
        raise AssertionError("overlap was not rejected")


def test_metadata_audit_rejects_speaker_overlap() -> None:
    groups = copy.deepcopy(_groups())
    groups["p_dev"][0]["speaker_id"] = groups["p_train"][0]["speaker_id"]
    groups["p_dev"][1]["speaker_id"] = groups["p_train"][0]["speaker_id"]
    try:
        audit_metadata(groups)
    except RuntimeError as error:
        assert "speaker IDs overlap" in str(error)
    else:
        raise AssertionError("speaker overlap was not rejected")


def test_single_target_policy_excludes_the_other_wake_word() -> None:
    assert target_policy(0, 0) == "positive"
    assert target_policy(1, 0) == "excluded_other_wake_word"
    assert target_policy(-1, 0) == "negative"
    assert target_policy(1, 1) == "positive"
    assert target_policy(0, 1) == "excluded_other_wake_word"


def test_quantiles_and_id_hash_are_deterministic() -> None:
    summary = summarize_values([1.0, 2.0, 3.0, 4.0])
    assert summary["median"] == 2.5
    assert sorted_id_sha256(["b", "a"]) == sorted_id_sha256(["a", "b"])


def test_wav_header_and_energy_proxy_are_deterministic() -> None:
    sample_rate = 16_000
    silence = np.zeros(sample_rate // 4, dtype=np.float32)
    time = np.arange(sample_rate // 2, dtype=np.float64) / sample_rate
    speech_like = (0.4 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    waveform = np.concatenate([silence, speech_like, silence])
    first = energy_active_span_seconds(waveform)
    second = energy_active_span_seconds(waveform.copy())
    assert first == second
    assert 0.45 <= first <= 0.60
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "sample.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes((waveform * 32767).astype("<i2").tobytes())
        header = wav_header(path)
    assert header["sample_rate"] == sample_rate
    assert header["channels"] == 1
    assert header["sample_width_bytes"] == 2
    assert abs(float(header["duration_seconds"]) - 1.0) < 1e-9


def test_phase0_uses_exact_frozen_same_model() -> None:
    model = CausalKWSBaseline(BaselineConfig())
    assert model.parameter_count() == 40_561
    assert model.receptive_field()["waveform_span_ms"] == RF_SECONDS * 1_000
    assert model.macs_per_second() == 2_018_400


def test_phase0_verdict_stops_when_both_medians_exceed_rf() -> None:
    summary = {
        "active_speech_proxy": {
            "primary": {
                "HiXiaowen": {"p25": 0.76, "median": 0.92},
                "NihaoWenwen": {"p25": 0.89, "median": 1.02},
            }
        }
    }
    result = select_phase0_verdict(summary)
    assert result["verdict"] == "STOP_RF_OR_DATA_MISMATCH"
    assert result["selected_target"] is None


class MobvoiPhase0Tests(unittest.TestCase):
    def test_metadata_integrity(self) -> None:
        test_metadata_audit_enforces_disjoint_official_splits()

    def test_utterance_overlap_guard(self) -> None:
        test_metadata_audit_rejects_utterance_overlap()

    def test_speaker_overlap_guard(self) -> None:
        test_metadata_audit_rejects_speaker_overlap()

    def test_target_policy(self) -> None:
        test_single_target_policy_excludes_the_other_wake_word()

    def test_deterministic_summaries(self) -> None:
        test_quantiles_and_id_hash_are_deterministic()

    def test_audio_diagnostics(self) -> None:
        test_wav_header_and_energy_proxy_are_deterministic()

    def test_same_model_fingerprint(self) -> None:
        test_phase0_uses_exact_frozen_same_model()

    def test_rf_stop_gate(self) -> None:
        test_phase0_verdict_stops_when_both_medians_exceed_rf()


if __name__ == "__main__":
    unittest.main()
