from __future__ import annotations

import json
import math
from pathlib import Path

from miniwakeword.data import sha256_file
from miniwakeword.hard_negative_mining import (
    HardNegativeBatchSampler,
    aggregate_rank_hardness,
    audit_negative_row,
)
from miniwakeword.kanal_controlled import PositiveOnceBatchSampler, SamplerConfig, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "hard_negative_mining"


def negative_row(utterance_id: str, transcript: str) -> dict[str, object]:
    tokens = transcript.split()
    return {
        "utterance_id": utterance_id,
        "label": 0,
        "transcription": transcript,
        "normalized_transcription": transcript,
        "tokens": tokens,
        "duration": 2.0,
        "source_split": "train",
        "split": "train",
    }


def test_rank_aggregation_is_deterministic_and_uses_all_three_seeds() -> None:
    scores = {
        17: {"a": 3.0, "b": 2.0, "c": 1.0},
        29: {"a": 1.0, "b": 3.0, "c": 2.0},
        43: {"a": 2.0, "b": 3.0, "c": 1.0},
    }
    first = aggregate_rank_hardness(scores)
    second = aggregate_rank_hardness({seed: dict(reversed(list(values.items()))) for seed, values in scores.items()})
    assert first == second
    assert [row["utterance_id"] for row in first] == ["b", "a", "c"]
    assert all(set(row["per_seed"]) == {"17", "29", "43"} for row in first)


def test_label_suspect_is_excluded_but_telekanal_stays_negative() -> None:
    suspect = audit_negative_row(negative_row("bad", "покажи канал россия"))
    assert suspect.status == "LABEL_SUSPECT"
    assert not suspect.eligible
    compound = audit_negative_row(negative_row("ok", "покажи телеканал россия"))
    assert compound.status == "AUDIT_OK"
    assert compound.category == "FROZEN_NON_TARGET_TELEKANAL_COMPOUND"
    assert compound.eligible


def test_hard_sampler_has_exact_50_50_negative_source_slots_and_original_positive_order() -> None:
    utterance_ids = [f"p{index}" for index in range(267)] + [f"n{index}" for index in range(800)]
    labels = [1] * 267 + [0] * 800
    hard_ids = [f"n{index}" for index in range(80)]
    hard = HardNegativeBatchSampler(labels, utterance_ids, hard_ids, seed=17)
    original = PositiveOnceBatchSampler(labels, SamplerConfig(), seed=17)
    hard_positive, random_negative, hard_negative = hard.epoch_indices()
    original_positive, _ = original.epoch_indices()
    assert hard_positive.tolist() == original_positive.tolist()
    assert len(hard) == 9
    assert random_negative.size == 9 * 16
    assert hard_negative.size == 9 * 16
    statistics = hard.statistics()
    assert statistics["random_source_slots_per_batch"] == 16
    assert statistics["hard_source_slots_per_batch"] == 16
    assert statistics["unique_positives"] == 267
    assert math.isclose(statistics["presentations_per_positive_mean"], 288 / 267)


def test_frozen_hard_pool_scope_hash_and_prior_immutability() -> None:
    protocol_path = OUTPUT / "protocol.json"
    assert protocol_path.exists(), "run prepare_hard_negative_mining.py before this integration test"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["status"] == "FROZEN_BEFORE_HARD_NEGATIVE_GRADIENTS"
    assert protocol["mining"]["source"] == "TRAIN_NEGATIVE only"
    hard_path = OUTPUT / "hard_negative_pool_ids.txt"
    expected_hash = protocol["frozen_input_sha256"][
        "artifacts/hard_negative_mining/hard_negative_pool_ids.txt"
    ]
    assert sha256_file(hard_path) == expected_hash
    hard_ids = hard_path.read_text(encoding="utf-8").splitlines()
    assert len(hard_ids) == 464 == len(set(hard_ids))

    train_rows = read_jsonl(ROOT / protocol["split"]["train_snapshot"])
    validation_rows = read_jsonl(ROOT / protocol["split"]["validation_snapshot"])
    train_negative_ids = {
        str(row["utterance_id"]) for row in train_rows if int(row["label"]) == 0
    }
    validation_ids = {str(row["utterance_id"]) for row in validation_rows}
    assert set(hard_ids) <= train_negative_ids
    assert not set(hard_ids) & validation_ids
    assert all(str(row["source_split"]) != "test" for row in train_rows)
    assert not any(
        sealed_name in relative
        for relative in protocol["frozen_input_sha256"]
        for sealed_name in ("test_positive", "final_fa_holdout", "phonetic_confusable")
    )
    # Original split construction already proved cross-pool disjointness; the
    # runtime test deliberately does not open sealed manifests again.
    for relative, expected in protocol["prior_immutable_sha256"].items():
        assert sha256_file(ROOT / relative) == expected
