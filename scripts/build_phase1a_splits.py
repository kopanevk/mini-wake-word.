#!/usr/bin/env python3
"""Build the frozen, utterance-level Phase 1A split manifests.

This script is metadata-only. It never downloads, decodes, slices, augments, or
otherwise modifies audio. The source ``train`` label is treated only as the
upstream Golos partition: rows assigned outside TRAIN are permanently held out
before any Phase 1 processing.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "golos"
OUTPUT = ROOT / "data" / "splits"

TARGET = "алиса"
SEED = "miniwakeword-phase1a-v1"
POSITIVE_SPLIT_SEED = "miniwakeword-phase1a-positive-v2"
FA_TRAIN_NEGATIVE_TARGET_SECONDS = 5 * 3600
ASSISTANT_EXAMPLES_PER_TOKEN = 8
VALIDATION_POSITIVE_POSITION_QUOTAS = {"first": 4, "middle": 15, "last": 0}
ADDITIONAL_TEST_POSITIVE_POSITION_QUOTAS = {"first": 2, "middle": 9, "last": 0}

REQUESTED_CONFUSABLES = {
    "алисе",
    "алису",
    "алисы",
    "алисой",
    "алисою",
    "лиса",
    "лариса",
    "анфиса",
    "алексей",
}
OTHER_ASSISTANT_TOKENS = {"алекса", "афина", "джой", "маруся", "салют", "сбер", "сири", "гугл", "google"}
MANIFESTS = {
    "train": OUTPUT / "train_ids.txt",
    "validation": OUTPUT / "val_ids.txt",
    "positive_test": OUTPUT / "test_positive_ids.txt",
    "fa_negative": OUTPUT / "fa_negative_ids.txt",
    "confusable": OUTPUT / "confusable_ids.txt",
}


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def load_rows(split: str) -> list[dict]:
    path = CACHE / f"farfield_{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["normalized_transcription"] = normalize_text(row.get("transcription"))
        row["tokens"] = row["normalized_transcription"].split()
        row["positive"] = TARGET in row["tokens"]
    return rows


def group_by_transcript(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[row["normalized_transcription"]].append(row)
    return dict(groups)


def stable_key(label: str, value: str) -> str:
    return hashlib.sha256(f"{SEED}|{label}|{value}".encode("utf-8")).hexdigest()


def positive_stable_key(label: str, value: str) -> str:
    return hashlib.sha256(f"{POSITIVE_SPLIT_SEED}|{label}|{value}".encode("utf-8")).hexdigest()


def target_position(row: dict) -> str:
    index = row["tokens"].index(TARGET)
    if index == 0:
        return "first"
    if index == len(row["tokens"]) - 1:
        return "last"
    return "middle"


def select_positive_transcript_groups(
    groups: dict[str, list[dict]],
    quotas: dict[str, int],
    label: str,
    excluded: set[str] | None = None,
) -> set[str]:
    """Select exact row counts while keeping repeated transcripts together."""
    excluded = excluded or set()
    selected: set[str] = set()
    for position, quota in quotas.items():
        candidates = [
            transcript
            for transcript, group in groups.items()
            if transcript not in excluded and target_position(group[0]) == position
        ]
        candidates.sort(key=lambda transcript: positive_stable_key(f"{label}:{position}", transcript))
        remaining = quota
        for transcript in candidates:
            group_size = len(groups[transcript])
            if group_size > remaining:
                continue
            selected.add(transcript)
            remaining -= group_size
            if remaining == 0:
                break
        if remaining:
            raise RuntimeError(f"cannot satisfy {label}/{position} positive quota; missing {remaining} rows")
    return selected


def row_sort_key(row: dict) -> tuple[int, int]:
    split_order = {"train": 0, "validation": 1, "test": 2}
    return split_order[row["split"]], row["row_index"]


def write_manifest(path: Path, rows: list[dict]) -> None:
    content = "".join(f"{row['utterance_id']}\n" for row in sorted(rows, key=row_sort_key))
    path.write_text(content, encoding="utf-8")


def summarize(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["positive"]]
    negatives = [row for row in rows if not row["positive"]]
    return {
        "utterances": len(rows),
        "positive_utterances": len(positives),
        "negative_utterances": len(negatives),
        "hours": sum(row["duration"] for row in rows) / 3600,
        "positive_hours": sum(row["duration"] for row in positives) / 3600,
        "negative_hours": sum(row["duration"] for row in negatives) / 3600,
        "source_split_counts": dict(collections.Counter(row["split"] for row in rows)),
    }


def main() -> None:
    source_rows = {split: load_rows(split) for split in ("train", "validation", "test")}
    train_rows = source_rows["train"]
    validation_rows = source_rows["validation"]
    test_rows = source_rows["test"]

    external_transcripts = {
        row["normalized_transcription"]
        for row in validation_rows + test_rows
        if row["normalized_transcription"]
    }
    validation_transcripts = {
        row["normalized_transcription"] for row in validation_rows if row["normalized_transcription"]
    }

    train_positive_groups = group_by_transcript([row for row in train_rows if row["positive"]])
    validation_positive_transcripts = select_positive_transcript_groups(
        train_positive_groups,
        VALIDATION_POSITIVE_POSITION_QUOTAS,
        "validation",
    )
    additional_test_positive_transcripts = select_positive_transcript_groups(
        train_positive_groups,
        ADDITIONAL_TEST_POSITIVE_POSITION_QUOTAS,
        "test",
        excluded=validation_positive_transcripts,
    )
    validation_positive_rows = [
        row
        for transcript in validation_positive_transcripts
        for row in train_positive_groups[transcript]
    ]
    additional_test_positive_rows = [
        row
        for transcript in additional_test_positive_transcripts
        for row in train_positive_groups[transcript]
    ]
    validation_positive_ids = {row["utterance_id"] for row in validation_positive_rows}
    additional_test_positive_ids = {row["utterance_id"] for row in additional_test_positive_rows}

    # Remove upstream-train rows whose exact normalized transcript already
    # occurs in an official validation/test row. This is stricter than the
    # utterance-level requirement and avoids a preventable text shortcut.
    train_cross_split_duplicates = {
        row["utterance_id"]
        for row in train_rows
        if row["normalized_transcription"] and row["normalized_transcription"] in external_transcripts
    }
    eligible_train_negatives = [
        row
        for row in train_rows
        if not row["positive"]
        and row.get("transcription") is not None
        and row["utterance_id"] not in train_cross_split_duplicates
    ]
    train_negative_groups = group_by_transcript(eligible_train_negatives)

    # The lexical part contains every available upstream-train negative with a
    # requested variant or token at spelling edit distance <= 1. Acoustic
    # confusability is intentionally not asserted.
    direct_confusable_transcripts = {
        transcript
        for transcript, group in train_negative_groups.items()
        if any(
            token in REQUESTED_CONFUSABLES or levenshtein(token, TARGET) <= 1
            for token in group[0]["tokens"]
            if token != TARGET
        )
    }

    # Add a small deterministic challenge sample for other assistant/wake-word
    # contexts without consuming the ordinary-negative training pool.
    assistant_confusable_transcripts: set[str] = set()
    for token in sorted(OTHER_ASSISTANT_TOKENS):
        candidates = [
            transcript
            for transcript, group in train_negative_groups.items()
            if transcript not in direct_confusable_transcripts and token in group[0]["tokens"]
        ]
        candidates.sort(key=lambda transcript: stable_key(f"assistant:{token}", transcript))
        assistant_confusable_transcripts.update(candidates[:ASSISTANT_EXAMPLES_PER_TOKEN])

    confusable_transcripts = direct_confusable_transcripts | assistant_confusable_transcripts
    confusable_rows = [
        row
        for transcript in confusable_transcripts
        for row in train_negative_groups[transcript]
    ]
    confusable_ids = {row["utterance_id"] for row in confusable_rows}

    # Reserve a deterministic five-hour sample of upstream-train negatives.
    # Whole normalized-transcript groups move together so train and FA holdout
    # do not share exact transcripts.
    fa_train_groups = [
        (transcript, group)
        for transcript, group in train_negative_groups.items()
        if transcript not in confusable_transcripts
    ]
    fa_train_groups.sort(key=lambda item: stable_key("fa", item[0]))
    fa_train_rows: list[dict] = []
    fa_train_seconds = 0.0
    for _, group in fa_train_groups:
        if fa_train_seconds >= FA_TRAIN_NEGATIVE_TARGET_SECONDS:
            break
        fa_train_rows.extend(group)
        fa_train_seconds += sum(row["duration"] for row in group)
    fa_train_ids = {row["utterance_id"] for row in fa_train_rows}

    # Official-test negatives remain the core final FA corpus. One row with a
    # missing transcription and rows duplicating validation transcripts are
    # excluded rather than claiming them as independent target-free evidence.
    fa_test_rows = [
        row
        for row in test_rows
        if not row["positive"]
        and row.get("transcription") is not None
        and row["normalized_transcription"] not in validation_transcripts
    ]

    assignments = {
        "train": [
            row
            for row in train_rows
            if row["utterance_id"] not in train_cross_split_duplicates
            and row["utterance_id"] not in confusable_ids
            and row["utterance_id"] not in fa_train_ids
            and row["utterance_id"] not in validation_positive_ids
            and row["utterance_id"] not in additional_test_positive_ids
        ]
        + [row for row in validation_rows if row["positive"]],
        "validation": [row for row in validation_rows if not row["positive"]] + validation_positive_rows,
        "positive_test": [row for row in test_rows if row["positive"]] + additional_test_positive_rows,
        "fa_negative": fa_train_rows + fa_test_rows,
        "confusable": confusable_rows,
    }

    # Utterance disjointness is a hard invariant. Transcript overlap is reported
    # but is not treated as proof of recording leakage.
    id_sets = {name: {row["utterance_id"] for row in rows} for name, rows in assignments.items()}
    for name, ids in id_sets.items():
        if len(ids) != len(assignments[name]):
            raise RuntimeError(f"duplicate utterance ID inside {name}")
    transcript_overlaps: dict[str, list[str]] = {}
    for left_index, left in enumerate(assignments):
        for right in list(assignments)[left_index + 1 :]:
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                raise RuntimeError(f"utterance overlap between {left} and {right}: {sorted(overlap)[:3]}")
            left_texts = {row["normalized_transcription"] for row in assignments[left] if row["normalized_transcription"]}
            right_texts = {row["normalized_transcription"] for row in assignments[right] if row["normalized_transcription"]}
            transcript_overlap = left_texts & right_texts
            if transcript_overlap:
                transcript_overlaps[f"{left}__{right}"] = sorted(transcript_overlap)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, path in MANIFESTS.items():
        write_manifest(path, assignments[name])

    assigned_ids = set().union(*id_sets.values())
    all_rows = train_rows + validation_rows + test_rows
    unassigned = [row for row in all_rows if row["utterance_id"] not in assigned_ids]
    summary = {
        "seed": SEED,
        "positive_split_seed": POSITIVE_SPLIT_SEED,
        "source_positive_counts": {
            split: sum(row["positive"] for row in source_rows[split])
            for split in ("train", "validation", "test")
        },
        "positive_design": {
            "train": 65,
            "validation": 19,
            "positive_test": 19,
            "validation_upstream_train_rows": len(validation_positive_rows),
            "positive_test_upstream_train_rows": len(additional_test_positive_rows),
            "positive_test_official_test_rows": sum(row["positive"] for row in test_rows),
        },
        "fa_train_negative_target_hours": FA_TRAIN_NEGATIVE_TARGET_SECONDS / 3600,
        "assignments": {name: summarize(rows) for name, rows in assignments.items()},
        "fa_negative_source_breakdown": {
            split: summarize([row for row in assignments["fa_negative"] if row["split"] == split])
            for split in ("train", "test")
        },
        "fa_zero_event_95pct_upper_bound_per_hour": 3 / summarize(assignments["fa_negative"])["negative_hours"],
        "direct_lexical_confusable_transcripts": len(direct_confusable_transcripts),
        "assistant_challenge_transcripts": len(assistant_confusable_transcripts),
        "unassigned": summarize(unassigned),
        "cross_manifest_utterance_overlap": 0,
        "cross_manifest_normalized_transcript_overlap": sum(len(values) for values in transcript_overlaps.values()),
        "normalized_transcript_overlaps_by_manifest_pair": transcript_overlaps,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
