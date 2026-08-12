#!/usr/bin/env python3
"""Create and freeze the metadata-only ``канал`` controlled-KWS protocol."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.evaluation import PostprocessConfig, poisson_exact_rate_interval  # noqa: E402
from miniwakeword.frontend import FrontendConfig  # noqa: E402
from miniwakeword.kanal_controlled import (  # noqa: E402
    AugmentationConfig,
    CheckpointConfig,
    KanalTrainingConfig,
    REVISION,
    SOURCE,
    SPLIT_SEED,
    SamplerConfig,
    TARGET_FORMS,
    TARGET_LEMMA,
    TRAINING_SEEDS,
    ValidationGateConfig,
    assign_negative_components,
    assign_positive_components,
    atomic_write_text,
    build_exact_transcript_components,
    build_near_duplicate_components,
    development_snapshot,
    ids_text,
    normalize_text,
    primary_target_position,
    sha256_file,
    summarize_rows,
    target_forms_in_tokens,
    target_occurrence_positions,
    token_is_confusable,
    write_json,
    write_jsonl,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline  # noqa: E402


EXPECTED_SOURCE_ROWS = {"train": 9570, "validation": 933, "test": 1916}
POSITIVE_TARGETS = {"train_positive": 267, "validation_positive": 57, "test_positive": 58}
NEGATIVE_TARGET_HOURS = {"train_negative": 5.0, "validation_negative": 3.5}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "cache" / "golos")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "kanal_controlled",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "kanal_split_design.md",
    )
    parser.add_argument("--split-only", action="store_true", help="omit protocol/report for deterministic QC")
    parser.add_argument(
        "--replace-pregradient",
        action="store_true",
        help="replace a draft protocol only if no frontend stats/checkpoints exist",
    )
    return parser.parse_args()


def load_rows(metadata_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    malformed = 0
    null_transcripts = 0
    input_files: dict[str, object] = {}
    for source_split in ("train", "validation", "test"):
        path = metadata_dir / f"farfield_{source_split}.jsonl"
        split_rows = 0
        split_seconds = 0.0
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                malformed += 1
                raise RuntimeError(f"malformed metadata {path}:{line_number}: {error}") from error
            utterance_id = str(raw.get("utterance_id") or "")
            if not utterance_id or utterance_id in seen_ids:
                raise RuntimeError(f"missing/duplicate utterance ID {path}:{line_number}")
            if (
                raw.get("source") != SOURCE
                or raw.get("revision") != REVISION
                or raw.get("domain") != "farfield"
                or raw.get("split") != source_split
            ):
                raise RuntimeError(f"unexpected source/revision/domain/split {path}:{line_number}")
            duration = float(raw["duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise RuntimeError(f"invalid duration {path}:{line_number}")
            transcription = raw.get("transcription")
            if transcription is None:
                null_transcripts += 1
            normalized = normalize_text(transcription)
            tokens = tuple(normalized.split()) if normalized else ()
            forms = target_forms_in_tokens(tokens)
            row: dict[str, object] = {
                "utterance_id": utterance_id,
                "source": SOURCE,
                "revision": REVISION,
                "config": str(raw.get("config") or "default"),
                "split": source_split,
                "source_split": source_split,
                "row_index": int(raw["row_index"]),
                "transcription": "" if transcription is None else str(transcription),
                "normalized_transcription": normalized,
                "tokens": list(tokens),
                "duration": duration,
                "sample_rate": int(raw["sample_rate"]),
                "channels": int(raw["channels"]),
                "audio_asset_url": str(raw["audio_asset_url"]),
                "audio_reference": str(raw["audio_reference"]),
                "label": int(bool(forms)),
                "target_forms_present": list(forms),
                "target_position": primary_target_position(tokens),
            }
            rows.append(row)
            seen_ids.add(utterance_id)
            split_rows += 1
            split_seconds += duration
        if split_rows != EXPECTED_SOURCE_ROWS[source_split]:
            raise RuntimeError(f"unexpected {source_split} rows: {split_rows}")
        input_files[source_split] = {
            "path": str(path.relative_to(ROOT)),
            "rows": split_rows,
            "hours": split_seconds / 3600.0,
            "sha256": sha256_file(path),
        }
    return rows, {
        "total_rows": len(rows),
        "unique_utterance_ids": len(seen_ids),
        "malformed_json_lines": malformed,
        "null_transcripts": null_transcripts,
        "input_files": input_files,
    }


def exact_overlap(assignments: dict[str, list[dict[str, object]]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    names = list(assignments)
    for left_index, left in enumerate(names):
        left_text = {
            str(row["normalized_transcription"])
            for row in assignments[left]
            if row["normalized_transcription"]
        }
        for right in names[left_index + 1 :]:
            right_text = {
                str(row["normalized_transcription"])
                for row in assignments[right]
                if row["normalized_transcription"]
            }
            overlap = sorted(left_text & right_text)
            if overlap:
                result[f"{left}__{right}"] = overlap
    return result


def assert_disjoint(assignments: dict[str, list[dict[str, object]]]) -> None:
    names = list(assignments)
    id_sets = {
        name: {str(row["utterance_id"]) for row in rows}
        for name, rows in assignments.items()
    }
    for name, ids in id_sets.items():
        if len(ids) != len(assignments[name]):
            raise RuntimeError(f"duplicate ID inside {name}")
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                raise RuntimeError(f"ID overlap {left}/{right}: {sorted(overlap)[:3]}")


def markdown_report(inventory: dict[str, object], protocol: dict[str, object]) -> str:
    assignments = inventory["assignments"]
    assert isinstance(assignments, dict)
    rows = []
    display = (
        ("TRAIN positive", "train_positive"),
        ("VALIDATION positive", "validation_positive"),
        ("sealed TEST positive", "test_positive"),
        ("TRAIN negative", "train_negative"),
        ("VALIDATION negative", "validation_negative"),
        ("sealed FINAL FA holdout", "final_fa_holdout"),
        ("sealed PHONETIC_CONFUSABLE", "phonetic_confusable"),
    )
    for label, key in display:
        value = assignments[key]
        rows.append(
            f"| {label} | {value['utterances']:,} | {value['positive_utterances']:,} | "
            f"{value['negative_utterances']:,} | {value['hours']:.6f} |"
        )
    validation = assignments["validation_negative"]
    primary = protocol["evaluation"]["primary_operating_point"]
    positive_summary = inventory["positive_summary"]
    leakage = inventory["leakage_checks"]
    manifest_hashes = inventory["manifest_sha256"]
    return f"""# `канал` controlled KWS — frozen split design

## Status

Target is frozen as the lemma-family **`канал`**. This preparation step is metadata-only: no gradients, feature extraction, or TEST/FA/confusable evaluation occurred.

Included forms: `{', '.join(TARGET_FORMS)}`.

## Frozen assignments

| pool | utterances | positives | negatives | hours |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

All {positive_summary['utterances']} unique positive utterances are assigned once. Their {positive_summary['target_occurrences']} target occurrences are split before any slicing or augmentation. The custom split ignores official Golos partitions as experiment boundaries; upstream split counts remain provenance only.

Positive grouping keeps exact normalized transcripts together. For target-free transcripts, a stricter near-duplicate relation is used before negative-pool assignment: assistant/number canonicalization followed by at most one whole-token insertion, deletion, or substitution for transcripts of at least four tokens.

## Validation FA/hour resolution

VALIDATION negatives provide **{validation['negative_hours']:.6f} h**. One observed event changes the empirical rate by **{validation['one_event_fa_per_hour_step']:.6f} FA/h**. The approximate zero-event upper bound is `3/T = {validation['zero_event_approx_one_sided_95_upper_fa_per_hour']:.6f} FA/h`; the exact two-sided Garwood 95% upper bound is **{validation['zero_event_exact_two_sided_95_upper_fa_per_hour']:.6f} FA/h**.

The primary operating point was frozen before training at **{primary['fa_per_hour']} FA/h**. Threshold selection uses the lowest validation threshold with observed events no greater than `floor(budget × T)`. It does not require zero observed false activations. Nearby operating points are also reported, but only the 1.0 FA/h point is primary.

## Integrity guarantees

- Cross-pool utterance-ID overlap: **{leakage['cross_pool_utterance_id_overlap']}**.
- Cross-pool exact normalized-transcript overlap: **{leakage['cross_pool_exact_transcript_overlap']}**.
- Cross-pool predeclared near-duplicate component overlap within each label: **{leakage['cross_pool_near_component_overlap']}**.
- Malformed metadata lines: **{inventory['source_qc']['malformed_json_lines']}**; duplicate source IDs: **0**.
- One null-transcript 0.1 s source row is quarantined and is not declared negative evidence.
- Positive-form absence was asserted for every negative pool.
- Split happens at original `utterance_id`/source-row level. Every later view inherits that assignment.

Speaker/session/original-recording IDs are absent from the available metadata. Therefore utterance and transcript disjointness are verifiable, but speaker/session/recording disjointness is not.

## Sampler and sealed evaluation data

The sampler is frozen at 32 positives + 32 negatives per batch, with `ceil(N_train_positive/32)` batches per epoch. Every TRAIN positive appears once per epoch before only the minimal fill repetitions; negative examples are drawn without replacement within the epoch until needed. The exact per-seed presentation statistics are recorded during training and must be identical between CLEAN and AUGMENTED arms.

Only `development_train.jsonl` and `development_validation.jsonl` may be opened by the training script. Custom TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE manifests are sealed after this preparation and are excluded from the protocol's model-development read set.

## Frozen hashes

The full hashes are stored in `protocol.json`. Key manifests:

| manifest | SHA-256 |
| --- | --- |
{chr(10).join(f'| `{name}` | `{value}` |' for name, value in manifest_hashes.items())}

## Limitations

- Only **382 real positive utterances** exist; stochastic augmentation does not create new independent observations.
- Speaker/session metadata are absent.
- Golos farfield consists of cut utterances, not an always-on stream.
- Only the existing compact Standard Causal Conv1D is tested.
- Production low-FA/hour claims require substantially more independent negative audio.

TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE remain unopened for model development.
"""


def main() -> None:
    args = parse_args()
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and not args.split_only and not args.replace_pregradient:
        raise RuntimeError(f"frozen protocol already exists; refusing to overwrite: {protocol_path}")
    if protocol_path.exists() and args.replace_pregradient:
        forbidden_evidence = list(args.output.glob("clean/checkpoints/*.pt")) + list(
            args.output.glob("augmented/checkpoints/*.pt")
        ) + list(args.output.glob("frontend_stats/*.npz"))
        if forbidden_evidence:
            raise RuntimeError(
                "cannot replace protocol after experiment processing began: "
                + ", ".join(str(path) for path in forbidden_evidence[:3])
            )
        write_json(
            args.output / "preflight_rejected_scope.json",
            {
                "rejected_protocol_sha256": sha256_file(protocol_path),
                "experiment_gradients_run": False,
                "reason": (
                    "draft development assignment included upstream source-split=test rows; "
                    "replaced before gradients with a stricter source-test sealed scope"
                ),
            },
        )

    rows, source_qc = load_rows(args.metadata_dir)
    positives = [row for row in rows if bool(row["label"])]
    null_rows = [row for row in rows if not row["normalized_transcription"]]
    negatives = [row for row in rows if not bool(row["label"]) and row["normalized_transcription"]]
    positive_occurrences = sum(
        sum(target_occurrence_positions(tuple(row["tokens"])).values()) for row in positives
    )
    if len(positives) != 382 or positive_occurrences != 401:
        raise RuntimeError(f"unexpected target inventory: {len(positives)} positives/{positive_occurrences} occurrences")

    positive_components = build_exact_transcript_components(positives)
    source_test_positive_components = [
        component
        for component in positive_components
        if any(str(row["source_split"]) == "test" for row in component)
    ]
    remaining_positive_components = [
        component for component in positive_components if component not in source_test_positive_components
    ]
    source_test_positive_rows = [row for component in source_test_positive_components for row in component]
    remaining_test_target = POSITIVE_TARGETS["test_positive"] - len(source_test_positive_rows)
    if remaining_test_target < 0:
        raise RuntimeError(
            f"source-test near-components exceed custom TEST target: {len(source_test_positive_rows)}"
        )
    positive_assignments = assign_positive_components(
        remaining_positive_components,
        {
            "train_positive": POSITIVE_TARGETS["train_positive"],
            "validation_positive": POSITIVE_TARGETS["validation_positive"],
            "test_positive": remaining_test_target,
        },
    )
    positive_assignments["test_positive"].extend(source_test_positive_rows)

    negative_components = build_near_duplicate_components(negatives)
    confusable_components = [
        component
        for component in negative_components
        if any(token_is_confusable(str(token)) for row in component for token in row["tokens"])
    ]
    ordinary_components = [component for component in negative_components if component not in confusable_components]
    source_test_negative_components = [
        component
        for component in ordinary_components
        if any(str(row["source_split"]) == "test" for row in component)
    ]
    development_source_negative_components = [
        component for component in ordinary_components if component not in source_test_negative_components
    ]
    confusable_rows = [row for component in confusable_components for row in component]
    source_test_negative_rows = [
        row for component in source_test_negative_components for row in component
    ]
    development_source_hours = sum(
        float(row["duration"])
        for component in development_source_negative_components
        for row in component
    ) / 3600.0
    additional_fa_target_hours = development_source_hours - sum(NEGATIVE_TARGET_HOURS.values())
    if additional_fa_target_hours < 1.5:
        raise RuntimeError(
            f"insufficient non-test negative duration: additional FA={additional_fa_target_hours:.3f} h"
        )
    negative_assignments = assign_negative_components(
        development_source_negative_components,
        {**NEGATIVE_TARGET_HOURS, "final_fa_holdout": additional_fa_target_hours},
    )
    negative_assignments["final_fa_holdout"].extend(source_test_negative_rows)
    final_fa_hours = sum(
        float(row["duration"]) for row in negative_assignments["final_fa_holdout"]
    ) / 3600.0
    if final_fa_hours < 3.5:
        raise RuntimeError(f"final FA holdout is too short after strict source-test sealing: {final_fa_hours:.3f} h")

    assignments = {
        **positive_assignments,
        **negative_assignments,
        "phonetic_confusable": confusable_rows,
    }
    for name in ("train_negative", "validation_negative", "final_fa_holdout", "phonetic_confusable"):
        if any(bool(row["label"]) or target_forms_in_tokens(tuple(row["tokens"])) for row in assignments[name]):
            raise RuntimeError(f"positive form leaked into {name}")
    assert_disjoint(assignments)
    overlaps = exact_overlap(assignments)
    if overlaps:
        raise RuntimeError(f"cross-pool exact transcript leakage: {list(overlaps)[:3]}")

    train_rows = assignments["train_positive"] + assignments["train_negative"]
    validation_rows = assignments["validation_positive"] + assignments["validation_negative"]
    if any(str(row["source_split"]) == "test" for row in train_rows + validation_rows):
        raise RuntimeError("strict scope guard: upstream source-split=test leaked into development")
    split_dir = args.output / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, assigned in assignments.items():
        atomic_write_text(split_dir / f"{name}_ids.txt", ids_text(assigned))
    write_jsonl(split_dir / "development_train.jsonl", development_snapshot(train_rows))
    write_jsonl(split_dir / "development_validation.jsonl", development_snapshot(validation_rows))

    near_component_assignments: dict[str, set[str]] = {}
    for name, assigned in assignments.items():
        label = "positive" if name.endswith("positive") else "negative"
        for component in (positive_components if label == "positive" else negative_components):
            component_ids = {str(row["utterance_id"]) for row in component}
            if component_ids & {str(row["utterance_id"]) for row in assigned}:
                key = f"{label}:{'|'.join(sorted(component_ids))}"
                if key in near_component_assignments and name not in near_component_assignments[key]:
                    raise RuntimeError(f"near-duplicate component split across pools: {key[:120]}")
                near_component_assignments.setdefault(key, set()).add(name)
    cross_near = sum(1 for names in near_component_assignments.values() if len(names) > 1)
    if cross_near:
        raise RuntimeError(f"near-duplicate component overlap: {cross_near}")

    summaries = {name: summarize_rows(assigned) for name, assigned in assignments.items()}
    for name in ("validation_negative", "final_fa_holdout"):
        hours = float(summaries[name]["negative_hours"])
        summaries[name]["one_event_fa_per_hour_step"] = 1.0 / hours
        summaries[name]["zero_event_approx_one_sided_95_upper_fa_per_hour"] = 3.0 / hours
        summaries[name]["zero_event_exact_two_sided_95_upper_fa_per_hour"] = poisson_exact_rate_interval(0, hours)[1]

    manifest_paths = sorted(split_dir.glob("*.txt")) + sorted(split_dir.glob("development_*.jsonl"))
    manifest_hashes = {path.name: sha256_file(path) for path in manifest_paths}
    inventory = {
        "experiment": "kanal-controlled-kws-v1",
        "split_seed": SPLIT_SEED,
        "target_lemma": TARGET_LEMMA,
        "included_forms": list(TARGET_FORMS),
        "source_qc": source_qc,
        "positive_summary": summarize_rows(positives),
        "quarantined_null_transcript_rows": [
            {"utterance_id": row["utterance_id"], "duration": row["duration"]} for row in null_rows
        ],
        "positive_grouping_rule": "exact normalized transcript",
        "near_duplicate_rule": (
            "negative pools only: exact canonical transcript after assistant/number replacement, plus "
            "<=1 whole-token insertion/deletion/substitution for canonical transcripts with >=4 tokens"
        ),
        "positive_exact_components": len(positive_components),
        "negative_near_components": len(negative_components),
        "largest_positive_near_component": max(map(len, positive_components)),
        "largest_negative_near_component": max(map(len, negative_components)),
        "strict_source_test_scope": {
            "development_source_test_rows": 0,
            "source_test_positive_near_component_rows_in_sealed_test": len(source_test_positive_rows),
            "source_test_negative_near_component_rows_in_sealed_pools": sum(
                str(row["source_split"]) == "test"
                for row in assignments["final_fa_holdout"] + assignments["phonetic_confusable"]
            ),
        },
        "assignments": summaries,
        "leakage_checks": {
            "cross_pool_utterance_id_overlap": 0,
            "cross_pool_exact_transcript_overlap": 0,
            "cross_pool_near_component_overlap": cross_near,
            "speaker_session_disjointness": "unverifiable: metadata absent",
            "source_recording_disjointness": "utterance/source-row IDs disjoint; original recording IDs absent",
        },
        "manifest_sha256": manifest_hashes,
    }
    write_json(split_dir / "split_inventory.json", inventory)
    if args.split_only:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        return

    required_code = (
        "src/miniwakeword/frontend.py",
        "src/miniwakeword/models/baseline.py",
        "src/miniwakeword/evaluation.py",
        "src/miniwakeword/kanal_controlled.py",
        "scripts/prepare_kanal_controlled.py",
        "scripts/run_kanal_controlled.py",
    )
    for relative in required_code:
        if not (ROOT / relative).exists():
            raise RuntimeError(f"cannot freeze protocol before implementation exists: {relative}")
    frozen_inputs = {relative: sha256_file(ROOT / relative) for relative in required_code}
    for path in sorted(split_dir.iterdir()):
        if path.is_file():
            frozen_inputs[str(path.relative_to(ROOT))] = sha256_file(path)

    frontend = FrontendConfig()
    model_config = BaselineConfig()
    model = CausalKWSBaseline(model_config)
    sampler = SamplerConfig()
    training = KanalTrainingConfig()
    augmentation = AugmentationConfig()
    checkpoint = CheckpointConfig()
    gate = ValidationGateConfig()
    postprocess = PostprocessConfig()
    validation_hours = float(summaries["validation_negative"]["negative_hours"])
    one_event_step = 1.0 / validation_hours
    protocol = {
        "experiment": "kanal-controlled-kws-v1",
        "status": "FROZEN_BEFORE_GRADIENTS",
        "target": {
            "lemma": TARGET_LEMMA,
            "included_forms": list(TARGET_FORMS),
            "positive_rule": "utterance contains at least one exact normalized included form",
            "negative_rule": "utterance contains none of the included forms",
        },
        "split": {
            "seed": SPLIT_SEED,
            "positive_target_counts": POSITIVE_TARGETS,
            "positive_grouping": inventory["positive_grouping_rule"],
            "negative_grouping": inventory["near_duplicate_rule"],
            "development_read_set": [
                "artifacts/kanal_controlled/splits/development_train.jsonl",
                "artifacts/kanal_controlled/splits/development_validation.jsonl",
            ],
            "sealed_until_separate_decision": [
                "test_positive_ids.txt",
                "final_fa_holdout_ids.txt",
                "phonetic_confusable_ids.txt",
            ],
            "speaker_session_limitation": "speaker/session/original-recording metadata absent",
            "strict_scope_guard": (
                "development_train/development_validation contain zero upstream source-split=test rows; "
                "all such rows are sealed before model development"
            ),
        },
        "frozen_split_summary": {
            "assignments": summaries,
            "leakage_checks": inventory["leakage_checks"],
            "source_qc": inventory["source_qc"],
            "quarantined_null_transcript_rows": inventory["quarantined_null_transcript_rows"],
        },
        "frontend": {
            **asdict(frontend),
            "implementation": "existing src/miniwakeword/frontend.py",
            "normalization": "per-Mel mean/std recomputed only over the new TRAIN positive+negative corpus",
        },
        "model": {
            **model_config.as_dict(),
            "architecture": "existing Standard Causal Conv1D",
            "receptive_field": model.receptive_field(),
            "parameter_count": model.parameter_count(),
            "macs_per_second": model.macs_per_second(),
        },
        "objective": {
            "training_loss": "BCEWithLogitsLoss over mean top-3 valid temporal logits",
            "pooling": "TOP-K",
            "top_k": training.top_k,
            "pos_weight": None,
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": training.learning_rate,
            "weight_decay": training.weight_decay,
            "gradient_clip_norm": training.gradient_clip_norm,
        },
        "sampler": sampler.as_dict() | {
            "epoch_batches": "ceil(real_train_positive_count / positives_per_batch)",
            "positive_policy": "all unique positives once, then minimal deterministic fill",
            "negative_policy": "without replacement within an epoch until slots are filled",
            "identical_across_arms": True,
        },
        "training": training.as_dict() | {
            "seeds": list(TRAINING_SEEDS),
            "arms": ["CLEAN_BASELINE", "ACOUSTIC_AUGMENTATION"],
            "exact_run_count": 6,
        },
        "augmentation": augmentation.as_dict() | {
            "scope": "on-the-fly TRAIN presentations only",
            "category_policy": "30% clean; 20% gain only; 20% background only; 30% gain+background",
            "background_source": "different TRAIN_NEGATIVE utterance only",
            "mixing": "RMS-scaled to requested SNR after gain; global peak rescale preserves SNR",
            "label_independent": True,
            "independent_sample_claim": False,
        },
        "checkpoint_selection": checkpoint.as_dict(),
        "postprocess": postprocess.as_dict(),
        "evaluation": {
            "scope": "VALIDATION only",
            "metrics": [
                "TOP-K clip ROC AUC",
                "max-frame ROC AUC",
                "DET curve",
                "event FRR with Wilson 95% CI",
                "FA/hour with exact Poisson 95% CI",
            ],
            "primary_operating_point": {
                "fa_per_hour": gate.primary_fa_per_hour,
                "validation_negative_hours": validation_hours,
                "maximum_observed_events": math.floor(gate.primary_fa_per_hour * validation_hours),
                "threshold_rule": "lowest threshold with observed FA events <= floor(budget*T_hours)",
            },
            "nearby_fa_per_hour": [0.0, one_event_step, 0.5, 1.0, 2.0, 3.0 / validation_hours, 5.0, 10.0],
            "accuracy_is_primary": False,
        },
        "validation_gate": gate.as_dict() | {
            "working_rule": (
                "at least one arm: mean max-frame AUC>=0.90, every seed AUC>=0.80, "
                "mean primary FRR<=0.50, mean middle-positive primary FRR<=0.55"
            ),
            "augmentation_helped_rule": (
                "WORKING and augmented mean primary FRR improves by >=5.0 pp in >=2/3 paired seeds, "
                "with mean max-frame AUC drop <=0.01"
            ),
            "otherwise_if_working": "NO_AUGMENTATION_GAIN",
            "otherwise": "PIPELINE_FAILURE; keep TEST/FA/confusable sealed",
        },
        "frozen_input_sha256": frozen_inputs,
        "forbidden_during_this_experiment": [
            "architecture/channel/layer/receptive-field change",
            "loss or target-family change",
            "additional arms/seeds/sweeps",
            "hard-negative retraining",
            "TEST, FINAL_FA_HOLDOUT, or PHONETIC_CONFUSABLE access",
        ],
    }
    write_json(protocol_path, protocol)
    atomic_write_text(args.output / "protocol.sha256", sha256_file(protocol_path) + "\n")
    atomic_write_text(args.report, markdown_report(inventory, protocol))
    print(
        json.dumps(
            {
                "protocol": str(protocol_path),
                "protocol_sha256": sha256_file(protocol_path),
                "report": str(args.report),
                "positive_counts": {name: len(rows) for name, rows in positive_assignments.items()},
                "negative_hours": {
                    name: summaries[name]["negative_hours"]
                    for name in ("train_negative", "validation_negative", "final_fa_holdout", "phonetic_confusable")
                },
                "largest_components": {
                    "positive": inventory["largest_positive_near_component"],
                    "negative": inventory["largest_negative_near_component"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
