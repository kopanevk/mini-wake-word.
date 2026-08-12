#!/usr/bin/env python3
"""Run the one final post-hoc checkpoint-selection diagnostic on VALIDATION only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from collections.abc import Sequence

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.checkpoint_diagnostic import (  # noqa: E402
    CheckpointSelectionConfig,
    clip_max_frame_metrics,
    diagnostic_verdict,
    train_frame_auc_selected_seed,
    train_topk_auc_selected_seed,
    validation_operating_points,
)
from miniwakeword.evaluation import (  # noqa: E402
    PostprocessConfig,
    infer_records,
    validation_inventory,
)
from miniwakeword.frame_supervised import (  # noqa: E402
    TemporalAlignmentConfig,
    build_frame_supervised_examples,
    evaluate_frame_model,
    load_human_annotations,
    load_train_validation_metadata,
    make_frame_evaluation_loader,
)
from miniwakeword.models.baseline import BaselineConfig  # noqa: E402
from miniwakeword.pooling import pooling_config_by_key  # noqa: E402
from miniwakeword.pooling_training import clip_metrics_for_pooling  # noqa: E402
from miniwakeword.training import (  # noqa: E402
    PHASE1C_SEEDS,
    TrainingConfig,
    assert_frozen_phase1c_inputs,
    cache_audio_for_ids,
    examples_inventory,
    load_feature_examples,
    load_frozen_frontend,
    load_phase1c_ids,
    make_validation_loader,
    write_json,
)


FROZEN_BASELINE_MODEL_SHA256 = "c6b89bccd12438e08e4c2582892acef263ddfae2ab7a4755a1c41b037daa8bb1"
FROZEN_ANNOTATION_SHA256 = "324cdec0fca687054d4197494f4bd2b66dd80dc82b7b635b2c22e14c56a75339"
FA_BUDGETS_PER_HOUR = (0.0, 1.0, 3.663, 10.0)
PRIMARY_FA_BUDGET_KEY = "3.663"
REQUIRED_IMPROVEMENT_PP = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-cache",
        type=Path,
        default=ROOT / "cache" / "frontend_audio",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "checkpoint_selection_diagnostic",
    )
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="freeze protocol.json and stop before loading audio or training",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_sample_std(values: Sequence[float]) -> dict[str, float]:
    samples = [float(value) for value in values]
    if not samples:
        raise ValueError("cannot aggregate an empty metric")
    return {
        "mean": statistics.fmean(samples),
        "sample_std": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def atomic_text(path: Path, text: str) -> None:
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
            handle.write(text)
        temporary.replace(path)
        path.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def old_run_paths(branch: str, seed: int) -> tuple[Path, Path]:
    if branch == "topk_k3":
        directory = ROOT / "artifacts" / "pooling_ablation" / "metrics" / "topk_k3"
    elif branch == "frame_supervised":
        directory = ROOT / "artifacts" / "frame_supervised" / "metrics"
    else:
        raise ValueError(f"unexpected branch: {branch}")
    return directory / f"seed_{seed}.json", directory / f"history_seed_{seed}.json"


def old_selected_epochs() -> dict[str, dict[str, int]]:
    epochs: dict[str, dict[str, int]] = {}
    for branch in ("topk_k3", "frame_supervised"):
        epochs[branch] = {}
        for seed in PHASE1C_SEEDS:
            result_path, _ = old_run_paths(branch, seed)
            payload = load_json(result_path)
            epochs[branch][str(seed)] = int(payload["best_epoch"])
    return epochs


def old_artifact_hashes() -> dict[str, str]:
    paths = [
        ROOT / "artifacts" / "pooling_ablation" / "metrics" / "summary.json",
        ROOT / "artifacts" / "frame_supervised" / "metrics" / "summary.json",
    ]
    for branch in ("topk_k3", "frame_supervised"):
        for seed in PHASE1C_SEEDS:
            paths.extend(old_run_paths(branch, seed))
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def original_phase1e_result() -> dict[str, float | str]:
    summary_path = ROOT / "artifacts" / "frame_supervised" / "metrics" / "summary.json"
    summary = load_json(summary_path)
    aggregate = summary["mean_and_sample_std_across_seeds"]
    frr = aggregate["validation_frr"]
    mean = float(frr["mean"])
    sample_std = float(frr["sample_std"])
    if not math.isclose(mean, 0.9824561403508771, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("the preserved Phase 1E mean FRR artifact changed")
    if not math.isclose(sample_std, 0.03038685627313818, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("the preserved Phase 1E FRR standard deviation artifact changed")
    return {
        "status": "pre-specified Phase 1E result; not replaced by this diagnostic",
        "mean_frr": mean,
        "sample_std_frr": sample_std,
        "mean_frr_percent": 100.0 * mean,
        "sample_std_percentage_points": 100.0 * sample_std,
    }


def build_protocol(output: Path) -> dict[str, object]:
    frozen_hashes = assert_frozen_phase1c_inputs(ROOT)
    source_paths = (
        ROOT / "src" / "miniwakeword" / "models" / "baseline.py",
        ROOT / "src" / "miniwakeword" / "pooling.py",
        ROOT / "src" / "miniwakeword" / "pooling_training.py",
        ROOT / "src" / "miniwakeword" / "frame_supervised.py",
        ROOT / "src" / "miniwakeword" / "evaluation.py",
        ROOT / "src" / "miniwakeword" / "checkpoint_diagnostic.py",
        ROOT / "scripts" / "run_checkpoint_selection_diagnostic.py",
        ROOT / "reports" / "alisa_temporal_annotations.csv",
    )
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths
    }
    if source_hashes["src/miniwakeword/models/baseline.py"] != FROZEN_BASELINE_MODEL_SHA256:
        raise RuntimeError("frozen Standard Causal Conv1D source changed")
    if source_hashes["reports/alisa_temporal_annotations.csv"] != FROZEN_ANNOTATION_SHA256:
        raise RuntimeError("frozen human annotations changed")
    selection = CheckpointSelectionConfig()
    training = TrainingConfig()
    protocol: dict[str, object] = {
        "experiment": "posthoc-checkpoint-selection-diagnostic-v1",
        "status": "post-hoc checkpoint-selection diagnostic; final model experiment",
        "protocol_frozen_before_training": True,
        "branches": {
            "topk_k3": {
                "source": "Phase 1D TOP-K(k=3)",
                "training_objective": "unchanged TOP-K clip BCE",
            },
            "frame_supervised": {
                "source": "Phase 1E frame-supervised",
                "training_objective": "unchanged balanced frame BCE",
            },
        },
        "exact_run_matrix": {
            "topk_k3": list(PHASE1C_SEEDS),
            "frame_supervised": list(PHASE1C_SEEDS),
            "total_runs": 6,
        },
        "only_changed_factor": "checkpoint selection and early stopping metric",
        "checkpoint_selection": {
            **selection.as_dict(),
            "utterance_score": "max over valid (unpadded) temporal logits",
            "classes": "positive vs negative VALIDATION utterances",
            "identical_function_for_both_branches": "miniwakeword.checkpoint_diagnostic.clip_max_frame_metrics",
        },
        "frozen_training_config": training.as_dict(),
        "frozen_model_config": BaselineConfig().as_dict(),
        "frozen_temporal_alignment": TemporalAlignmentConfig().as_dict(),
        "frozen_postprocess": PostprocessConfig().as_dict(),
        "operating_points": {
            "fa_budgets_per_hour": list(FA_BUDGETS_PER_HOUR),
            "extraction": "minimum FRR among points on the frozen validation DET construction whose observed FA/hour does not exceed the named budget; ties prefer fewer FA then the higher threshold",
            "threshold_scope": "VALIDATION only",
            "primary_budget_fa_per_hour": 3.663,
            "primary_budget_reason": "current ~1.007 h validation negatives: exact two-sided Poisson 95% upper rate for zero observed events is ~3.663/h",
        },
        "predeclared_decision": {
            "comparison": "mean event FRR at 3.663 FA/hour",
            "artifact_if": "frame-supervised improves over TOP-K by >= 10.0 percentage points",
            "artifact_verdict": "CHECKPOINT_SELECTION_ARTIFACT",
            "otherwise_verdict": "STOP_NEGATIVE_RESULT",
            "required_improvement_percentage_points": REQUIRED_IMPROVEMENT_PP,
            "terminal": "STOP after this diagnostic in either case; no subsequent model experiments",
        },
        "preserved_original_phase1e_result": original_phase1e_result(),
        "old_selected_epochs": old_selected_epochs(),
        "frozen_input_sha256": {**frozen_hashes, **source_hashes},
        "old_artifact_sha256": old_artifact_hashes(),
        "scope_guarantee": "Only frozen TRAIN and VALIDATION manifests, train/validation metadata, cached audio, and human TRAIN/VALIDATION annotations may be loaded. TEST, FA HOLDOUT, and CONFUSABLE data are not opened.",
        "explicitly_forbidden": [
            "TEST evaluation",
            "FA HOLDOUT evaluation",
            "CONFUSABLE evaluation",
            "architecture/pooling/loss/target/threshold-rule changes",
            "augmentation",
            "additional seeds or runs",
        ],
    }
    write_json(output / "metrics" / "protocol.json", protocol)
    return protocol


def compare_trajectory(
    branch: str,
    seed: int,
    new_history: list[dict[str, object]],
) -> dict[str, object]:
    _, old_history_path = old_run_paths(branch, seed)
    old_history = load_json(old_history_path)["history"]
    if len(new_history) < len(old_history):
        raise RuntimeError(f"{branch} seed {seed}: new trajectory ended before old trajectory")
    excluded = {"best", "epoch_seconds"}
    maximum_absolute_difference = 0.0
    compared_values = 0
    for old_epoch, new_epoch in zip(old_history, new_history, strict=False):
        for key, old_value in old_epoch.items():
            if key in excluded:
                continue
            if key not in new_epoch:
                raise RuntimeError(f"{branch} seed {seed}: missing trajectory field {key}")
            if isinstance(old_value, (int, float)):
                difference = abs(float(old_value) - float(new_epoch[key]))
                maximum_absolute_difference = max(maximum_absolute_difference, difference)
                compared_values += 1
                if not math.isclose(
                    float(old_value), float(new_epoch[key]), rel_tol=0.0, abs_tol=1e-9
                ):
                    raise RuntimeError(
                        f"{branch} seed {seed}: trajectory changed at epoch "
                        f"{old_epoch['epoch']} field {key}: {old_value} != {new_epoch[key]}"
                    )
            elif old_value != new_epoch[key]:
                raise RuntimeError(f"{branch} seed {seed}: trajectory field {key} changed")
    return {
        "matches_original_for_all_originally_run_epochs": True,
        "original_epochs_compared": len(old_history),
        "numeric_values_compared": compared_values,
        "maximum_absolute_difference": maximum_absolute_difference,
        "excluded_fields": sorted(excluded),
        "old_history_sha256": sha256_file(old_history_path),
    }


def strip_common_details(metrics: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"labels", "max_valid_temporal_logits", "utterance_ids"}
    }


def run_result(
    *,
    branch: str,
    seed: int,
    model: torch.nn.Module,
    training_result: dict[str, object],
    validation_features: list[object],
    validation_frame_examples: list[object],
    training_config: TrainingConfig,
    postprocess: PostprocessConfig,
    output: Path,
) -> dict[str, object]:
    device = torch.device("cpu")
    feature_loader = make_validation_loader(validation_features, training_config)
    frame_loader = make_frame_evaluation_loader(validation_frame_examples, training_config)
    common_feature = clip_max_frame_metrics(model, feature_loader, device)
    common_frame = clip_max_frame_metrics(model, frame_loader, device)
    if common_feature != common_frame:
        raise RuntimeError(f"{branch} seed {seed}: common metric differs by loader type")
    frame_metrics = evaluate_frame_model(model, frame_loader, device)
    if not math.isclose(
        float(common_frame["roc_auc"]),
        float(frame_metrics["clip_max_frame_roc_auc"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise RuntimeError(f"{branch} seed {seed}: max-frame AUC cross-check failed")

    if branch == "topk_k3":
        pooling_config = pooling_config_by_key("topk_k3")
        clip_metrics = clip_metrics_for_pooling(
            model, feature_loader, pooling_config, device
        )
        validation_bce = float(clip_metrics["balanced_loss"])
        validation_bce_definition = "balanced clip BCE for TOP-K(k=3) pooled logits"
        branch_validation_metrics: dict[str, object] = {
            key: value
            for key, value in clip_metrics.items()
            if key not in {"utterance_ids", "labels", "pooled_logits"}
        }
    elif branch == "frame_supervised":
        validation_bce = float(frame_metrics["balanced_frame_loss"])
        validation_bce_definition = "balanced frame BCE"
        branch_validation_metrics = frame_metrics
    else:
        raise ValueError(f"unexpected branch: {branch}")

    records = infer_records(
        model,
        frame_loader,
        tau=training_config.tau,
        postprocess=postprocess,
        device=device,
    )
    points, curve = validation_operating_points(records, postprocess, FA_BUDGETS_PER_HOUR)
    inventory = validation_inventory(records)
    if not math.isclose(
        float(inventory["negative_hours"]), 1.0070205034722222, rel_tol=0.0, abs_tol=1e-12
    ):
        raise RuntimeError("frozen VALIDATION negative exposure changed")
    old_result_path, _ = old_run_paths(branch, seed)
    old_result = load_json(old_result_path)
    checkpoint_path = output / "checkpoints" / branch / f"seed_{seed}.pt"
    result: dict[str, object] = {
        "branch": branch,
        "seed": seed,
        "selected_epoch_old": int(old_result["best_epoch"]),
        "selected_epoch_new": int(training_result["best_epoch"]),
        "epochs_ran_new": int(training_result["epochs_ran"]),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "validation_bce": validation_bce,
        "validation_bce_definition": validation_bce_definition,
        "validation_frame_roc_auc": float(frame_metrics["frame_roc_auc"]),
        "validation_clip_max_frame_roc_auc": float(common_frame["roc_auc"]),
        "common_checkpoint_metric": strip_common_details(common_frame),
        "branch_validation_metrics": branch_validation_metrics,
        "validation_inventory": inventory,
        "operating_points": points,
        "trajectory_reproduction": compare_trajectory(
            branch, seed, training_result["history"]
        ),
    }
    metrics_directory = output / "metrics" / branch
    write_json(
        metrics_directory / f"history_seed_{seed}.json",
        {
            "branch": branch,
            "seed": seed,
            "history": training_result["history"],
        },
    )
    write_json(metrics_directory / f"det_seed_{seed}.json", curve)
    write_json(metrics_directory / f"seed_{seed}.json", result)
    return result


def aggregate_branch(results: list[dict[str, object]]) -> dict[str, object]:
    fields = {
        "selected_epoch_new": [float(result["selected_epoch_new"]) for result in results],
        "validation_bce": [float(result["validation_bce"]) for result in results],
        "validation_frame_roc_auc": [
            float(result["validation_frame_roc_auc"]) for result in results
        ],
        "validation_clip_max_frame_roc_auc": [
            float(result["validation_clip_max_frame_roc_auc"]) for result in results
        ],
    }
    for budget in FA_BUDGETS_PER_HOUR:
        key = format(budget, "g")
        fields[f"frr_at_{key}_fa_per_hour"] = [
            float(result["operating_points"][key]["frr"]) for result in results
        ]
        fields[f"attained_fa_per_hour_at_{key}_budget"] = [
            float(result["operating_points"][key]["fa_per_hour"]) for result in results
        ]
    return {key: mean_sample_std(values) for key, values in fields.items()}


def fmt_mean_std(metric: dict[str, float], *, percent: bool = False) -> str:
    scale = 100.0 if percent else 1.0
    return f"{scale * metric['mean']:.2f} ± {scale * metric['sample_std']:.2f}"


def write_report(summary: dict[str, object], path: Path) -> None:
    verdict = str(summary["verdict"])
    improvement = float(summary["frame_improvement_at_3_663_percentage_points"])
    results = summary["seed_results"]
    aggregate = summary["mean_and_sample_std_across_seeds"]
    original = summary["protocol"]["preserved_original_phase1e_result"]
    inventory = results[0]["validation_inventory"]
    verdict_text = (
        "Frame-supervised улучшает TOP-K не менее чем на 10 pp; прежний отрицательный вывод был существенно искажён правилом выбора checkpoint."
        if verdict == "CHECKPOINT_SELECTION_ARTIFACT"
        else "Frame-supervised не улучшает TOP-K на требуемые 10 pp; endpoint supervision не закрыла разрыв между clip ranking и usable event detection в текущем setup."
    )
    lines = [
        "# Post-hoc checkpoint-selection diagnostic",
        "",
        f"**VERDICT: {verdict}.** {verdict_text}",
        "",
        "Эксперимент завершён. В соответствии с заранее зафиксированным правилом после него выполняется **STOP: новых model experiments не будет**.",
        "",
        "## Статус и frozen protocol",
        "",
        "Это **post-hoc checkpoint-selection diagnostic**, а не замена исходного pre-specified Phase 1E. Исходный результат сохранён без изменений: "
        f"FRR = {original['mean_frr_percent']:.2f}% ± {original['sample_std_percentage_points']:.2f} pp (minimum balanced validation frame BCE; epoch 1 во всех seeds).",
        "",
        "Единственное изменение: в обеих ветках checkpoint/early stopping выбирается максимизацией VALIDATION ROC AUC, где score utterance = `max` по его valid (unpadded) temporal logits. `patience=6`, `min_delta=1e-4`. Одна и та же функция метрики использована для TOP-K и frame-supervised.",
        "",
        "Не менялись splits, frontend/normalization, Standard Causal Conv1D, receptive field, annotations, endpoint target ±100 ms, training losses, TOP-K objective, batching, AdamW/LR, clipping, 30-epoch cap, seeds 17/29/43, smoothing и refractory period. Были открыты только TRAIN и VALIDATION. TEST, FA HOLDOUT и CONFUSABLE не читались и не оценивались.",
        "",
        "Decision rule был записан в `artifacts/checkpoint_selection_diagnostic/metrics/protocol.json` до загрузки audio/training: улучшение frame-supervised относительно TOP-K на ≥10.0 pp FRR @ 3.663 FA/h → `CHECKPOINT_SELECTION_ARTIFACT`; иначе → `STOP_NEGATIVE_RESULT`.",
        "",
        "## Результаты по seed",
        "",
        "| Branch | Seed | Epoch old | Epoch new | Validation BCE | Frame ROC AUC | Max-frame ROC AUC | FRR @ 0 observed FA/h | FRR @ 1.0 FA/h | FRR @ 3.663 FA/h | FRR @ 10 FA/h |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        points = result["operating_points"]
        label = "TOP-K" if result["branch"] == "topk_k3" else "FRAME-SUPERVISED"
        lines.append(
            f"| {label} | {result['seed']} | {result['selected_epoch_old']} | "
            f"{result['selected_epoch_new']} | {result['validation_bce']:.6f} | "
            f"{result['validation_frame_roc_auc']:.6f} | "
            f"{result['validation_clip_max_frame_roc_auc']:.6f} | "
            f"{100*points['0']['frr']:.2f}% | {100*points['1']['frr']:.2f}% | "
            f"{100*points['3.663']['frr']:.2f}% | {100*points['10']['frr']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "`Validation BCE` сохраняет branch-specific смысл: balanced clip BCE по TOP-K pooled logits для TOP-K и balanced frame BCE для frame-supervised. Поэтому абсолютные BCE между строками разных branches напрямую не сравниваются. `Frame ROC AUC` для обеих веток посчитан относительно frozen human endpoint targets; `Max-frame ROC AUC` — общая selection metric на уровне utterance.",
            "",
            "## Mean ± sample std по трём seeds",
            "",
            "| Branch | Epoch new | Validation BCE | Frame ROC AUC | Max-frame ROC AUC | FRR @ 0 | FRR @ 1.0 | FRR @ 3.663 | FRR @ 10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for branch, label in (("topk_k3", "TOP-K"), ("frame_supervised", "FRAME-SUPERVISED")):
        values = aggregate[branch]
        lines.append(
            f"| {label} | {fmt_mean_std(values['selected_epoch_new'])} | "
            f"{fmt_mean_std(values['validation_bce'])} | "
            f"{fmt_mean_std(values['validation_frame_roc_auc'])} | "
            f"{fmt_mean_std(values['validation_clip_max_frame_roc_auc'])} | "
            f"{fmt_mean_std(values['frr_at_0_fa_per_hour'], percent=True)}% | "
            f"{fmt_mean_std(values['frr_at_1_fa_per_hour'], percent=True)}% | "
            f"{fmt_mean_std(values['frr_at_3.663_fa_per_hour'], percent=True)}% | "
            f"{fmt_mean_std(values['frr_at_10_fa_per_hour'], percent=True)}% |"
        )
    topk_primary = aggregate["topk_k3"]["frr_at_3.663_fa_per_hour"]
    frame_primary = aggregate["frame_supervised"]["frr_at_3.663_fa_per_hour"]
    lines.extend(
        [
            "",
            "## Primary pre-declared comparison",
            "",
            f"При 3.663 FA/h: TOP-K = {fmt_mean_std(topk_primary, percent=True)}%; FRAME-SUPERVISED = {fmt_mean_std(frame_primary, percent=True)}%. Улучшение frame-supervised = **{improvement:.2f} percentage points** (положительное значение означает меньший FRR). Поэтому применяется verdict **{verdict}**.",
            "",
            f"VALIDATION содержит {inventory['negative_count']} negative utterances, {inventory['negative_hours']:.6f} h. Один observed event даёт шаг {inventory['one_event_fa_per_hour_step']:.6f} FA/h. 3.663/h — округлённая exact two-sided Poisson 95% upper rate при 0 событиях; приближение `3/T` для этого T равно {inventory['zero_event_approx_one_sided_95_upper_fa_per_hour']:.6f}/h. Каждая колонка `FRR @ budget` — лучший attainable point на frozen validation DET grid с observed FA/h не выше budget, а не новая deployment threshold rule.",
            "",
            "## Почему balanced BCE мог быть плохой selection metric",
            "",
            "Для frame-supervised branch balanced frame BCE одинаково усредняет BCE target-window frames и всех valid background frames. BCE чувствителен к абсолютной calibration/confidence каждого frame. По мере обучения фоновые logits могут становиться очень отрицательными, а ошибки уверенности в узком endpoint window — резко увеличивать positive-frame BCE, даже когда относительное ранжирование positive и negative utterances продолжает улучшаться. Event detector, напротив, зависит от верхнего temporal score после frozen smoothing/refractory. Поэтому минимум balanced frame BCE может выбрать ранний, лучше калиброванный checkpoint, но не checkpoint с лучшим clip-level max-frame ranking. Новый selector проверяет именно эту гипотезу; training loss при этом не менялся.",
            "",
            "## Что результат позволяет утверждать",
            "",
            "- Он отвечает только на заранее сформулированный диагностический вопрос: меняется ли сравнительный VALIDATION event FRR двух frozen branches при едином AUC-based checkpoint selection.",
            "- Первые эпохи новых trajectories совпали с ранее сохранёнными trajectories во всех числовых training/validation полях (кроме времени и флага выбора), поэтому изменение связано с selection/early stopping, а не с незаявленной сменой training setup.",
            f"- В рамках текущего setup итоговый допустимый вывод задаётся verdict `{verdict}` и правилом выше.",
            "",
            "## Что результат НЕ позволяет утверждать",
            "",
            "- Это не независимая final-set оценка и не новый pre-registered result: гипотеза о selector возникла после просмотра Phase 1E, а та же небольшая VALIDATION использована для checkpoint selection и operating-point comparison.",
            "- Результат не оценивает TEST, FA HOLDOUT или CONFUSABLE, не доказывает production FA/hour и не поддерживает выбор нового deployment threshold.",
            "- Он не сравнивает новые losses, targets, architectures, pooling schemes или augmentation и не обобщается на них.",
            "- Всего 19 real farfield validation positives: шаг FRR = 1/19 = 5.26 pp, поэтому FRR и разница между branches имеют широкую статистическую неопределённость. Mean ± seed std не заменяет confidence interval по независимым recordings.",
            "",
            "## Terminal status",
            "",
            "**STOP. Никаких следующих model experiments.** Исходные Phase 1D/1E artifacts и исходный Phase 1E negative result сохранены; этот документ является отдельной post-hoc диагностикой.",
            "",
        ]
    )
    atomic_text(path, "\n".join(lines))


def main() -> None:
    args = parse_args()
    protocol = build_protocol(args.output)
    if args.prepare_only:
        print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)
        return

    train_ids, validation_ids = load_phase1c_ids(ROOT)
    if (len(train_ids), len(validation_ids)) != (4_770, 944):
        raise RuntimeError("frozen TRAIN/VALIDATION manifest sizes changed")
    required_ids = train_ids + validation_ids
    metadata = load_train_validation_metadata(ROOT, required_ids)
    cached_paths = cache_audio_for_ids(
        required_ids,
        metadata,
        args.audio_cache,
        allow_download=args.download_missing,
        workers=args.download_workers,
        progress=lambda message: print(message, flush=True),
    )
    frontend = load_frozen_frontend(ROOT)
    print("materializing frozen TRAIN features", flush=True)
    train_features = load_feature_examples(
        train_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    print("materializing frozen VALIDATION features", flush=True)
    validation_features = load_feature_examples(
        validation_ids,
        metadata,
        cached_paths,
        frontend,
        progress=lambda message: print(message, flush=True),
    )
    train_inventory = examples_inventory(train_features)
    validation_feature_inventory = examples_inventory(validation_features)
    if (
        train_inventory["positive_count"],
        train_inventory["negative_count"],
        validation_feature_inventory["positive_count"],
        validation_feature_inventory["negative_count"],
    ) != (65, 4_705, 19, 925):
        raise RuntimeError("frozen TRAIN/VALIDATION class counts changed")

    annotations = load_human_annotations(ROOT / "reports" / "alisa_temporal_annotations.csv")
    positive_ids = {
        example.utterance_id
        for example in train_features + validation_features
        if example.label == 1
    }
    if set(annotations) != positive_ids:
        raise RuntimeError("frozen annotations do not match TRAIN/VALIDATION positives")
    alignment = TemporalAlignmentConfig()
    train_frame_examples = build_frame_supervised_examples(
        train_features, annotations, "TRAIN", alignment
    )
    validation_frame_examples = build_frame_supervised_examples(
        validation_features, annotations, "VALIDATION", alignment
    )
    model_config = BaselineConfig()
    training_config = TrainingConfig()
    selection_config = CheckpointSelectionConfig()
    postprocess = PostprocessConfig()
    frozen_hashes = protocol["frozen_input_sha256"]
    all_results: list[dict[str, object]] = []

    for branch in ("topk_k3", "frame_supervised"):
        for seed in PHASE1C_SEEDS:
            print(f"starting final diagnostic branch={branch} seed={seed}", flush=True)
            checkpoint_path = args.output / "checkpoints" / branch / f"seed_{seed}.pt"

            def progress(metrics: dict[str, object]) -> None:
                print(
                    json.dumps(
                        {
                            "branch": branch,
                            "seed": seed,
                            "epoch": metrics["epoch"],
                            "validation_bce": metrics[
                                "validation_balanced_loss"
                                if branch == "topk_k3"
                                else "validation_balanced_frame_loss"
                            ],
                            "validation_clip_max_frame_roc_auc": metrics[
                                "validation_clip_max_frame_roc_auc"
                            ],
                            "selected": metrics["best"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

            if branch == "topk_k3":
                model, training_result = train_topk_auc_selected_seed(
                    train_examples=train_features,
                    validation_examples=validation_features,
                    pooling_config=pooling_config_by_key("topk_k3"),
                    seed=seed,
                    checkpoint_path=checkpoint_path,
                    frozen_hashes=frozen_hashes,
                    model_config=model_config,
                    training_config=training_config,
                    selection_config=selection_config,
                    progress=progress,
                )
            else:
                model, training_result = train_frame_auc_selected_seed(
                    train_examples=train_frame_examples,
                    validation_examples=validation_frame_examples,
                    seed=seed,
                    checkpoint_path=checkpoint_path,
                    frozen_hashes=frozen_hashes,
                    model_config=model_config,
                    training_config=training_config,
                    selection_config=selection_config,
                    progress=progress,
                )
            result = run_result(
                branch=branch,
                seed=seed,
                model=model,
                training_result=training_result,
                validation_features=validation_features,
                validation_frame_examples=validation_frame_examples,
                training_config=training_config,
                postprocess=postprocess,
                output=args.output,
            )
            all_results.append(result)
            print(
                json.dumps(
                    {
                        "completed": branch,
                        "seed": seed,
                        "selected_epoch_new": result["selected_epoch_new"],
                        "primary_frr": result["operating_points"][
                            PRIMARY_FA_BUDGET_KEY
                        ]["frr"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    if len(all_results) != 6:
        raise RuntimeError("diagnostic run matrix is not exactly 2 branches x 3 seeds")
    by_branch = {
        branch: [result for result in all_results if result["branch"] == branch]
        for branch in ("topk_k3", "frame_supervised")
    }
    aggregates = {
        branch: aggregate_branch(results) for branch, results in by_branch.items()
    }
    topk_mean = float(
        aggregates["topk_k3"]["frr_at_3.663_fa_per_hour"]["mean"]
    )
    frame_mean = float(
        aggregates["frame_supervised"]["frr_at_3.663_fa_per_hour"]["mean"]
    )
    verdict, improvement_pp = diagnostic_verdict(
        topk_mean, frame_mean, REQUIRED_IMPROVEMENT_PP
    )
    summary: dict[str, object] = {
        "experiment": protocol["experiment"],
        "status": protocol["status"],
        "protocol": protocol,
        "train_inventory": train_inventory,
        "validation_inventory": validation_feature_inventory,
        "seed_results": all_results,
        "mean_and_sample_std_across_seeds": aggregates,
        "primary_comparison": {
            "fa_budget_per_hour": 3.663,
            "topk_mean_frr": topk_mean,
            "frame_supervised_mean_frr": frame_mean,
            "frame_improvement_percentage_points": improvement_pp,
        },
        "frame_improvement_at_3_663_percentage_points": improvement_pp,
        "verdict": verdict,
        "terminal": "STOP; no subsequent model experiments",
        "scope_guarantee": protocol["scope_guarantee"],
    }
    write_json(args.output / "metrics" / "summary.json", summary)
    write_report(summary, ROOT / "reports" / "checkpoint_selection_diagnostic.md")
    print(json.dumps(summary["primary_comparison"], ensure_ascii=False, indent=2), flush=True)
    print(f"VERDICT={verdict}", flush=True)


if __name__ == "__main__":
    main()
