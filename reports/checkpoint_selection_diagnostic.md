# Post-hoc checkpoint-selection diagnostic

**VERDICT: STOP_NEGATIVE_RESULT.** Frame-supervised не улучшает TOP-K на требуемые 10 pp; endpoint supervision не закрыла разрыв между clip ranking и usable event detection в текущем setup.

Эксперимент завершён. В соответствии с заранее зафиксированным правилом после него выполняется **STOP: новых model experiments не будет**.

## Статус и frozen protocol

Это **post-hoc checkpoint-selection diagnostic**, а не замена исходного pre-specified Phase 1E. Исходный результат сохранён без изменений: FRR = 98.25% ± 3.04 pp (minimum balanced validation frame BCE; epoch 1 во всех seeds).

Единственное изменение: в обеих ветках checkpoint/early stopping выбирается максимизацией VALIDATION ROC AUC, где score utterance = `max` по его valid (unpadded) temporal logits. `patience=6`, `min_delta=1e-4`. Одна и та же функция метрики использована для TOP-K и frame-supervised.

Не менялись splits, frontend/normalization, Standard Causal Conv1D, receptive field, annotations, endpoint target ±100 ms, training losses, TOP-K objective, batching, AdamW/LR, clipping, 30-epoch cap, seeds 17/29/43, smoothing и refractory period. Были открыты только TRAIN и VALIDATION. TEST, FA HOLDOUT и CONFUSABLE не читались и не оценивались.

Decision rule был записан в `artifacts/checkpoint_selection_diagnostic/metrics/protocol.json` до загрузки audio/training: улучшение frame-supervised относительно TOP-K на ≥10.0 pp FRR @ 3.663 FA/h → `CHECKPOINT_SELECTION_ARTIFACT`; иначе → `STOP_NEGATIVE_RESULT`.

## Результаты по seed

| Branch | Seed | Epoch old | Epoch new | Validation BCE | Frame ROC AUC | Max-frame ROC AUC | FRR @ 0 observed FA/h | FRR @ 1.0 FA/h | FRR @ 3.663 FA/h | FRR @ 10 FA/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TOP-K | 17 | 1 | 1 | 0.374841 | 0.579466 | 0.927283 | 84.21% | 78.95% | 73.68% | 52.63% |
| TOP-K | 29 | 1 | 8 | 1.026103 | 0.347101 | 0.975249 | 68.42% | 68.42% | 52.63% | 26.32% |
| TOP-K | 43 | 1 | 5 | 0.709621 | 0.338359 | 0.963471 | 47.37% | 31.58% | 31.58% | 21.05% |
| FRAME-SUPERVISED | 17 | 1 | 3 | 0.963454 | 0.933743 | 0.855761 | 89.47% | 73.68% | 73.68% | 73.68% |
| FRAME-SUPERVISED | 29 | 1 | 12 | 5.300983 | 0.877117 | 0.881195 | 63.16% | 63.16% | 47.37% | 47.37% |
| FRAME-SUPERVISED | 43 | 1 | 2 | 0.705634 | 0.917796 | 0.846999 | 89.47% | 84.21% | 78.95% | 63.16% |

`Validation BCE` сохраняет branch-specific смысл: balanced clip BCE по TOP-K pooled logits для TOP-K и balanced frame BCE для frame-supervised. Поэтому абсолютные BCE между строками разных branches напрямую не сравниваются. `Frame ROC AUC` для обеих веток посчитан относительно frozen human endpoint targets; `Max-frame ROC AUC` — общая selection metric на уровне utterance.

## Mean ± sample std по трём seeds

| Branch | Epoch new | Validation BCE | Frame ROC AUC | Max-frame ROC AUC | FRR @ 0 | FRR @ 1.0 | FRR @ 3.663 | FRR @ 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TOP-K | 4.67 ± 3.51 | 0.70 ± 0.33 | 0.42 ± 0.14 | 0.96 ± 0.02 | 66.67 ± 18.48% | 59.65 ± 24.87% | 52.63 ± 21.05% | 33.33 ± 16.92% |
| FRAME-SUPERVISED | 5.67 ± 5.51 | 2.32 ± 2.58 | 0.91 ± 0.03 | 0.86 ± 0.02 | 80.70 ± 15.19% | 73.68 ± 10.53% | 66.67 ± 16.92% | 61.40 ± 13.25% |

## Primary pre-declared comparison

При 3.663 FA/h: TOP-K = 52.63 ± 21.05%; FRAME-SUPERVISED = 66.67 ± 16.92%. Улучшение frame-supervised = **-14.04 percentage points** (положительное значение означает меньший FRR). Поэтому применяется verdict **STOP_NEGATIVE_RESULT**.

VALIDATION содержит 925 negative utterances, 1.007021 h. Один observed event даёт шаг 0.993028 FA/h. 3.663/h — округлённая exact two-sided Poisson 95% upper rate при 0 событиях; приближение `3/T` для этого T равно 2.979085/h. Каждая колонка `FRR @ budget` — лучший attainable point на frozen validation DET grid с observed FA/h не выше budget, а не новая deployment threshold rule.

## Почему balanced BCE мог быть плохой selection metric

Для frame-supervised branch balanced frame BCE одинаково усредняет BCE target-window frames и всех valid background frames. BCE чувствителен к абсолютной calibration/confidence каждого frame. По мере обучения фоновые logits могут становиться очень отрицательными, а ошибки уверенности в узком endpoint window — резко увеличивать positive-frame BCE, даже когда относительное ранжирование positive и negative utterances продолжает улучшаться. Event detector, напротив, зависит от верхнего temporal score после frozen smoothing/refractory. Поэтому минимум balanced frame BCE может выбрать ранний, лучше калиброванный checkpoint, но не checkpoint с лучшим clip-level max-frame ranking. Новый selector проверяет именно эту гипотезу; training loss при этом не менялся.

## Что результат позволяет утверждать

- Он отвечает только на заранее сформулированный диагностический вопрос: меняется ли сравнительный VALIDATION event FRR двух frozen branches при едином AUC-based checkpoint selection.
- Первые эпохи новых trajectories совпали с ранее сохранёнными trajectories во всех числовых training/validation полях (кроме времени и флага выбора), поэтому изменение связано с selection/early stopping, а не с незаявленной сменой training setup.
- В рамках текущего setup итоговый допустимый вывод задаётся verdict `STOP_NEGATIVE_RESULT` и правилом выше.

## Что результат НЕ позволяет утверждать

- Это не независимая final-set оценка и не новый pre-registered result: гипотеза о selector возникла после просмотра Phase 1E, а та же небольшая VALIDATION использована для checkpoint selection и operating-point comparison.
- Результат не оценивает TEST, FA HOLDOUT или CONFUSABLE, не доказывает production FA/hour и не поддерживает выбор нового deployment threshold.
- Он не сравнивает новые losses, targets, architectures, pooling schemes или augmentation и не обобщается на них.
- Всего 19 real farfield validation positives: шаг FRR = 1/19 = 5.26 pp, поэтому FRR и разница между branches имеют широкую статистическую неопределённость. Mean ± seed std не заменяет confidence interval по независимым recordings.

## Terminal status

**STOP. Никаких следующих model experiments.** Исходные Phase 1D/1E artifacts и исходный Phase 1E negative result сохранены; этот документ является отдельной post-hoc диагностикой.
