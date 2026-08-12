# Phase 1D — temporal pooling ablation

## Verdict: OBJECTIVE STILL BROKEN

Pooling-only ablation частично улучшил clip и max-frame ranking, но **не исправил event detector**. Лучший устойчивый вариант, top-k `k=3`, снизил mean validation FRR с `92.98%` до `82.46%`, однако это всё ещё примерно четыре false rejects из пяти positives. На 19 positives Wilson intervals широки и сильно перекрываются, поэтому улучшение нельзя считать надёжным исправлением objective.

По заданному decision rule verdict — **OBJECTIVE STILL BROKEN**: clip AUC остаётся хорошей, max-frame separation становится лучше, но low-FA event operating point остаётся непригодным. Дальнейший pooling sweep не рекомендуется.

Полный summary: [`../artifacts/pooling_ablation/metrics/summary.json`](../artifacts/pooling_ablation/metrics/summary.json). Frozen protocol: [`../artifacts/pooling_ablation/metrics/protocol.json`](../artifacts/pooling_ablation/metrics/protocol.json).

## Frozen protocol

Выполнен полный, заранее зафиксированный protocol **4 pooling variants × 3 seeds = 12 runs**:

| Variant | Pooling over valid temporal logits |
|---|---|
| A. CURRENT | `τ · (logsumexp(logits/τ) − log L)`, `τ=0.5` |
| B. SHARPER LSE | та же length-normalized LSE, фиксированный `τ=0.1` |
| C. TOP-K | mean трёх наибольших valid logits, `k=3` |
| D. MAX | maximum valid logit |

Padding исключается mask во всех вариантах. `τ=0.1` и `k=3` были зафиксированы до новых results; sweep не выполнялся.

Не менялись:

- frozen TRAIN/VALIDATION splits и ID assignment;
- Phase 1B frontend и TRAIN normalization;
- standard causal Conv1D architecture, 40,561 parameters, RF 59 frames / 605 ms;
- controlled `32 positive + 32 negative` batches без `pos_weight`;
- AdamW, `lr=1e-3`, weight decay `1e-4`, gradient clip `1.0`;
- максимум 30 epochs, patience 6, minimum delta `1e-4`;
- seeds `17/29/43` и deterministic CPU runtime;
- checkpoint selection по minimum balanced VALIDATION BCE;
- sigmoid → 5-frame/100 ms causal smoothing → threshold → 50-frame/1 s refractory;
- threshold rule `nextafter(max validation-negative smoothed probability, +∞)`;
- VALIDATION-only model/threshold evaluation.

TRAIN full metrics вычислялись после каждого epoch только для diagnosis; они не участвовали в gradient updates или checkpoint selection. CURRENT control воспроизвёл **побитово идентичный Phase 1C model state для всех трёх seeds**, что подтверждает изоляцию pooling change.

POSITIVE TEST, NEGATIVE FA HOLDOUT и CONFUSABLE SET не открывались. DSConv, augmentation и forced alignment не выполнялись.

## Aggregate validation results

Все значения — mean ± sample standard deviation по трём seeds. Max gap — разность positive и negative mean maximum raw frame probability.

| Pooling | Balanced BCE | Clip ROC AUC | AP | Max-frame AUC | Max gap | Threshold | FRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CURRENT LSE `τ=.5` | 0.4394 ± 0.0111 | 0.8958 ± 0.0241 | 0.4807 ± 0.0874 | 0.9111 ± 0.0152 | 0.4364 ± 0.0659 | 0.998844 ± 0.000987 | 92.98% ± 8.04 pp |
| SHARPER LSE `τ=.1` | 0.4577 ± 0.0257 | 0.8843 ± 0.0389 | 0.4543 ± 0.1998 | 0.8855 ± 0.0379 | 0.4966 ± 0.2178 | 0.956199 ± 0.015491 | 92.98% ± 3.04 pp |
| **TOP-K `k=3`** | **0.3379 ± 0.0482** | **0.9329 ± 0.0193** | **0.5529 ± 0.0302** | **0.9421 ± 0.0144** | **0.5899 ± 0.0422** | 0.945919 ± 0.020510 | **82.46% ± 3.04 pp** |
| MAX | 0.4638 ± 0.2039 | 0.8121 ± 0.1946 | 0.3924 ± 0.3124 | 0.8121 ± 0.1946 | 0.4048 ± 0.3170 | 0.833675 ± 0.182979 | 94.74% ± 5.26 pp |

TOP-K — единственный variant, который последовательно улучшил balanced BCE, clip AUC, max-frame AUC/gap и FRR across seeds. MAX имеет sparse gradient и высокую seed variance: validation AUC меняется от `0.5884` до `0.9425`, поэтому single-seed conclusion был бы недостоверным.

## Selected checkpoint per pooling

Внутри каждого variant seed выбран по minimum balanced validation BCE — тому же rule, который применялся в Phase 1C. Более приятный поздний AUC не использовался для post-hoc замены checkpoint.

| Pooling | Selected seed | Best/run epochs | Val BCE | Clip AUC | Max-frame AUC | Threshold | False rejects / FRR | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CURRENT | 29 | 2/8 | 0.4273 | 0.8811 | 0.9048 | 0.999971 | 19/19 = 100% | [83.18%, 100%] |
| SHARPER LSE | 43 | 1/7 | 0.4361 | 0.8833 | 0.8842 | 0.951768 | 18/19 = 94.74% | [75.36%, 99.06%] |
| TOP-K | 29 | 1/7 | **0.2835** | **0.9465** | **0.9561** | 0.960360 | **15/19 = 78.95%** | **[56.67%, 91.49%]** |
| MAX | 29 | 1/7 | 0.2917 | 0.9425 | 0.9425 | 0.965289 | 17/19 = 89.47% | [68.61%, 97.06%] |

Selected TOP-K max-frame distributions:

- positive mean/median: `0.8470 / 0.9644`;
- negative mean/median: `0.2091 / 0.1598`;
- negative p95: `0.6641`;
- один negative достигает raw `0.9972` и smoothed `0.96036`, задавая zero-FA threshold;
- четыре из 19 positives имеют smoothed maximum ниже `0.48`.

Именно единичные negative tail events и weak positives продолжают определять operating point, несмотря на хорошую aggregate AUC.

## FA/hour и DET

Validation negatives неизменны: 925 utterances / `T=1.007021 h`.

- один event = `0.993028 FA/hour`;
- для 0 observed events approximate upper bound `3/T = 2.979085 FA/hour`;
- exact two-sided 95% Garwood interval = `[0, 3.663162] FA/hour`.

У всех 12 validation-selected thresholds observed FA count равен 0 по конструкции rule. Это **не** означает истинный `0 FA/hour`.

Low-event DET для selected checkpoints показывает чувствительность к одному extreme negative:

| Pooling | FRR at 0 events/h observed | FRR at 1 event = 0.993 FA/h | FRR at 3 events = 2.979 FA/h |
|---|---:|---:|---:|
| CURRENT | 100.00% | 94.74% | 78.95% |
| SHARPER LSE | 94.74% | 84.21% | 68.42% |
| TOP-K | **78.95%** | **78.95%** | 68.42% |
| MAX | 89.47% | **52.63%** | **52.63%** |

MAX имеет особенно большой скачок между 0 и 1 event: один negative outlier поднимает threshold с примерно `0.8584` до `0.9653`. Но менять rule только для MAX нельзя; единый zero-FA rule был частью frozen comparison.

Figures:

- combined DET: [`../artifacts/pooling_ablation/figures/det_by_pooling.svg`](../artifacts/pooling_ablation/figures/det_by_pooling.svg);
- TOP-K DET: [`../artifacts/pooling_ablation/figures/det_topk_k3.svg`](../artifacts/pooling_ablation/figures/det_topk_k3.svg);
- all per-seed DET JSON: [`../artifacts/pooling_ablation/metrics/`](../artifacts/pooling_ablation/metrics/).

## Pooled/max-frame distributions

Selected-checkpoint positive/negative ECDFs находятся в [`../artifacts/pooling_ablation/figures/validation_score_distributions.svg`](../artifacts/pooling_ablation/figures/validation_score_distributions.svg). Per-utterance TRAIN/VALIDATION pooled scores и validation max-frame/smoothed maxima сохранены в `seed_*_scores.csv` внутри каждой metrics directory.

TOP-K отделяет bulk positive/negative distributions лучше CURRENT. Однако ROC AUC усредняет все pairwise rankings и почти не штрафует несколько critical negative maxima. Wake-word operating point при low FA/hour определяется именно этим хвостом, поэтому `AUC≈0.94` совместима с `FRR≈0.82` при zero observed validation FA.

## Quantitative overfit diagnosis

Learning curves: [`../artifacts/pooling_ablation/figures/learning_curves.svg`](../artifacts/pooling_ablation/figures/learning_curves.svg).

| Pooling | Best epochs across seeds | Best-checkpoint TRAIN AUC | Best-checkpoint VALIDATION AUC | AUC gap | Final TRAIN BCE | Final VALIDATION BCE |
|---|---|---:|---:|---:|---:|---:|
| CURRENT | 2 / 2 / 2 | 0.9834 ± 0.0098 | 0.8958 ± 0.0241 | 0.0876 ± 0.0147 | 0.0054 ± 0.0004 | 1.2687 ± 0.2911 |
| SHARPER LSE | 1 / 4 / 1 | 0.9637 ± 0.0334 | 0.8843 ± 0.0389 | 0.0793 ± 0.0068 | 0.0052 ± 0.0003 | 1.8444 ± 0.5402 |
| TOP-K | 1 / 1 / 1 | 0.9828 ± 0.0110 | 0.9329 ± 0.0193 | 0.0499 ± 0.0102 | 0.0099 ± 0.0061 | 1.4254 ± 0.3094 |
| MAX | 1 / 1 / 1 | 0.8741 ± 0.1766 | 0.8121 ± 0.1946 | 0.0621 ± 0.0209 | 0.0712 ± 0.1091 | 1.6161 ± 0.8013 |

Для большинства runs TRAIN AUC становится `>0.999` уже после 2–5 epochs, TRAIN balanced BCE стремится к нулю, а VALIDATION BCE быстро растёт. Early stopping корректно сохраняет ранние checkpoints, но не устраняет малый-data overfit. При этом TOP-K best checkpoint всё же имеет хорошую validation clip/max-frame discrimination, поэтому primary verdict — не `GENERALIZATION FAILURE`, а `OBJECTIVE STILL BROKEN` с существенным secondary overfit.

## Почему objective не считается fixed

TOP-K улучшил mean FRR на `10.52 percentage points` относительно CURRENT, но:

1. `82.46%` FRR остаётся непригодным для wake-word detector.
2. При 19 positives Wilson CI выбранного TOP-K seed равен `[56.67%, 91.49%]` и сильно перекрывается с CURRENT.
3. Один или несколько rare negative peaks продолжают задавать threshold.
4. Clip labels не гарантируют, что positive peak соответствует «алиса».
5. Все variants быстро переобучают 65 TRAIN positives.

Следовательно, pooling-only hypothesis исчерпана в рамках этих четырёх вариантов; продолжать tau/k sweep означало бы подстраиваться под VALIDATION.

## Следующий минимальный шаг — recommendation only

Необходимо перейти к **weak temporal supervision / alignment review**, не меняя архитектуру на DSConv:

1. Получить approximate target intervals для 65 TRAIN positives и отдельные diagnostic intervals для 19 VALIDATION positives. При таком объёме минимальный и проверяемый вариант — ручные start/end timestamps; forced alignment можно рассмотреть только как отдельный, предварительно проверяемый proposal.
2. В следующем эксперименте связать loss с target window: positive evidence разрешать внутри окна, а вне окна и на negative utterances явно подавлять high frame scores. Конкретную формулу утвердить до training.
3. Добавить localization metric на annotated VALIDATION, сохранив прежний event postprocessing и не открывая final sets до freeze.
4. Только после подтверждения temporal localization повторить 3 seeds и review. Не добавлять одновременно augmentation/новую architecture, чтобы сохранить причинную интерпретацию.

Это только рекомендация. Timestamp annotation, alignment и новая loss в Phase 1D **не реализовывались**.

## Tests, artifacts and limitations

Focused tests проверяют max mask, top-k mask, обе LSE masks и padding invariance всех variants в [`../tests/test_pooling.py`](../tests/test_pooling.py). Полный suite после добавления Phase 1D содержит 31 test.

Checkpoints и per-seed histories/metrics находятся в [`../artifacts/pooling_ablation/`](../artifacts/pooling_ablation/). Каждый checkpoint содержит pooling/model/training config, seed, best epoch, optimizer state, deterministic runtime и frozen hashes.

Limitations:

- VALIDATION содержит только 19 positives и 1.007 h negatives; FRR CI и FA resolution грубые.
- Все variant comparisons выполнены на той же VALIDATION и не являются final generalization estimates.
- Zero-FA threshold rule статистически нестабилен как maximum estimator, но был сохранён для controlled comparison.
- Speaker/session/device IDs отсутствуют.
- Frame events не имеют ground-truth timestamps; localization на target не проверена.
- No TEST / FA HOLDOUT / CONFUSABLE results существуют для Phase 1D — это намеренная leakage guarantee.

**Phase 1D остановлен. DSConv, augmentation, forced alignment и дальнейший pooling sweep не начаты.**
