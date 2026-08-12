# Controlled KWS dataset design — target `салют`

**STATUS: REJECTED BEFORE AUDIO LOADING / NORMALIZATION / TRAINING. DO NOT RUN.**

The target was rejected by the boundary-resistant re-review in `reports/controlled_keyword_selection.md`: 98.95% of exact `салют` occurrences are utterance-initial. The frozen manifests and protocol below are retained only as provenance; they are not an active experiment design.

Эксперимент `алиса`, его manifests, frontend statistics, checkpoints и reports не изменяются. Новый experiment использует отдельные `data/splits/salut/` и `artifacts/salut_baseline/`.

## Frozen assignment

| split | N | positive | negative | positive h | negative h | total h | official origin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4730 | 1489 | 3241 | 1.794425 | 3.413595 | 5.208020 | train:4730 |
| validation | 2966 | 133 | 2833 | 0.158879 | 3.000297 | 3.159176 | train:2033, validation:933 |
| test_positive | 461 | 461 | 0 | 0.346938 | 0.000000 | 0.346938 | test:461 |
| fa_negative | 4262 | 0 | 4262 | 0.000000 | 4.000782 | 4.000782 | test:1455, train:2807 |

Official positives сохранены без subsampling: 1489 TRAIN, 133 VALIDATION, 461 closed TEST. Labels определяются exact normalized token `салют`; лемматизация не применяется.

VALIDATION negatives расширены до 2833 utterances / 3.000297 h: все 800 official validation negatives плюс детерминированно зарезервированные official-train negatives.

Final FA holdout заморожен как 4262 utterances / 4.000782 h: все 1455 official test negatives плюс другой непересекающийся official-train reserve. Он не используется при normalization, training, checkpoint/threshold selection или validation reporting.

## Leakage checks

- Все 12419 source rows назначены ровно одному conceptual split; cross-split ID overlap = 0.

- `(source, revision, official_split, row_index)` уникален для каждого assigned row; source-row overlap = 0.

- В TRAIN/VALIDATION/FA negatives нет exact token `салют`; closed TEST-positive manifest содержит только positives.

- Split выполняется на original utterance ID до position jitter; train-derived clips в validation/final sets отсутствуют.

Normalized transcript overlap не считается recording leakage: одинаковый текст в разных source rows остаётся отдельной записью. Проверенные overlaps:

| pair | shared transcripts | left utt | right utt |
| --- | --- | --- | --- |
| train vs validation | 83 | 101 | 90 |
| train vs test_positive | 3 | 3 | 4 |
| train vs fa_negative | 58 | 68 | 62 |
| validation vs test_positive | 0 | 0 | 0 |
| validation vs fa_negative | 54 | 55 | 57 |
| test_positive vs fa_negative | 0 | 0 | 0 |

## Position-shortcut control

TRAIN применяет label-independent zero-prefix jitter на каждом presentation: `K ~ DiscreteUniform{0,…,80}` frontend hops, то есть 0–800 ms с шагом 10 ms. Seed зависит от run seed, epoch, presentation index и utterance ID, но не от class label.

Реализация использует frozen `center=False` frontend и exact feature decomposition для waveform `K*160` leading zero samples: полные zero frames + максимум два boundary frames + исходные frames. Это даёт тот же log-Mel sequence, что прямой waveform prepend, без повторного FFT всего utterance.

VALIDATION имеет две сохранённые views одного и того же ID set:

- `ORIGINAL_POSITION`: prefix = 0 для всех examples.
- `POSITION_MATCHED`: frozen hash seed 20260812, тот же uniform 0–800 ms механизм для обеих classes.

| class | N | mean ms | median | p25 | p75 | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positive | 133 | 356.99 | 340.0 | 170.0 | 520.0 | 0 | 800 |
| negative | 2833 | 400.65 | 400.0 | 200.0 | 600.0 | 0 | 800 |
| all | 2966 | 398.70 | 400.0 | 200.0 | 600.0 | 0 | 800 |

Главный validation result — `POSITION_MATCHED`. Primary threshold выбирается только на POSITION_MATCHED; тот же numeric threshold затем применяется к ORIGINAL_POSITION для direct diagnostic comparison.

## Frozen frontend and normalization

Frontend неизменен: 16 kHz, 25 ms / 400-sample window, 10 ms / 160-sample hop, 40 Slaney log-Mel, `center=False`.

Channel mean/std пересчитываются только по **unjittered new TRAIN** utterances. Validation, TEST и FA holdout не участвуют; stochastic position jitter рассматривается как post-split training preprocessing и не входит в normalization accumulator.

## Epoch semantics

Balanced batch остаётся 32 positive + 32 negative, TOP-K(k=3) BCE без `pos_weight`. Epoch = ceil(1489/32) = 47 batches:

- unique positives per epoch: 1489 / 1489;
- positive slots: 1504, average presentations/positive = 1.010074;
- unique negatives per epoch: 1504 / 3241, coverage = 46.41%;
- total optimizer examples/epoch: 3008.

Sampler делает cyclic permutation positives только для 15 overflow slots; большинство positives встречается ровно один раз. Negatives в пределах epoch не повторяются, потому что negative pool больше 1504 slots.

## Validation operating point — fixed before training

POSITION_MATCHED validation negative exposure = 3.315588 h (включая frozen prefixes). Один observed event = 0.301606 FA/h. Primary budget заранее выбран как **1.0 FA/h**, что допускает до 3 observed events; zero-event threshold не требуется.

Будут сохранены DET curves и FRR points при budgets: 0, 0.5, 1.0, 2.0, 3.663 и 10 FA/h. Для каждого выбранного point: Wilson 95% CI для FRR и exact Garwood Poisson 95% CI для FA/hour.

Threshold extraction: minimum FRR among POSITION_MATCHED DET points with observed FA/hour ≤ budget; ties prefer fewer FA, then higher threshold. Для primary 1.0 FA/h дополнительно frozen requirement: 1–3 observed events (не zero-event point). TEST не участвует.

## Frozen model/training protocol

- Standard Causal Conv1D без изменений: 40→48 channels, stride-2 stem, dilations 1/2/4, 40,561 parameters, RF 59 input frames / 605 ms.
- Weak objective: TOP-K pooling, `k=3`, clip BCE.
- AdamW `lr=1e-3`, weight decay `1e-4`, gradient clip `1.0`, max 30 epochs.
- Checkpoint selection: maximize validation clip max-valid-frame ROC AUC; patience 6, `min_delta=1e-4`.
- Exactly seeds 17 / 29 / 43; deterministic CPU runtime; no sweep.
- Postprocess unchanged: sigmoid → causal 5-frame smoothing → threshold → 50-frame refractory.

## Predeclared diagnostic decision

Metrics aggregated as mean across seeds. The rules below are frozen before any new audio features or model results are loaded:

1. `WORKING_CONTROLLED_KWS` iff POSITION_MATCHED max-frame ROC AUC ≥ 0.80; its AUC is no more than 0.05 below ORIGINAL; POSITION_MATCHED FRR @ 1.0 FA/h is no more than 10 pp worse than ORIGINAL at the same threshold; and POSITION_MATCHED FRR @ 3.663 FA/h is at least 10 pp below the preserved low-resource `алиса` TOP-K reference 52.63% (therefore ≤42.63%).

2. `POSITION_SHORTCUT` iff ORIGINAL max-frame ROC AUC ≥ 0.80 and either matched AUC drops by >0.05 or matched FRR @ 1.0 FA/h degrades by >10 pp under the matched-selected threshold.

3. Otherwise `PIPELINE_OR_TASK_FAILURE` (controlled success was not established without a position-only explanation).

Этот criterion диагностический, не production acceptance gate. Validation используется и для checkpoint/threshold selection, поэтому result не является independent final estimate.

## Frozen final sets and limitations

Final FA holdout resolution if later authorized: T=4.000782 h, one event=0.249951 FA/h, approximate zero-event 95% upper bound `3/T`=0.749853 FA/h. В этой фазе holdout не открывается после freeze и не оценивается.

Speaker/session IDs отсутствуют; speaker/session disjointness нельзя гарантировать. Transcript overlap не равен recording overlap, но может отражать repeated prompt templates. Zero-prefix — первый controlled position variant и не моделирует реальный background context.

После VALIDATION verdict — STOP. TEST, final FA holdout, DSConv, forced alignment, temporal supervision, architecture/loss sweep и augmentation beyond position jitter запрещены.
