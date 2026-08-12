# Phase 1D — temporal diagnosis of the Phase 1C baseline

## Scope

Эта диагностика выполнена **до новых Phase 1D training runs** на трёх существующих Phase 1C checkpoints (`seed 17/29/43`) и только на frozen VALIDATION. Архитектура, frontend, normalization, manifests, smoothing, refractory и checkpoints не менялись. POSITIVE TEST, NEGATIVE FA HOLDOUT и CONFUSABLE SET не читались и не оценивались.

Цель — проверить гипотезу: возникает ли хорошее clip-level ranking без соответствующего разделения максимальных frame scores.

Machine-readable summary: [`../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/summary.json`](../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/summary.json). Общая ECDF-визуализация: [`../artifacts/pooling_ablation/figures/current_checkpoint_distributions.svg`](../artifacts/pooling_ablation/figures/current_checkpoint_distributions.svg).

## Сохранённые признаки

Для каждого из 944 validation utterances и каждого seed сохранены:

- clip pooled logit;
- max frame logit и raw sigmoid probability;
- mean frame probability;
- top-3 и top-5 frame probabilities и их средние;
- количество raw frame probabilities `≥ 0.5`, `0.7`, `0.9`, `0.95`, `0.99`;
- output frame count, utterance duration, label, transcript и ID.

CSV-файлы:

- [`seed_17_utterances.csv`](../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/seed_17_utterances.csv);
- [`seed_29_utterances.csv`](../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/seed_29_utterances.csv);
- [`seed_43_utterances.csv`](../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/seed_43_utterances.csv).

Frame probability означает `sigmoid(temporal_logit)` **до** causal smoothing. Никакого forced alignment нет; metric описывает только величину score где-то внутри utterance.

## Главный результат

Гипотеза в строгой формулировке **не подтвердилась**: max-frame ranking не хуже clip ranking. Напротив, ROC AUC максимального raw frame score немного выше для всех seeds.

| Seed | Clip pooled-logit AUC | Max-frame AUC | Positive max-prob median | Negative max-prob median | Negative p95 | Negative maximum |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.8826 | 0.9001 | 0.990525 | 0.360822 | 0.958616 | 0.999073 |
| 29 | 0.8811 | 0.9048 | 0.994979 | 0.380022 | 0.967422 | **0.999986** |
| 43 | 0.9236 | 0.9285 | 0.994218 | 0.280391 | 0.849596 | 0.999614 |
| mean | 0.8958 | 0.9111 | — | — | — | — |

Проблема находится не в общем ranking, а в **extreme-tail overlap**:

1. Большинство negatives имеет существенно меньший maximum, поэтому AUC хорошая.
2. Несколько negatives имеют почти единичные peaks. У seed 29 максимальный negative raw score `0.999986` даже выше максимального positive raw score `0.999961`.
3. Одновременно часть positives имеет слабый maximum: minimum по seeds равен `0.3518`, `0.3712`, `0.2800`.
4. Fixed zero-validation-FA rule зависит именно от единственного наибольшего negative smoothed score, а не от среднего ranking. Поэтому threshold становится почти единицей и отвергает большинство positives.

Иными словами, clip separation сопровождается max-frame separation в bulk distribution, но **не достаточным разделением хвостов для low-FA event operating point**.

## Конкретные validation tails

Для выбранного Phase 1C seed 29 максимальный causal-smoothed negative score `0.9999709` принадлежит `farfield:validation:120`, transcript:

```text
салют у меня выплачено взыскание а арест с карт не снят подскажите что нужно делать
```

Три lowest-scoring positives имеют максимальный smoothed score лишь `0.3712`, `0.3835`, `0.4044`:

| ID | Max smoothed probability | Transcript |
|---|---:|---|
| `farfield:train:3843` | 0.3712 | `салют алиса какой рейтинг у сериала хороший доктор` |
| `farfield:train:1588` | 0.3835 | `сбер алиса поставь мне будильник на двадцать два ноль ноль на каждый день` |
| `farfield:train:8` | 0.4044 | `алиса найди фильм призрачный гонщик два` |

Эти примеры показывают overlap, но не устанавливают акустическую причину. В частности, высокий negative peak может быть связан с другим assistant context, фонетическим фрагментом или артефактом; без timestamp labels это неизвестно.

## Positive temporal traces

Для каждого из 19 positive validation utterances создан отдельный график `causal score availability time → raw frame probability` с transcript в заголовке и линиями всех трёх Phase 1C seeds. Время output index `j` показано как `0.025 + 0.020·j` seconds — момент, когда causal score доступен с учётом 25 ms frontend window. Это не target alignment.

Index с metadata: [`positive_trace_index.json`](../artifacts/pooling_ablation/metrics/current_temporal_diagnosis/positive_trace_index.json).

| # | Utterance | Trace |
|---:|---|---|
| 1 | `farfield:train:8` — `алиса найди фильм призрачный гонщик два` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/01_farfield_train_8.svg) |
| 2 | `farfield:train:390` — `салют алиса подскажи пожалуйста курс доллара в россии в альфа` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/02_farfield_train_390.svg) |
| 3 | `farfield:train:453` — `сбер алиса баланс кредитной карты альфа банка` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/03_farfield_train_453.svg) |
| 4 | `farfield:train:1588` — `сбер алиса поставь мне будильник на двадцать два ноль ноль на каждый день` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/04_farfield_train_1588.svg) |
| 5 | `farfield:train:2263` — `салют алиса машина` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/05_farfield_train_2263.svg) |
| 6 | `farfield:train:2645` — `алиса оплати связь другу` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/06_farfield_train_2645.svg) |
| 7 | `farfield:train:2983` — `салют алиса найди мне все фильмы стивена спилберга` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/07_farfield_train_2983.svg) |
| 8 | `farfield:train:3566` — `джой алиса стоит ли смотреть фильм елки последние` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/08_farfield_train_3566.svg) |
| 9 | `farfield:train:3843` — `салют алиса какой рейтинг у сериала хороший доктор` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/09_farfield_train_3843.svg) |
| 10 | `farfield:train:5336` — `джой алиса порекомендуй мне фильмы две тысячи девятнадцатого года` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/10_farfield_train_5336.svg) |
| 11 | `farfield:train:5782` — `джой алиса помоги мне пополнить счет на три тысячи рублей лоцман дополнительное питание` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/11_farfield_train_5782.svg) |
| 12 | `farfield:train:6510` — `сбер алиса закрой приложение видеосвязи` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/12_farfield_train_6510.svg) |
| 13 | `farfield:train:7752` — `джой алиса поставь таймер на час больше` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/13_farfield_train_7752.svg) |
| 14 | `farfield:train:7838` — `афина алиса включи линдеман юкон` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/14_farfield_train_7838.svg) |
| 15 | `farfield:train:8051` — `афина алиса включи музыку для завтрака` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/15_farfield_train_8051.svg) |
| 16 | `farfield:train:8191` — `сбер алиса какая валюта действует в каире` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/16_farfield_train_8191.svg) |
| 17 | `farfield:train:8563` — `алиса какая валюта используется в нью йорке` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/17_farfield_train_8563.svg) |
| 18 | `farfield:train:8585` — `сбер алиса подскажи пожалуйста курс доллара тайвань` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/18_farfield_train_8585.svg) |
| 19 | `farfield:train:9483` — `алиса найди мне комедию` | [SVG](../artifacts/pooling_ablation/figures/current_positive_traces/19_farfield_train_9483.svg) |

## Diagnostic conclusion

Phase 1C не страдает от полного отсутствия temporal-score ranking. Он страдает от сочетания:

- rare negative high-score tails;
- нескольких очень слабых positive utterances;
- weak MIL objective, который не связывает peak с target token;
- fixed zero-FA maximum rule на всего 1.007 h validation negatives.

Поэтому следующий pooling-only experiment должен оценивать не только clip AUC, но и max-frame tail, smoothed-score tail и event FRR при неизменном threshold rule. Именно это выполнено в [`pooling_ablation.md`](pooling_ablation.md).

## Limitations

- Всего 19 validation positives; один reject меняет FRR на 5.263 percentage points.
- Никаких word timestamps или frame labels нет. Даже peak в ожидаемой transcript области не доказывает localization на «алиса».
- Графики показывают raw sigmoid scores, тогда как event detector применяет 100 ms causal smoothing.
- VALIDATION использован для диагностики и model/threshold selection; результат не является final test estimate.
- Speaker/session/device independence по-прежнему нельзя проверить из доступных metadata.
