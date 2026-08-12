# Phase 1C — standard causal Conv1D baseline

## Решение

Phase 1C реализован как **одна архитектура × три deterministic seeds**, но полученный event detector непригоден для продолжения эксперимента. Clip-level ранжирование на VALIDATION заметно лучше случайного (`ROC AUC 0.896 ± 0.024`), однако validation-selected event thresholds почти равны 1 и дают `84.2–100%` FRR. Это не рабочая wake-word operating point.

По условию остановки выполнена диагностика; **Depthwise-Separable Conv, architecture/tau sweep, augmentation, forced alignment и оценка на POSITIVE TEST / NEGATIVE FA HOLDOUT / CONFUSABLE SET не запускались**. Исправлять результат подбором postprocessing или threshold на финальных наборах нельзя.

Machine-readable результаты находятся в [`../artifacts/baseline/metrics/summary.json`](../artifacts/baseline/metrics/summary.json), validation-only повторная оценка — в [`../artifacts/baseline/metrics/evaluation_validation.json`](../artifacts/baseline/metrics/evaluation_validation.json), DET curve — в [`../artifacts/baseline/figures/validation_det.svg`](../artifacts/baseline/figures/validation_det.svg).

## Архитектура и tensor shapes

Единственная модель определена в [`../src/miniwakeword/models/baseline.py`](../src/miniwakeword/models/baseline.py). Все convolutions имеют bias; temporal padding только левый. BatchNorm, residual connections, bottleneck и альтернативные activations отсутствуют.

| Слой | Конфигурация | Left padding | Выход |
|---|---|---:|---|
| input | frozen log-Mel | — | `[B, 40, T]` |
| stem | `Conv1d(40→48, k=3, stride=2, dilation=1)` + ReLU | 2 | `[B, 48, ceil(T/2)]` |
| block 1 | `Conv1d(48→48, k=5, stride=1, dilation=1)` + ReLU | 4 | `[B, 48, ceil(T/2)]` |
| block 2 | `Conv1d(48→48, k=5, stride=1, dilation=2)` + ReLU | 8 | `[B, 48, ceil(T/2)]` |
| block 3 | `Conv1d(48→48, k=5, stride=1, dilation=4)` + ReLU | 16 | `[B, 48, ceil(T/2)]` |
| head | `Conv1d(48→1, k=1)` | 0 | `[B, 1, ceil(T/2)]` |

Receptive field вычисляется программно, а не задаётся константой. Для последовательности temporal layers:

```text
RF_0 = 1, jump_0 = 1
RF_i = RF_(i-1) + (kernel_i - 1) · dilation_i · jump_(i-1)
jump_i = jump_(i-1) · stride_i
```

Результат: **59 input log-Mel frames**, output stride 2 frames. При frozen frontend с 25 ms window и 10 ms hop waveform span равен `25 + (59−1)·10 = 605 ms`; output rate — **50 scores/s**.

| Efficiency property | Значение |
|---|---:|
| parameters | 40,561 |
| raw fp32 parameter bytes | 162,244 B (158.44 KiB) |
| serialized fp32 `state_dict` | 165,957 B (162.07 KiB) |
| full training checkpoint per seed | 501,139 B (489.39 KiB) |
| MAC/s audio | 2,018,400 |

MAC count включает kernel multiplications для stem, трёх standard Conv1D blocks и head, но не считает bias additions, ReLU, frontend и postprocessing.

## Clip-level MIL objective

Для utterance `i` с `L_i` valid output frames temporal logits агрегируются фиксированным masked length-normalized smooth-max:

```text
z_i = τ · (logsumexp(logit[i, 0, :L_i] / τ) − log(L_i))
τ = 0.5
loss = BCEWithLogitsLoss(z_i, clip_label_i)
```

Padding получает `−inf` до `logsumexp` и полностью исключён. Вычитание `log(L_i)` устраняет систематическое повышение pooled score с длиной utterance. `τ` зафиксирован до финального запуска и не перебирался.

## Данные, баланс и обучение

Training harness находится в [`../src/miniwakeword/training.py`](../src/miniwakeword/training.py), entry point — [`../scripts/train_baseline.py`](../scripts/train_baseline.py).

| Frozen part | Positives | Negatives | Audio hours | Использование |
|---|---:|---:|---:|---|
| TRAIN | 65 | 4,705 | 5.114483 | gradient updates only |
| VALIDATION | 19 | 925 | 1.031362 | early stopping, seed/checkpoint selection, threshold selection |

Использованы только frozen TRAIN и VALIDATION manifests и frozen Phase 1B normalization. Features вычислялись в памяти из исходных WAV; slicing и augmentation не выполнялись. Скрипт допускает только имена `train_ids.txt` и `val_ids.txt`, проверяет их SHA-256, отсутствие ID overlap, SHA frozen frontend и принадлежность normalization artifact к TRAIN.

Class imbalance компенсируется ровно одним способом: каждый batch содержит **32 positives + 32 negatives**. Positive rows воспроизводимо oversample-ятся, negative rows переставляются deterministic generator; `pos_weight` отсутствует. Это даёт class-balanced optimization target и не применяет двойную компенсацию.

Финальный протокол:

- seeds: `17`, `29`, `43`; Python, NumPy и PyTorch RNG фиксированы, deterministic algorithms включены;
- AdamW, learning rate `1e-3`, weight decay `1e-4`;
- batch size 64, 75 batches/epoch;
- gradient norm clipping `1.0`;
- максимум 30 epochs;
- early stopping patience 6, minimum improvement `1e-4`;
- checkpoint criterion: minimum class-balanced validation BCE, то есть среднее positive-class и negative-class mean BCE;
- validation batching sequential, без shuffle;
- framework/runtime: Python 3.12.13, NumPy 2.3.5, PyTorch 2.13.0, CPU.

Все три seed остановились после epoch 8; лучший checkpoint во всех случаях был на epoch 2. После epoch 2 TRAIN loss продолжал падать, но validation positive loss рос: это явный ранний overfit, корректно остановленный сохранением best checkpoint.

Перед финальным протоколом короткий диагностический запуск с 4 positives на batch оказался неработоспособным: positive BCE рос и clip ranking оставался около случайного. Его неполные checkpoints были отброшены и атомарно заменены. Исправление ограничилось выбором одного контролируемого финального batching strategy `32/32`; архитектура, `τ`, frontend и splits не менялись.

## Validation corpus и статистическое разрешение

Inventory вычислен до threshold selection и сохранён в [`../artifacts/baseline/metrics/validation_inventory.json`](../artifacts/baseline/metrics/validation_inventory.json).

| Validation subset | Count | Duration |
|---|---:|---:|
| positives | 19 | 0.024342 h |
| negatives | 925 | 1.007021 h |
| total | 944 | 1.031362 h |

Один negative event соответствует `1 / 1.007021 = 0.993028 FA/hour`. При нуле наблюдаемых events:

- approximation `3/T`: **2.979085 FA/hour**;
- exact two-sided 95% Garwood interval: **[0, 3.663162] FA/hour**.

Поэтому VALIDATION не способен различать sub-1 FA/hour уровни и тем более не поддерживает production FAR claim. Наблюдение `0 events` ниже в таблицах — это point count на использованном validation corpus, **не доказательство истинного `0 FA/hour`**.

## Event postprocessing и threshold

Validation-only harness реализован в [`../src/miniwakeword/evaluation.py`](../src/miniwakeword/evaluation.py), повторный entry point — [`../scripts/evaluate_baseline.py`](../scripts/evaluate_baseline.py).

```text
temporal logits
→ numerically stable sigmoid
→ causal moving average, 5 output frames = 100 ms
→ threshold
→ refractory, 50 output frames = 1.0 s
→ events
```

Startup smoothing делится на фактически доступное число прошлых frames. Refractory и smoothing state не переносятся между utterances; independent negative WAVs физически не склеиваются.

Зафиксированное validation rule: `threshold = nextafter(max negative causal-smoothed probability, +∞)`. Оно намеренно выбирает threshold непосредственно выше максимума VALIDATION negatives и тем самым даёт 0 observed validation FA. Это жёсткое provisional rule, а не заявка на генерализацию. POSITIVE TEST и NEGATIVE FA HOLDOUT не читались ни при model/seed selection, ни при выборе threshold.

## Результаты трёх seeds

| Seed | Best epoch | Balanced val BCE | ROC AUC | Average precision | Threshold | Validation FRR (Wilson 95%) | Observed FA/h (exact Poisson 95%) |
|---:|---:|---:|---:|---:|---:|---|---|
| 17 | 2/8 | 0.4493 | 0.8826 | 0.4741 | 0.998136 | 16/19 = 84.21% `[62.43%, 94.48%]` | 0/1.007 h = 0 `[0, 3.663]` |
| 29 | 2/8 | **0.4273** | 0.8811 | 0.3968 | 0.999971 | 19/19 = 100% `[83.18%, 100%]` | 0/1.007 h = 0 `[0, 3.663]` |
| 43 | 2/8 | 0.4415 | 0.9236 | 0.5712 | 0.998424 | 18/19 = 94.74% `[75.36%, 99.06%]` | 0/1.007 h = 0 `[0, 3.663]` |
| mean ± sample std | — | 0.4394 ± 0.0111 | 0.8958 ± 0.0241 | 0.4807 ± 0.0874 | 0.998844 ± 0.000987 | 92.98% ± 8.04 pp | observed count 0 for every seed |

Seed 29 выбран строго по заранее используемому minimum balanced validation BCE. Seed 43 имеет лучший AUC, но выбирать его постфактум по более приятной метрике означало бы изменить model-selection rule после просмотра результатов.

Для выбранного seed 29 low-event часть validation DET показывает отсутствие пригодного компромисса:

| Threshold | False activations | FA/hour | False rejects | FRR |
|---:|---:|---:|---:|---:|
| 0.999971 | 0 | 0.000 | 19/19 | 100.00% |
| 0.998876 | 1 | 0.993 | 18/19 | 94.74% |
| 0.997644 | 2 | 1.986 | 16/19 | 84.21% |
| 0.996774 | 3 | 2.979 | 15/19 | 78.95% |
| 0.990439 | 4 | 3.972 | 12/19 | 63.16% |
| 0.988901 | 6 | 5.958 | 11/19 | 57.89% |
| 0.984532 | 10 | 9.930 | 10/19 | 52.63% |

Полная 401-point curve сохранена в [`../artifacts/baseline/metrics/validation_det_curve.json`](../artifacts/baseline/metrics/validation_det_curve.json). Она остаётся validation diagnostic; никакие curve points не использовались для post-hoc изменения frozen smoothing/refractory или для открытия final test.

## Диагностика результата

Модель обучила некоторую clip-level class separation, но objective и event decision несовместимы в текущем виде:

1. Для одиночного доминирующего temporal spike length-normalized smooth-max приблизительно равен `max_logit − τ·log(L)`. Поэтому очень высокий отдельный negative frame может частично скрываться нормировкой в приемлемом clip pooled logit. Clip BCE/ranking при этом выглядит умеренно хорошо, а max-based event threshold вынужден приближаться к 1.
2. Weak clip label требует лишь высокого aggregate score где-то в positive utterance. Без temporal labels или alignment он не доказывает, что peak относится к слову «алиса», а не к контексту или артефакту.
3. Training history показывает быстрое запоминание: negative BCE почти исчезает после epoch 2, тогда как positive validation BCE ухудшается.
4. Zero-observed-FA rule использует экстремум всего validation negative score distribution и потому особенно нестабилен на 1.007 h. Его нельзя переносить как надёжную FAR guarantee.

Следовательно, Phase 1C baseline не следует оценивать на frozen final sets или использовать как основание для DSConv. Возможная следующая фаза должна сначала отдельно утвердить новый weak-localization/pooling design и evaluation rule; это будет новый эксперимент, а не скрытая подстройка Phase 1C.

## CPU measurement

На `Darwin arm64`, PyTorch CPU, один thread, вход `[1, 40, 100]` (1.015 s represented waveform span), 50 warm-up и 300 timed runs:

| Metric | Result |
|---|---:|
| median latency | 0.140292 ms |
| p95 latency | 0.170541 ms |
| median RTF | 0.0001382 |

Это **model-only** microbenchmark. Он исключает audio decode/resampling, frozen log-Mel frontend, tensor collation, event postprocessing и I/O, поэтому не является end-to-end streaming latency.

## Sanity checks и воспроизводимость

В [`../tests/test_baseline.py`](../tests/test_baseline.py) и [`../tests/test_evaluation.py`](../tests/test_evaluation.py) проверены:

1. padding exclusion и length normalization в MIL pool;
2. совпадение valid output для standalone utterance и того же utterance в padded batch (`rtol/atol=1e-6`);
3. causal property: изменение будущего input не меняет уже вычисленные output scores;
4. программный receptive field `59`, waveform span `605 ms`, output rate `50 Hz`;
5. manifest allowlist только TRAIN/VALIDATION и frozen SHA checks;
6. validation-only threshold selection без API/path к TEST/FA/confusable;
7. finite model output, sigmoid, pooling, losses и gradient norms;
8. checkpoint payload с seed, best epoch, model/training config, optimizer, runtime и hashes frozen inputs;
9. causal smoothing, per-utterance refractory reset, Wilson и exact Garwood reference values;
10. parameter/MAC counts и tensor shapes.

Итог: **26/26 tests passed** — 15 Phase 1C checks плюс 11 frozen frontend checks. Все JSON histories/metrics и все checkpoint tensors проверены на отсутствие NaN/Inf. Checkpoint SHA-256:

| Seed | SHA-256 |
|---:|---|
| 17 | `bf7e34281e32d2faafbb148ee08da6d0e7df9a124680c8b3aeeb8a11951c60d7` |
| 29 | `5666652868f42f4d05a7f994e7457b64e3390057c434d2d68462d683a6e515fc` |
| 43 | `3fe7b3c9436f4bebe5165a20fd13cd304b511887bfd8eaa700b8ce952ae535d6` |

Reproduction after installing [`../requirements-baseline.txt`](../requirements-baseline.txt):

```bash
python3 scripts/train_baseline.py
python3 scripts/evaluate_baseline.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Если required TRAIN/VALIDATION WAV cache отсутствует, training/evaluation command требует явный `--download-missing`. Исходные WAV не изменяются; derived log-Mel files не сохраняются.

## Leakage guarantees и limitations

- Frozen hashes подтверждены для всех пяти Phase 1A manifests, Phase 1B frontend и TRAIN normalization artifact; ни один из них не изменён.
- Gradient updates читают только TRAIN. Early stopping, checkpoint/seed и threshold selection читают только VALIDATION.
- POSITIVE TEST, NEGATIVE FA HOLDOUT и CONFUSABLE SET не открывались в Phase 1C. Отсутствие их IDs в training/evaluation обеспечивается manifest allowlist и тестом.
- Split был выполнен на source utterance до features; train-derived clips не создавались.
- Golos metadata по-прежнему не содержит speaker/session/device IDs, поэтому speaker/session independence нельзя доказать.
- Всего 19 real farfield validation positives: FRR имеет шаг 5.263 percentage points и широкие Wilson intervals.
- 1.007 h validation negatives дают грубое FA/hour resolution; zero-event upper bound остаётся 3.663 FA/hour.
- Clip-level MIL не предоставляет temporal alignment. Даже event внутри positive clip не доказывает peak на «алиса».
- Causal model реализован offline по utterances; stateful chunked inference и end-to-end streaming frontend не реализованы.
- Умеренные clip AUC/AP не компенсируют провал event operating point и не разрешают финальную evaluation.

**Phase 1C остановлен на диагностике standard Conv1D baseline.**
