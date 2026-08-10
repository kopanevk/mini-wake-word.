# Phase 1A dataset design — frozen v2

## Decision

Primary MVP remains **farfield keyword spotting for the exact token `алиса`**. Positives and ordinary negatives come only from `bond005/sberdevices_golos_100h_farfield`, so source/domain does not determine the class. Crowd data is not mixed into the primary experiment; `crowd → farfield` remains an optional, separately reported domain-transfer experiment.

The five manifests in [`../data/splits/`](../data/splits/) are frozen before audio slicing, augmentation, feature extraction, model fitting, or threshold selection. IDs are real audited Dataset Viewer row IDs with the form `farfield:<source_split>:<row_index>`.

## Frozen manifests

| Phase 1A part | Manifest | Positives | Negatives | Total utterances | Positive h | Negative h | Total h |
|---|---|---:|---:|---:|---:|---:|---:|
| TRAIN | [`train_ids.txt`](../data/splits/train_ids.txt) | 65 | 4 705 | 4 770 | 0.080746 | 5.033736 | 5.114483 |
| VALIDATION | [`val_ids.txt`](../data/splits/val_ids.txt) | 19 | 925 | 944 | 0.024342 | 1.007021 | 1.031362 |
| POSITIVE TEST | [`test_positive_ids.txt`](../data/splits/test_positive_ids.txt) | 19 | 0 | 19 | 0.026205 | 0 | 0.026205 |
| NEGATIVE FA HOLDOUT | [`fa_negative_ids.txt`](../data/splits/fa_negative_ids.txt) | 0 | 6 543 | 6 543 | 0 | 6.396366 | 6.396366 |
| CONFUSABLE SET | [`confusable_ids.txt`](../data/splits/confusable_ids.txt) | 0 | 53 | 53 | 0 | 0.061641 | 0.061641 |

Все 103 farfield positives распределены как **65/19/19** между train/validation/positive test. Всего в manifests назначено 12 329 source utterances и 12.630056 h audio.

## Происхождение 103 farfield positives

Проверены все exact-positive rows в существующих cached metadata:

| Upstream official split | Positives | Positive h | Phase 1A assignment |
|---|---:|---:|---|
| train | 87 | 0.110093 | 57 TRAIN, 19 VALIDATION, 11 POSITIVE TEST |
| validation | 8 | 0.010411 | 8 TRAIN |
| test | 8 | 0.010789 | все 8 POSITIVE TEST |
| **Total** | **103** | **0.131293** | **65/19/19** |

Official-test positive set сохранён целиком. Чтобы final test достиг 19 examples, к нему до любой model/audio processing навсегда добавлены 11 upstream-train positives. VALIDATION получает другие 19 upstream-train positives. Восемь upstream-validation positives переведены в TRAIN; upstream label здесь является происхождением row, а не окончательным Phase 1A assignment.

## Статистическое разрешение FRR

Исходное 87/8/8 разбиение непригодно для устойчивого FRR estimate: один false reject на 8 examples меняет point estimate на 12.5 п.п. Рассматривался минимальный вариант 73/15/15 (шаг 6.67%), но выбран сбалансированный **65/19/19**: он сохраняет 65 real positives для обучения и уменьшает шаг обеих evaluation частей до 5.26%.

Wilson intervals ниже — two-sided 95%, `z = 1.96`, без continuity correction. TRAIN приведён только для полноты арифметики; train FRR не является evaluation metric.

| Positive part | N | Минимальный шаг `1/N` | 0 false rejects: FRR, Wilson 95% CI | 1 false reject: FRR, Wilson 95% CI | 2 false rejects: FRR, Wilson 95% CI |
|---|---:|---:|---|---|---|
| TRAIN | 65 | 1.538% | 0%; [0%, 5.580%] | 1.538%; [0.272%, 8.213%] | 3.077%; [0.848%, 10.543%] |
| VALIDATION | 19 | 5.263% | 0%; [0%, 16.818%] | 5.263%; [0.935%, 24.639%] | 10.526%; [2.936%, 31.394%] |
| POSITIVE TEST | 19 | 5.263% | 0%; [0%, 16.818%] | 5.263%; [0.935%, 24.639%] | 10.526%; [2.936%, 31.394%] |

Даже при 19 positives интервалы остаются широкими. Например, 0/19 false rejects совместимы с истинным FRR вплоть до 16.8% по Wilson 95% CI. Поэтому результат можно использовать для sanity/MVP comparison, но не для точного production FRR claim.

## Как построено разбиение

### TRAIN

TRAIN содержит 65 positives: 57 upstream-train и все 8 upstream-validation positives. Ordinary target-free pool не изменён: 4 705 farfield negatives / 5.034 h. Любое будущее slicing или augmentation разрешено только после чтения manifest и только для этих TRAIN IDs.

### VALIDATION

VALIDATION содержит 19 positives, выделенных только из upstream official train, и неизменные 925 official-validation negatives. Selection выполнен deterministic hash-stratification по target position: 4 first и 15 middle. Только этот manifest разрешено использовать для выбора архитектуры, checkpoint, operating threshold и любых иных hyperparameters.

### POSITIVE TEST

POSITIVE TEST содержит все 8 official-test positives плюс 11 навсегда held-out upstream-train positives: всего 19 (2 first, 17 middle). Он используется только после фиксации модели и threshold и не участвует ни в обучении, ни в model selection, ни в threshold selection.

### NEGATIVE FA HOLDOUT

Official farfield test даёт только 1 907 conservatively target-free utterances / 1.397167 h, что при нуле событий соответствует лишь `3/T = 2.147 FA/h`. Это слишком грубо как единственный FA corpus.

Frozen holdout увеличен честным предварительным перераспределением target-free farfield utterances:

- 1 905 official-test negatives, 1.396252 h;
- 4 638 upstream-train negatives, 5.000113 h;
- итого **6 543 utterances, T = 6.396366 h**.

Upstream-train contribution выбран до любой работы с audio/model: целые группы одинакового normalized transcript упорядочены по SHA-256 ключу с seed `miniwakeword-phase1a-v1`, затем группы добавлены до достижения 5 h. После назначения эти IDs перестают быть training data и никогда не входят в TRAIN или CONFUSABLE SET.

Для нуля наблюдаемых false activations приблизительная 95% верхняя граница составляет:

`3 / 6.396366 = 0.469016 FA/hour`.

Это заметно честнее official test alone, но всё ещё недостаточно для production-level claims. Validation negatives не добавляются к final FA corpus, потому что на них выбирается threshold. Для существенно более низких FA/hour понадобится новый независимый 30–50 h deployment-like farfield corpus либо заранее зарезервированная часть полного official farfield после отдельного manifest audit.

Из official test исключены один row с null transcription и два rows, чьи exact normalized transcripts встречаются в validation. Они не объявляются независимыми target-free evidence.

### CONFUSABLE SET

CONFUSABLE SET содержит 53 held-out farfield negatives / 0.061641 h из upstream train:

- все доступные строки с запрошенными lexical variants либо token с Levenshtein distance ≤1 до `алиса` — 6 unique transcript groups;
- небольшую deterministic выборку других assistant/wake-word contexts — 44 unique transcript groups, не более 8 групп на observed token.

После объединения это 50 unique normalized transcripts и 53 utterances. Это **lexical/assistant challenge set**, а не доказанный acoustic-confusable set: edit distance и имя другого ассистента не доказывают акустическое сходство. Набор используется как отдельная post-lock diagnostic evaluation и не участвует в выборе threshold.

## Leakage guarantees

Проверяемые инварианты frozen v2:

1. Между пятью manifests пересекается **0 utterance IDs**.
2. Transcript-disjointness не считается обязательной гарантией recording independence: одинаковый текст может быть произнесён в разных recordings. Тем не менее frozen v2 сохраняет **0 cross-manifest exact normalized transcript overlaps** без уменьшения positive validation/test. Две duplicated positive transcript groups из upstream train оставлены целиком в TRAIN; duplicated official-test positive group оставлен целиком в POSITIVE TEST.
3. Split назначается на уровне исходного utterance до slicing и augmentation.
4. Любые clips/windows/augmentations наследуют split исходного utterance.
5. Никакие TRAIN-derived clips не допускаются в validation, positive test, FA holdout или confusable set. Upstream-train rows, назначенные в validation/test/FA/confusable до обработки, не являются TRAIN data.
6. Model и threshold выбираются только на validation; positive test и FA holdout открываются после фиксации решения.
7. Crowd/MSWC не используются как positives или ordinary negatives primary experiment.

90 negative utterances / 0.084860 h оставлены unassigned: 87 upstream-train rows с cross-split transcript duplicates и 3 official-test rows, исключённые по правилам выше.

## Limitations

- Golos metadata не содержит speaker/session/device IDs. **speaker-disjoint split cannot be verified or constructed from available metadata.** Нулевое пересечение IDs/transcripts не доказывает отсутствие speaker leakage.
- Все Dataset Viewer row references/utterance IDs между manifests различны, поэтому известного source-row overlap нет. Но original recording IDs и full-corpus audio hashes отсутствуют; более сильную recording-disjointness и exact recording duplication нельзя проверить до скачивания audio.
- Real farfield positives всё ещё малы: validation/test содержат по 19 examples. FRR имеет шаг 5.263 п.п. и широкие Wilson CI; даже 0/19 даёт upper 95% bound 16.818%.
- Positive test включает 8 upstream official-test и 11 заранее held-out upstream-train positives. Он независим от TRAIN/VALIDATION на уровне IDs, но speaker independence unverifiable.
- FA holdout 6.396 h различает только сравнительно грубые уровни; zero-event result означает upper bound 0.469 FA/h, а не нулевой истинный rate.
- 24/24 manually reviewed representative samples подтвердили waveform presence, но остальные 269 transcript-positive rows не прослушивались вручную.
- Большинство farfield positives содержит `алиса` в характерном контексте/позиции; context shortcut остаётся риском.

## Что потребуется физически скачать/кэшировать следующим этапом

После review этого дизайна, но до обучения, потребуется:

1. Скачать/cache-ить original 16 kHz mono WAV только для 12 329 IDs из frozen manifests, сохранив mapping `utterance_id → source row/audio file`, duration и checksum.
2. Проверить, что каждый скачанный WAV соответствует metadata duration и находится ровно в одном manifest.
3. Хранить unmodified source audio отдельно от любых будущих derived clips/features.
4. Не скачивать MSWC Russian audio: exact `алиса` там отсутствует (`0 clips`).
5. Не скачивать crowd audio для primary MVP. Crowd можно получить позже только для отдельного `crowd → farfield` experiment.
6. Не выполнять augmentation, forced alignment, log-Mel extraction или model training в рамках этого шага.

Манифесты воспроизводятся metadata-only скриптом [`../scripts/build_phase1a_splits.py`](../scripts/build_phase1a_splits.py). Negative FA/confusable assignment сохраняет seed `miniwakeword-phase1a-v1`; positive redistribution использует отдельный seed `miniwakeword-phase1a-positive-v2`. Изменение seed/правил требует новой версии split, а не тихой перезаписи frozen v2.
