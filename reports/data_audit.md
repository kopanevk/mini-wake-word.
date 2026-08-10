# GO WITH LIMITATIONS

Phase 0 завершён с verdict **GO WITH LIMITATIONS**. Текстовый audit нашёл достаточно материала для маленького farfield prototype, а ручное прослушивание подтвердило физическое наличие exact target «алиса» во всех 24/24 representative WAV. Это снимает исходный spot-check blocker, но не устраняет ограничения по speaker/session metadata, малому числу positives и FA/hour resolution.

Дата audit: 2026-08-10. Модели не обучались, log-Mel/forced alignment/KWS не реализовывались, большие Golos/MSWC audio archives не скачивались.

## Короткий итог

- Проаудировано 31 199 HF utterances: 12 419 farfield и 18 780 crowd.
- Найдено 293 utterances / 293 exact occurrences `алиса`: 103 farfield и 190 crowd. Multiple occurrences: 0.
- Positive audio: 1 585.681 s = **0.440467 h** (26.428 min), вычислено из RIFF `fmt`/`data` headers для каждой строки.
- Manual waveform review: **PRESENT 24/24**, `ABSENT 0`, `UNCERTAIN 0`, `TRUNCATED 0`; во всех samples «алиса» слышно отчётливо.
- В farfield train есть 87 transcript-positive utterances и 10.179 h conservatively verified target-free negatives из того же recording domain. Это позволяет условный small-KWS baseline, но не production-grade detector.
- В MSWC Russian (`ru`) exact keyword `алиса` отсутствует: 0 clips. Russian audio скачивать не нужно.
- Golos не даёт speaker/session/device IDs. **speaker-disjoint split cannot be verified/constructed from available metadata.**
- Доступный farfield official test содержит лишь 1.397 h conservatively verified negatives: при 0 FA это означает приблизительный 95% upper bound **2.147 FA/hour**, а не «0 FA/hour».

## Источники и remote-first доступ

| Источник | Что реально проверено | Что скачано |
|---|---|---|
| [HF farfield](https://huggingface.co/datasets/bond005/sberdevices_golos_100h_farfield), revision `c93949f7140beef4adc404e7b54841e957f81c54` | config `default`; train/validation/test; schema; все transcripts; WAV headers | Dataset Viewer JSON rows, 512-byte ranges для durations, 12 spot-check WAV |
| [HF crowd](https://huggingface.co/datasets/bond005/sberdevices_golos_10h_crowd), revision `e634b6b810e4d30c81b4c6d8262379fe8b9f708c` | config `default`; train/validation/test; schema; все transcripts; WAV headers | Dataset Viewer JSON rows, 512-byte ranges для durations, 12 spot-check WAV |
| [OpenSLR SLR114](https://www.openslr.org/114/) | опубликованный full-corpus inventory и способ доставки manifests | ничего |
| [MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/) | `metadata.json.gz` и Russian split metadata | metadata 107 754 307 bytes + `ru` splits 26 170 935 bytes; **audio не скачано** |
| [RIRS_NOISES](https://www.openslr.org/28/) | доступность/назначение, 1.3 GB, 16 kHz/16-bit | не скачано |
| [MUSAN](https://www.openslr.org/17/) | доступность/назначение, 11 GB | не скачано |

MSWC metadata SHA-256: `9aeed163514f5a6bfbf2b5c88187be6a8c82af025bafa48af2a4ef30fdf52a1b`. Russian split archive SHA-256 записан в `data_audit_summary.json`.

Официальный full Golos существует: crowd train 979 796 utterances / 1 095 h, farfield train 124 003 / 132.4 h, crowd test 9 994 / 11.2 h, farfield test 1 916 / 1.4 h. Но OpenSLR не публикует лёгкий отдельный manifest: README указывает, что все train manifests лежат внутри `train_crowd9.tar` размером 8.08 GB. Поэтому full train transcripts не считались. Архив `golos_opus.tar.gz` (18 GB) и WAV archives не скачивались.

Важно: имя HF-набора содержит `100h_farfield`, но фактический train — 9 570 rows / 10.2895 h; это согласуется с таблицей на его dataset card (10.3 h), но не с narrative про «100-hour subset». В расчётах используется только фактический объём.

## Dataset inventory

Для всех шести групп schema одинакова: `audio: Audio(sampling_rate=16000, mono)` и `transcription: string`. Все 31 199 WAV headers фактически имеют PCM format 1, mono, 16 kHz, 16 bit, `data` offset 78. Duration не является отдельным metadata field; audit вычислил её точно как `data_bytes / byte_rate`, прочитав header range. Original file ID/path, speaker, session, device, microphone, recording/channel ID и alignment timestamps отсутствуют.

| Domain | Split | Rows | Audio h | Null transcript | 3 metadata rows (`id — duration — transcription`) |
|---|---|---:|---:|---:|---|
| farfield | train | 9 570 | 10.289500 | 0 | `farfield:train:0` — 3.931 s — джой источники истории турции<br>`farfield:train:1` — 5.376 s — сбер когда начался московская паника тысяча девятьсот сорок первого года<br>`farfield:train:2` — 2.926 s — сколько денег осталось на сбербанке |
| farfield | validation | 933 | 1.017432 | 0 | `farfield:validation:0` — 3.394 s — афина почему не списывают остаток по кредиту три тысячи<br>`farfield:validation:1` — 2.844 s — сбер облачность вечером<br>`farfield:validation:2` — 2.516 s — вруби канал матч арена |
| farfield | test | 1 916 | 1.407984 | 1 | `farfield:test:0` — 4.446 s — салют сколько предприятий являются клиентами сбера<br>`farfield:test:1` — 1.299 s — джой надоел<br>`farfield:test:2` — 2.558 s — салют скажи время московское и местное |
| crowd | train | 7 993 | 8.950606 | 0 | `crowd:train:0` — 5.160 s — шестнадцатая часть сезона пять сериала лемони сникет тридцать три несчастья<br>`crowd:train:1` — 1.820 s — три ангела на смотрешке<br>`crowd:train:2` — 4.640 s — цветущая парочка цветущие влюбленные восьмой сезон |
| crowd | validation | 793 | 0.902503 | 0 | `crowd:validation:0` — 3.645 s — можешь включить сериал теория большого взрыва<br>`crowd:validation:1` — 3.483 s — секретная миссия санты показывай<br>`crowd:validation:2` — 2.252 s — салют макс пояснит |
| crowd | test | 9 994 | 11.200332 | 98 | `crowd:test:0` — 4.000 s — шестьдесят тысяч тенге сколько будет стоить<br>`crowd:test:1` — 3.430 s — покажи мне на смотрешке телеканал синергия тв<br>`crowd:test:2` — 3.060 s — заказать яблоки зеленые |

Полные inventory rows и стабильные Dataset Viewer references: [`golos_inventory.csv`](golos_inventory.csv).

## Нормализация и правило positive

Воспроизводимое правило в `scripts/data_audit.py`:

1. Unicode NFKC.
2. Lowercase.
3. Каждый Unicode punctuation code point (`P*`) заменяется separator.
4. Whitespace схлопывается.
5. Tokenization по whitespace.

Positive — только token, строго равный `алиса`. Stemming и lemmatization не применялись; `алисе`, `алису`, `алисы`, `алисой`, `алисою`, `лиса` не стали positives.

## Exact «алиса» audit

Position — позиция первого exact occurrence; отдельные first/middle/last flags считались по всем occurrences. Все positives содержат ровно одно occurrence, поэтому counts не перекрываются.

| Domain | Split | Total | Exact-positive utt | Occurrences | Share | First | Middle | Last | Multiple | Positive h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| farfield | train | 9 570 | 87 | 87 | 0.9091% | 19 | 67 | 1 | 0 | 0.110093 |
| farfield | validation | 933 | 8 | 8 | 0.8574% | 3 | 5 | 0 | 0 | 0.010411 |
| farfield | test | 1 916 | 8 | 8 | 0.4175% | 0 | 8 | 0 | 0 | 0.010789 |
| crowd | train | 7 993 | 84 | 84 | 1.0509% | 65 | 17 | 2 | 0 | 0.127014 |
| crowd | validation | 793 | 5 | 5 | 0.6305% | 5 | 0 | 0 | 0 | 0.010611 |
| crowd | test | 9 994 | 101 | 101 | 1.0106% | 77 | 24 | 0 | 0 | 0.171549 |
| **Total** | | **31 199** | **293** | **293** | **0.9391%** | **169** | **121** | **3** | **0** | **0.440467** |

### Positive duration distributions

| Domain | Split | Mean s | Median s | p5 | p25 | p75 | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| farfield | train | 4.556 | 4.097 | 2.967 | 3.412 | 5.332 | 7.460 |
| farfield | validation | 4.685 | 4.719 | 2.739 | 3.102 | 5.312 | 7.476 |
| farfield | test | 4.855 | 4.375 | 3.149 | 3.757 | 5.890 | 7.179 |
| crowd | train | 5.443 | 4.910 | 2.923 | 3.729 | 6.145 | 8.378 |
| crowd | validation | 7.640 | 8.100 | 5.148 | 7.100 | 8.620 | 9.500 |
| crowd | test | 6.115 | 6.100 | 3.320 | 4.540 | 6.980 | 9.400 |
| **All** | | **5.412** | **5.062** | **2.943** | **3.740** | **6.524** | **8.958** |

Все 293 rows находятся в [`golos_alisa_positive.csv`](golos_alisa_positive.csv).

![Exact alisa counts](figures/01_alisa_counts_by_domain_split.svg)

![Duration ECDF](figures/02_duration_distributions.svg)

![Target positions](figures/03_target_position_distribution.svg)

## Critical audio spot-check

Подготовлено 24 WAV (3.9 MB): оба domain, все splits, first/middle/last, durations 2.114–14.180 s, разные surrounding phrases. Все 24 SHA-256 уникальны. Список и итог: [`audio_spotcheck.md`](audio_spotcheck.md); исходная машинная таблица отбора: [`alisa_audio_spotcheck.csv`](alisa_audio_spotcheck.csv); новый фактический результат ручной проверки: [`alisa_audio_manual_review.csv`](alisa_audio_manual_review.csv).

Человек прослушал все 24 файла: **24/24 PRESENT**. Случаев `ABSENT`, `UNCERTAIN` или `TRUNCATED` не обнаружено. Во всех representative samples exact target «алиса» физически присутствует в waveform и слышен отчётливо; этот вывод не получен автоматически из transcript.

**Может ли такая annotation/segmentation error существовать в непрослушанной части корпуса? Да, полностью исключить это нельзя.** Но в representative проверке риск не реализовался: 24/24 waveform содержат target, включая разные domains, splits, позиции и длительности. Spot-check подтверждает пригодность target, но не эквивалентен прослушиванию всех 293 positives.

## Другие формы и lexical/spelling candidates

Фактические occurrence totals во всех Golos HF rows:

| Token | Count | Статус |
|---|---:|---|
| алисе | 3 | negative form |
| алису | 1 | negative form |
| алисы | 0 | absent |
| алисой | 0 | absent |
| алисою | 0 | absent |
| лиса | 0 | absent |
| лариса | 5 | lexical candidate |
| анфиса | 0 | absent |
| алексей | 22 | lexical candidate |

Другие реально найденные spelling candidates: `алис` 4, `алина` 2, `алекса` 3, `алена` 8, `галина` 11, `альфа` 21, среди прочих. Другие assistant/name tokens: `джой` 3 191, `афина` 3 109, `сбер` 3 062, `салют` 2 643, `сири` 32, `гугл` 17, `маруся` 3, `алекса` 3.

Levenshtein distance используется только как **lexical/spelling heuristic**. Ни одно слово не объявляется acoustic confusable без анализа аудио. Полная таблица с domain/split/examples/reason: [`golos_hard_negative_candidates.csv`](golos_hard_negative_candidates.csv).

![Lexical candidates](figures/04_lexical_hard_negative_counts.svg)

## Negative data и FA/hour feasibility

99 rows имеют null transcript (98 crowd/test, 1 farfield/test). Формально exact token там отсутствует, но такие waveform нельзя честно объявить target-free. Поэтому `negative_utterances_rule` следует literal rule, а FA/hour расчёт использует более консервативные `usable_text_verified_negatives`, исключая null.

| Domain | Split | Rule negatives | Null excluded | Usable negatives | Negative h | Mean s | Median s | p5 | p95 | 3/T FA/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| farfield | train | 9 483 | 0 | 9 483 | 10.179 | 3.864 | 3.495 | 2.245 | 6.689 | 0.295 |
| farfield | validation | 925 | 0 | 925 | 1.007 | 3.919 | 3.554 | 2.223 | 6.972 | 2.979 |
| farfield | test | 1 908 | 1 | 1 907 | 1.397 | 2.638 | 2.354 | 1.259 | 4.948 | 2.147 |
| crowd | train | 7 909 | 0 | 7 909 | 8.824 | 4.016 | 3.668 | 1.834 | 7.308 | 0.340 |
| crowd | validation | 788 | 0 | 788 | 0.892 | 4.075 | 3.718 | 1.954 | 7.532 | 3.364 |
| crowd | test | 9 893 | 98 | 9 795 | 10.942 | 4.022 | 3.660 | 1.904 | 7.262 | 0.274 |

- ≥10 h target-free audio: да — farfield train 10.179 h и crowd test 10.942 h.
- Все audited farfield splits вместе: 12.584 h, capacity `3/T = 0.238 FA/h`; но train/validation нельзя потом повторно считать independent final evaluation.
- Все audited crowd splits: 20.658 h, capacity `3/T = 0.145 FA/h`; то же ограничение.
- 30–50 h внутри одного audited HF domain сейчас нет. Published full farfield train имеет 132.4 h и потенциально решает это после отдельного full-manifest audit/download.
- Primary farfield official test различает лишь грубый уровень: даже при 0 events upper bound ≈2.147 FA/h.

![FA hour resolution](figures/05_negative_hours_and_fa_resolution.svg)

## Duplicates и leakage

### Same transcript

| Domain/split | Duplicate transcript groups | Utterances in groups | Extra rows beyond first |
|---|---:|---:|---:|
| farfield/train | 259 | 560 | 301 |
| farfield/validation | 5 | 10 | 5 |
| farfield/test | 266 | 778 | 512 |
| crowd/train | 128 | 321 | 193 |
| crowd/validation | 1 | 2 | 1 |
| crowd/test | 155 | 415 | 260 |

Cross-split normalized transcript overlap: farfield 67 groups / 160 utterances; crowd 264 groups / 822 utterances. Examples include short commands such as `сбер`, `выключи`, `подключи`. Среди positives есть 3 repeated transcript groups (6 utterances) внутри farfield splits и 1 group (2 utterances) внутри crowd; **ни одного exact positive transcript group между splits**.

Одинаковая фраза не считается доказательством same recording: её могли произнести разные люди. Все 31 199 synthetic utterance IDs и Dataset Viewer row references уникальны.

### Same recording

Full-corpus audio hashes и original recording IDs недоступны; exact recording duplication не доказана и не опровергнута. У 24 downloaded spot-check WAV hashes уникальны, но это не экстраполируется на весь корпус. Полный список transcript overlaps: [`golos_transcript_duplicates.csv`](golos_transcript_duplicates.csv).

### Speaker/session leakage

Golos schema не содержит speaker/session/device identifiers. **speaker-disjoint split cannot be verified/constructed from available metadata.** Будущий обязательный инвариант: один исходный utterance после slicing/augmentation никогда не должен попадать в разные splits.

## Domain shortcut risk

A. Positives и negatives внутри Golos farfield получить можно: 103 vs 12 315 conservatively known target-free rows; train — 87 vs 9 483.

B. В audited crowd есть 190 transcript positives, но лишь 84 train и 5 validation. Для toy baseline возможно, для устойчивой модели и надёжной оценки мало.

C. `crowd train → farfield test` возможен как secondary domain-transfer stress test; не как primary claim. Farfield test содержит лишь 8 positives.

D. Если сделать `MSWC positives + Golos negatives` или `crowd positives + farfield negatives`, source/domain почти определяет class. Такая primary схема методологически непригодна.

E. Primary experiment без смешивания source с target возможен: farfield positives и negatives из одного HF source/domain. Останутся transcript-context и position shortcuts: в farfield 80/103 positives имеют `алиса` в middle, часто после другого assistant token.

## MSWC Russian metadata audit

Реальный language identifier: `ru`, language `Russian`. Metadata содержит 15 900 keywords; Russian splits содержат 484 363 valid rows. Exact `алиса`, `алисе`, `алису`, `алисы`, `алисой`, `алисою`, `лиса`, `анфиса` отсутствуют. `лариса`: 5 clips (train/dev/test 3/1/1); `алексей`: 43 (33/5/5).

Реальные keywords с Levenshtein distance ≤2 включают `алена` 6, `алеша` 6, `алжира` 110, `али` 6, `галина` 6, `лариса` 5, `леса` 5, `лига` 20, `лиза` 11, `лист` 6, `листа` 5, `лисы` 6, `лица` 40, `улица` 11, `халифа` 5. Это spelling candidates, не доказанные acoustic confusables.

MSWC split metadata содержит speaker IDs, но predefined split speaker sets сильно пересекаются (dev/test 811, dev/train 778, test/train 786 speaker IDs). Для Golos это ничего не исправляет, а target всё равно отсутствует.

**DOWNLOAD MSWC RUSSIAN AUDIO: NO.** Причина: `алиса` = 0 clips; MSWC не даёт нужных positives, а смешивание его source с Golos negatives создаст domain shortcut. Подробности: [`mswc_ru_keyword_audit.csv`](mswc_ru_keyword_audit.csv).

## Fallback keyword

Fallback keyword не требуется. Найдены 293 exact transcript positives, а 24/24 representative waveform подтвердили физическое наличие target. Target **«алиса» сохраняется**.

## Frozen Phase 1A dataset design

Полная спецификация и rationale: [`dataset_design.md`](dataset_design.md). Реальные IDs записаны в [`../data/splits/`](../data/splits/) до любого slicing/augmentation:

| Part | Positives | Negatives | Hours |
|---|---:|---:|---:|
| TRAIN | 65 | 4 705 | 5.114483 |
| VALIDATION | 19 | 925 | 1.031362 |
| POSITIVE TEST | 19 | 0 | 0.026205 |
| NEGATIVE FA HOLDOUT | 0 | 6 543 | 6.396366 |
| CONFUSABLE SET | 0 | 53 | 0.061641 |

Primary design полностью farfield. Все 103 positives перераспределены 65/19/19: final positive test сохраняет все 8 official-test positives и добавляет 11 permanently held-out upstream-train rows; validation получает другие 19 upstream-train positives. При `N=19` шаг FRR равен 5.263 п.п., но Wilson CI всё ещё широки: даже 0/19 даёт upper 95% bound 16.818%.

FA holdout не изменён: 1 905 eligible official-test negatives (1.396252 h) и заранее зарезервированные 4 638 upstream-train negatives (5.000113 h), которые больше не являются training data. Для `T = 6.396366 h` zero-event 95% upper bound равен **0.469016 FA/h**. TRAIN сохраняет 4 705 ordinary negatives / 5.033736 h, поэтому FA reserve не забирает весь negative training pool.

Threshold/model выбираются только на VALIDATION. POSITIVE TEST, NEGATIVE FA HOLDOUT и CONFUSABLE SET используются только после фиксации решения. Между manifests 0 общих utterance IDs. Transcript-disjointness не является обязательным proxy для recording independence, но в текущем frozen v2 также получилось 0 cross-manifest exact normalized transcript overlaps без уменьшения positive evaluation sets. Crowd → farfield остаётся optional experiment; MSWC Russian audio не нужен.

## Ограничения, обязательные для README

1. Representative waveform presence подтверждено 24/24, но остальные 269 transcript-positive utterances вручную не прослушивались.
2. Labels utterance-level, без target timestamps; possible clipping/omission в непрослушанной части полностью не исключён.
3. Нет speaker/session/device IDs; speaker-disjointness и speaker leakage не проверяемы.
4. Full official 132.4 h farfield train не проаудирован; HF-набор фактически около 12.7 h total, несмотря на имя `100h`.
5. Farfield train имеет 87 positives, validation/test по 8: uncertainty miss-rate очень высокая.
6. 99 null transcripts исключены из conservative negatives.
7. Transcript duplicates есть внутри и между splits; recording duplicates не проверены full hashes.
8. Target position/context skew: многие farfield positives идут после другого assistant token.
9. Exact morphological rule исключает другие формы; edit distance не означает acoustic similarity.
10. FA/hour resolution limited: frozen 6.396 h holdout → `3/T = 0.469 FA/h`; official test alone был бы лишь 2.147 FA/h.
11. Source/domain must not determine class; MSWC positives + Golos negatives запрещены как primary design.
12. Synthetic/augmented data только train; один source utterance никогда не пересекает splits.

## Ответы на 20 финальных вопросов

1. Exact `алиса`: **293 utterances и 293 occurrences**.
2. Farfield: **103** (train 87, validation 8, test 8). Crowd: **190** (train 84, validation 5, test 101).
3. Positive audio: **0.440467 h** total; farfield 0.131293 h, crowd 0.309174 h.
4. Физическое присутствие в waveform: **да для 24/24 representative samples**; `ABSENT/UNCERTAIN/TRUNCATED = 0`.
5. Подготовлены и вручную проверены **24 WAV; все PRESENT**.
6. Для маленького neural KWS: **достаточно для sanity prototype с ограничениями; недостаточно для robust/production claim**.
7. Positives и negatives из одного domain: **да, farfield** (также crowd, но train positives мало).
8. Conservatively known negative audio: farfield **12.584 h**, crowd **20.658 h**; independent official tests — 1.397 h и 10.942 h соответственно.
9. Frozen Phase 1A farfield FA holdout: **6.396366 h, 6 543 utterances, `3/T = 0.469016 FA/h`**. Это независимые от TRAIN IDs; official test alone давал бы 2.147 FA/h.
10. Golos speaker/session metadata: **нет**.
11. Leakage risks: transcript duplicates внутри/между splits, unknown speaker overlap, unverified recording duplicates, target-context/position shortcuts, source/domain shortcut при смешивании.
12. Полезные confusable examples: lexical candidates есть (`алисе`, `алису`, `алис`, `алина`, `лариса`, `алексей` и др.); acoustic confusability не доказана.
13. `алиса` в MSWC Russian: **нет, 0 clips**.
14. MSWC Russian audio скачивать: **NO**.
15. Synthetic positives: **вероятно нужны только как train supplement; для первого sanity baseline не строго обязательны**.
16. Crowd → farfield: **да, как secondary stress test, не primary evaluation**.
17. Target `алиса` сохранить: **да**.
18. MVP design: frozen same-domain farfield manifests **65/19/19 positives**; 4 705 train negatives; неизменный 6 543-row FA holdout; отдельный 53-row confusable diagnostic.
19. README limitations: metadata gaps, отсутствие speaker/recording-disjoint guarantee, всего 19 positives в validation/test и широкие FRR CI, неполная waveform verification, FA resolution и context/domain shortcuts.
20. Final recommendation: review frozen [`dataset_design.md`](dataset_design.md), затем отдельно скачать/cache-ить original farfield audio только для назначенных IDs. MSWC Russian audio и crowd audio для primary MVP не нужны. Для более сильного FA claim позже нужен независимый 30–50 h farfield corpus. Обучение в Phase 0 не начиналось.

## Reproducibility

Основной audit script: [`../scripts/data_audit.py`](../scripts/data_audit.py). Frozen Phase 1A manifests воспроизводит metadata-only [`../scripts/build_phase1a_splits.py`](../scripts/build_phase1a_splits.py). Remote caches исключены через `.gitignore`; 24 spot-check WAV сохранены отдельно в `artifacts/audio_spotcheck/`, а фактический manual result — в [`alisa_audio_manual_review.csv`](alisa_audio_manual_review.csv).

Основные машинные результаты: [`data_audit_summary.json`](data_audit_summary.json), [`golos_target_metrics.csv`](golos_target_metrics.csv), [`golos_negative_metrics.csv`](golos_negative_metrics.csv), [`golos_fa_hour_resolution.csv`](golos_fa_hour_resolution.csv).
