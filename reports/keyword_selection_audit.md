# Phase 2 keyword-selection audit — Golos farfield (superseded)

**STATUS: SUPERSEDED. The `салют` verdict is rejected before training because 98.95% of its occurrences are utterance-initial. The current boundary-resistant decision is in `reports/controlled_keyword_selection.md`.**

The material below is retained as the historical first-pass audit. Its token measurements remain useful; its `салют` recommendation and selection ranks are no longer active.

Исходный target `алиса` не удалён и не переопределён: его Phase 0/1 результаты сохраняются как low-resource case study. Этот аудит не создаёт splits, не открывает audio и не обучает модель.

## Короткий вывод

`салют` найден в **2083 utterances** (2087 exact-token occurrences; 2.300242 h full-utterance audio). Official split coverage по utterances: **1489 TRAIN / 133 VALIDATION / 461 TEST**.

Выбор не является простым argmax частоты: `джой`, `сбер` и `афина` встречаются чаще. `салют` выбран как более чистый компромисс: 2 слога, самостоятельное русское слово, правдоподобная wake-word семантика, 1901 unique normalized transcripts и context diversity 0.9126.

Главное ограничение — **position shortcut**: 98.95% occurrences стоят первыми. Поэтому будущий clean experiment обязан сравнивать их с negatives, где другие assistant-name tokens также находятся в начале; иначе начало utterance может стать ложным shortcut. Это требование к будущему design, а не новый split в этом аудите.

## Scope и источники

Metadata-only inventory: `bond005/sberdevices_golos_100h_farfield` at pinned revision `c93949f7140beef4adc404e7b54841e957f81c54`. Прочитаны только три official JSONL:

| official split | local metadata | utterances | hours | empty tx | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| train | `cache/golos/farfield_train.jsonl` | 9570 | 10.289500 | 0 | `387a165dc2f5f8cff9bf1ec57298abba40dbd1ae22ca0b7c6717fc17dd6e4bae` |
| validation | `cache/golos/farfield_validation.jsonl` | 933 | 1.017432 | 0 | `0d34ac0783daaedebdf354a3878d21795ba1c6a5c61779acf986a4e72b60ab55` |
| test | `cache/golos/farfield_test.jsonl` | 1916 | 1.407984 | 1 | `fcda928b85c98dec3fa3a61c20c6cbfa5554a1e6b3837e999b6c5b256a368740` |

Итого: **12419 utterances**, **12.714916 h**, 11532 non-empty unique normalized transcripts, 11826 unique exact tokens. В `test` есть одна 0.1 s строка `farfield:test:848` с `transcription=null`; она входит в corpus total, но не может входить в token statistics.

`test` здесь означает только metadata-файл official Golos split и используется для оценки наличия будущих examples. Старые custom final/FA/confusable manifests, waveforms и model outputs не открывались.

## Метод

- Normalization: Unicode NFKC → lowercase → Unicode punctuation to spaces → collapse whitespace. Lemmatization не применяется.

- Exact token — полное совпадение одного whitespace token после normalization; формы `карта`, `карты`, `карту` считаются разными.

- `total_occurrences` считает все вхождения; `positive_utterances` считает utterance один раз. Split counts доступны и как occurrences, и как utterances в CSV.

- Position — occurrence-level exclusive `first/middle/last`; однословный transcript относится к `first`, чтобы проценты суммировались до 100%.

- Positive audio hours — сумма metadata duration каждого positive utterance один раз; это длительность полных clips, не длительность самого keyword.

- Context diversity = `unique_normalized_transcripts / positive_utterances`. Дополнительно CSV содержит immediate-neighbor diversity и dominant position/context diagnostics.

- Число слогов — простая орфографическая оценка по количеству русских гласных; это ranking aid, не фонетическая разметка.

- Для всех **11826** normalized exact tokens метрики записаны в `reports/keyword_candidates.csv`. После явного lexical filter остаётся 11168 tokens; редкие tokens сохранены в CSV, но top-20 ранжирован по positive utterances после filter.

### Lexical filter

Rejected: one-character tokens; non-Cyrillic/digit/metadata artifacts; explicit numbers; curated Russian function words, prepositions, conjunctions, particles, pronouns and corpus-functional polite/modal forms; tokens ≤3 characters. Assistant names не отфильтрованы, поскольку они являются валидными pseudo-wake-word candidates.

## Top-20 после lexical filter

`total/train/validation/test` ниже — **exact-token occurrences**. `utt` — число positive utterances; hours суммируют их полную duration.

| token | total | utt | train | validation | test | positive_hours | unique_transcripts | context_diversity | first_pct | middle_pct | last_pct | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| джой | 2635 | 2627 | 1952 | 214 | 469 | 2.7598 | 2405 | 0.915 | 99.0 | 0.6 | 0.3 | Очень частое имя ассистента; 1 слог и 99.01% occurrences в начале. |
| сбер | 2486 | 2480 | 1836 | 179 | 471 | 2.6431 | 2256 | 0.910 | 98.4 | 1.3 | 0.3 | Очень частый бренд-токен; 1 слог/кластер согласных, 98.43% в начале. |
| афина | 2467 | 2463 | 1858 | 177 | 432 | 2.6985 | 2282 | 0.927 | 99.0 | 0.9 | 0.1 | 3 слога, много данных и контекстов; имя собственное, 98.99% в начале. |
| салют | 2087 | 2083 | 1493 | 133 | 461 | 2.3002 | 1901 | 0.913 | 98.9 | 0.9 | 0.2 | 2 слога, самостоятельное слово/инвокация; 98.95% в начале, но фразы разнообразны. |
| включи | 466 | 466 | 386 | 38 | 42 | 0.4582 | 445 | 0.955 | 22.5 | 75.1 | 2.4 | Лучший command-token; 466 utt, 71.24% на index=1, ниже желаемых 500. |
| знаешь | 394 | 394 | 342 | 30 | 22 | 0.4355 | 374 | 0.949 | 0.8 | 5.3 | 93.9 | Сильный template shortcut: 93.91% в конце, контекст «ты \| EOS» = 92.89%. |
| найди | 328 | 328 | 259 | 24 | 45 | 0.3384 | 314 | 0.957 | 18.6 | 80.5 | 0.9 | Разнообразные объекты; 328 utt, 73.17% на index=1, ниже 500. |
| канал | 325 | 312 | 284 | 27 | 14 | 0.3198 | 310 | 0.994 | 4.3 | 86.8 | 8.9 | Контексты разнообразны, но только 14 test utt и тематический TV bias. |
| фильм | 288 | 286 | 245 | 26 | 17 | 0.3326 | 275 | 0.962 | 9.7 | 85.1 | 5.2 | Разные фразы, но односложный токен и movie-domain bias. |
| валюта | 259 | 259 | 215 | 35 | 9 | 0.2774 | 244 | 0.942 | 1.9 | 92.3 | 5.8 | 3 слога; 19.69% immediate-context «какая \| в», заметный шаблон geography/finance. |
| карты | 254 | 251 | 215 | 21 | 18 | 0.2976 | 249 | 0.992 | 1.6 | 51.6 | 46.9 | Падежная форма; banking bias и почти половина occurrences в конце. |
| карту | 247 | 247 | 217 | 21 | 9 | 0.2949 | 238 | 0.964 | 0.4 | 62.3 | 37.2 | Падежная форма; banking/action templates, только 9 test utt. |
| карте | 243 | 243 | 210 | 26 | 7 | 0.2789 | 234 | 0.963 | 0.0 | 47.7 | 52.3 | Падежная форма; 52.26% в конце и только 7 test utt. |
| рублей | 240 | 240 | 202 | 25 | 13 | 0.2926 | 236 | 0.983 | 0.0 | 55.8 | 44.2 | Почти всегда числовой/денежный контекст; высокий shortcut risk. |
| деньги | 233 | 228 | 200 | 17 | 16 | 0.2459 | 220 | 0.965 | 1.7 | 79.8 | 18.5 | 2 слога, но узкий financial domain и только 16 validation / 16 test utt. |
| хочу | 209 | 208 | 184 | 17 | 8 | 0.2484 | 202 | 0.971 | 8.6 | 90.4 | 1.0 | Частая conversational frame; 54.07% на index=1, семантически слабый pseudo-wake-word. |
| набери | 204 | 204 | 5 | 2 | 197 | 0.1382 | 202 | 0.990 | 0.5 | 99.5 | 0.0 | Непригоден: 5/2/197 train/validation/test utt и 99.51% на index=1. |
| виды | 198 | 197 | 167 | 14 | 17 | 0.2254 | 189 | 0.959 | 0.0 | 96.5 | 3.5 | 84.34% occurrences на index=2; question-template shortcut. |
| переведи | 195 | 195 | 159 | 24 | 12 | 0.2280 | 191 | 0.979 | 17.4 | 82.6 | 0.0 | 4 слога и хорошие контексты, но 195 utt и financial-transfer bias. |
| день | 169 | 168 | 149 | 16 | 4 | 0.2193 | 163 | 0.970 | 0.6 | 85.8 | 13.6 | Односложное общеупотребительное слово; мало test (4) и высокий confusable risk. |

## Обязательная проверка заданных слов

| token | occurrences | utterances | TRAIN / VAL / TEST utt | hours | median s | diversity | first / middle / last % | assessment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| привет | 39 | 39 | 33 / 3 / 3 | 0.0454 | 4.029 | 1.000 | 41.0 / 59.0 / 0.0 | Присутствует, но 39 utt (33/3/3) статистически недостаточно. |
| включи | 466 | 466 | 386 / 38 / 42 | 0.4582 | 3.135 | 0.955 | 22.5 / 75.1 / 2.4 | Присутствует; лучший обычный command-token, но 466 utt чуть ниже preferred ≥500. |
| поставь | 121 | 121 | 111 / 3 / 7 | 0.1256 | 3.528 | 0.967 | 9.9 / 87.6 / 2.5 | Присутствует, но 121 utt и только 3 validation / 7 test. |

Итого: все три слова реально присутствуют. `включи` — единственный из них, близкий к preferred scale; `привет` и `поставь` не дают устойчивых validation/test размеров.

## TOP-5 и trade-offs

| rank | token | total utt | expected TRAIN | VAL | TEST | syllables | pseudo-wake-word | position/template risk | clean KWS suitability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | салют | 2083 | 1489 | 133 | 461 | 2 | Очень высокая: это самостоятельное русское слово и фактическая инвокация ассистента. | Высокий positional risk: 98.95% occurrences в начале; exact-context concentration низкая. | Высокая при position-matched negatives: 2 слога, много positives во всех official splits. |
| 2 | афина | 2463 | 1854 | 177 | 432 | 3 | Высокая: трёхсложное имя хорошо работает как wake phrase. | Высокий positional risk: 98.99% в начале; дополнительный caveat — имя собственное. | Высокая акустически и статистически, но менее нейтральный русский lexical target. |
| 3 | включи | 466 | 386 | 38 | 42 | 2 | Средняя: естественная команда, а не имя; подходит как pseudo-keyword. | Средне-высокий: 71.24% на index=1 и 95.49% first-or-after-assistant. | Хорошая, но 386 TRAIN и всего 466 total utt — немного ниже целевого масштаба. |
| 4 | найди | 328 | 259 | 24 | 45 | 2 | Средняя: отчётливый двухсложный command-token. | Средне-высокий: 73.17% на index=1; объекты фраз разнообразны. | Приемлемая как secondary control, но 259 TRAIN заметно слабее primary candidates. |
| 5 | джой | 2627 | 1944 | 214 | 469 | 1 | Высокая семантически: имя ассистента, но всего один слог. | Высокий positional risk: 99.01% в начале; короткая форма повышает acoustic-confusable risk. | Статистически сильная, акустически менее чистая, чем 2–3-сложные варианты. |

### Почему финально `салют`

1. Масштаб достаточен для controlled experiment: 1489 expected official TRAIN positives и не маленькие 133 / 461 validation/test pools.

2. Два слога и самостоятельная lexical form лучше соответствуют компактному keyword, чем односложные `джой`/`сбер`; при этом это не просто самое частое слово.

3. Phrase diversity высокая: 1901 unique transcripts из 2083 positive utterances (ratio 0.9126). Самый частый exact transcript — `салют` — встречается лишь 11 раз (0.53%); самый частый immediate context — 4.55%.

4. Semantics естественна для wake word: `салют` — обычное русское слово и одновременно invocation-style token. `афина` статистически сильнее, но это имя собственное; `включи` разнообразнее по позиции, но имеет только 466 positives.

### Обязательный control для будущей проверки

Почти все `салют` стоят в начале, поэтому clean KWS claim возможен только если ordinary negatives сохраняют тот же farfield domain и включают много utterances, начинающихся с `джой`, `сбер`, `афина` и других invocation tokens. Иначе модель может использовать utterance-boundary/template cues. Этот аудит не создаёт такие splits и не фиксирует threshold.

## Ограничения

- Это transcript/metadata audit, а не human audio verification для нового target; физическое произношение `салют` в waveform здесь не проверялось.

- Positive hours — full-utterance duration, а не isolated keyword duration.

- Exact transcript diversity может переоценивать structural diversity, если один prompt template меняет только entity. Поэтому дополнительно проверены position и immediate-neighbor concentration, но полного template parser нет.

- Official splits заметно различаются по некоторым intents (`набери`: 5/2/197 utterances); наличие большого total не гарантирует usable TRAIN/VALIDATION coverage.

- В доступном metadata нет надёжных speaker/session IDs, поэтому speaker/session diversity и disjointness этим аудитом не установлены.

- Morphological variants не объединялись; решение относится только к exact normalized token `салют`.

## Статус после аудита

**Primary controlled KWS keyword: `салют`.**

**Low-resource case study remains: `алиса`.**

Новые dataset splits, augmentation, frontend, feature extraction и model training не выполнялись.
