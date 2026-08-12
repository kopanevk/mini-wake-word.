# Controlled KWS target re-selection — boundary-resistant audit

**CURRENT VERDICT: prefer exact token `канал` for the next controlled KWS design.**

The previous `салют` choice is rejected before training. Its 98.95% `first` rate makes utterance-boundary position a dominant shortcut; assistant-name semantics are not treated as a benefit. No model was trained and no new dataset split was created in this audit.

## Scope and source

This is a read-only re-ranking of the existing `reports/keyword_candidates.csv` (11,826 token rows, SHA-256 `e31ece13efb17c0f8360e1b8517437aa8ca89e4d18cdd72edbf93ff99abccb6c`). No raw metadata, waveform, existing final holdout, or model output was opened.

The CSV's old `selected_primary`, `top5_rank`, `top20_rank`, `selection_tier`, and free-text `notes` columns encode the superseded `салют` decision and are ignored here. Only measured token statistics and the existing lexical `filter_status` are used.

In all tables, `total positives`, `train`, `validation`, and `test` are **positive utterance counts**, not raw token-occurrence counts. Ranking is exactly: descending `middle_pct`, then descending positive utterances, then descending `context_diversity`.

## Exact requested filter

Applied jointly:

- positive utterances ≥300;
- existing lexical status `eligible` (content token, not a known function/garbage token);
- 2–4 orthographic syllables;
- context diversity ≥0.7;
- first ≤60%;
- middle ≥25%.

Only **3 candidates** pass:

| token | total positives | train | validation | test | first_pct | middle_pct | last_pct | context_diversity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| канал | 312 | 273 | 25 | 14 | 4.31% | 86.77% | 8.92% | 0.9936 |
| найди | 328 | 259 | 24 | 45 | 18.60% | 80.49% | 0.91% | 0.9573 |
| включи | 466 | 386 | 38 | 42 | 22.53% | 75.11% | 2.36% | 0.9549 |

The requested stricter gate (positives ≥500, first ≤50%, middle ≥35%) has **0 candidates**, so it is not adopted. In particular, the high-frequency assistant names do not rescue the result: `салют` has first/middle = 98.95%/0.86%, `афина` 98.99%/0.89%, and `джой` is additionally one syllable with 99.01% first.

## TOP-20 with an explicit near-miss layer

A literal TOP-20 cannot be produced from a three-row hard-filter result. To provide the requested comparison without silently changing the anti-shortcut criteria, all lexical, syllable, diversity, first, and middle constraints remain fixed, and **only** the positive-count floor is lowered to the highest integer that supplies at least 20 candidates: **134 utterances**. A dagger marks the three rows that also pass the original ≥300 requirement.

| token | total positives | train | validation | test | first_pct | middle_pct | last_pct | context_diversity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| набери | 204 | 5 | 2 | 197 | 0.49% | 99.51% | 0.00% | 0.9902 |
| виды | 197 | 167 | 14 | 16 | 0.00% | 96.46% | 3.54% | 0.9594 |
| узнать | 145 | 125 | 13 | 7 | 2.07% | 95.17% | 2.76% | 0.9724 |
| валюта | 259 | 215 | 35 | 9 | 1.93% | 92.28% | 5.79% | 0.9421 |
| хочу | 208 | 183 | 17 | 8 | 8.61% | 90.43% | 0.96% | 0.9712 |
| здравствуйте | 150 | 129 | 12 | 9 | 10.00% | 90.00% | 0.00% | 0.9600 |
| баланс | 165 | 149 | 10 | 6 | 5.45% | 87.88% | 6.67% | 0.9758 |
| канал† | 312 | 273 | 25 | 14 | 4.31% | 86.77% | 8.92% | 0.9936 |
| переведи | 195 | 159 | 24 | 12 | 17.44% | 82.56% | 0.00% | 0.9795 |
| найди† | 328 | 259 | 24 | 45 | 18.60% | 80.49% | 0.91% | 0.9573 |
| деньги | 228 | 196 | 16 | 16 | 1.72% | 79.83% | 18.45% | 0.9649 |
| музыку | 141 | 131 | 7 | 3 | 1.42% | 78.72% | 19.86% | 0.9504 |
| включи† | 466 | 386 | 38 | 42 | 22.53% | 75.11% | 2.36% | 0.9549 |
| денег | 134 | 119 | 10 | 5 | 0.00% | 74.81% | 25.19% | 0.9627 |
| банкомат | 160 | 142 | 14 | 4 | 2.48% | 67.70% | 29.81% | 0.9438 |
| карту | 247 | 217 | 21 | 9 | 0.40% | 62.35% | 37.25% | 0.9636 |
| рублей | 240 | 202 | 25 | 13 | 0.00% | 55.83% | 44.17% | 0.9833 |
| карты | 251 | 213 | 20 | 18 | 1.57% | 51.57% | 46.85% | 0.9920 |
| карте | 243 | 210 | 26 | 7 | 0.00% | 47.74% | 52.26% | 0.9630 |
| спасибо | 134 | 116 | 11 | 7 | 3.73% | 36.57% | 59.70% | 0.9478 |

The raw ordering is intentionally not a recommendation by itself. Examples: `набери` is unusably split 5/2/197 despite 99.51% middle; `виды` follows `какие` in 99.49% of occurrences; `здравствуйте` is first or immediately after an assistant token in 100%; `карте`, `карты`, `рублей`, and `спасибо` have strong end-boundary exposure.

## Potential phonetic confusables for the ranked TOP-10

This is a metadata-only screen. Candidate alternatives were found among all other Cyrillic exact tokens using coarse Russian grapheme-to-phonetic grouping plus normalized edit distance, then manually pruned for obvious algorithmic noise. Counts in parentheses are utterances containing the alternative token anywhere in the corpus.

Because the aggregate CSV has no target/co-occurrence matrix, these are **potential negative-token confusables**, not certified negative utterances. A future split builder would have to exclude any utterance that also contains the exact target.

| token | similar non-target tokens present in CSV | assessment |
| --- | --- | --- |
| набери | `убери` (4), `напиши` (11) | Some command-form confusables, but sparse. Much larger problem: only 5/2 TRAIN/VALIDATION positives. |
| виды | `видны` (1), `воды` (2), `визы` (1), `виде` (5), `виду` (4), `вида` (2), `выйди` (25) | Moderate phonetic/morphological family; `выйди` is a useful hard negative. Template shortcut dominates. |
| узнать | `узнай` (18), `узнал` (3), `узнают` (1), `знать` (16), `уснуть` (2) | Moderate-to-high family overlap; exact-form KWS would need these as hard negatives. |
| валюта | `валюту` (61), `валюты` (29), `валютой` (57), `валют` (14), `валюте` (1) | High morphological-confusable supply. Helpful for a hard test, but exact-token discrimination is materially harder. |
| хочу | `ходу` (3), `году` (39), `кому` (7), `ночью` (4), `хочешь` (10), `хочет` (2) | Moderate; several frequent vowel/consonant-near alternatives. The word is also weak as a standalone pseudo-keyword. |
| здравствуйте | `здравствуй` (6), truncated/metadata form `дравствуйте` (1) | Low count of close alternatives; long word is acoustically distinct, but almost entirely boundary-adjacent. |
| баланс | `балансе` (9), `баланса` (4), `балансом` (2), `балансу` (1), `пасьянс` (1) | Low-to-moderate; mostly inflectional variants. Evaluation pools are only 10/6 VAL/TEST. |
| канал | `каналы` (71), `канала` (5), `кэнал` (1), `сказал` (4) | Meaningful but manageable hard-negative family; `каналы` is the main confusable. |
| переведи | `перевести` (47), `перевели` (2), `перенести` (8), `перенеси` (4), `переводе` (8) | High verbal-family overlap; also boundary-adjacent in 87.69% first-or-after-assistant cases. |
| найди | `найти` (100), `зайди` (7), `зайти` (3), `найдешь` (2), `начни` (3) | High: `найти` is common and nearly homophonically identical under final-obstruent devoicing. |

## Final TOP-5 controlled KWS targets

There is no honest five-word set in which every member satisfies the original ≥300 requirement. The final shortlist therefore distinguishes three strict passes from two explicitly labelled count near-misses. Ranking here is adjusted for the main experimental objective—avoiding recording-boundary and template shortcuts—rather than copying the raw middle-percentage table.

| rank | token | status | why it remains | principal risk |
| ---: | --- | --- | --- | --- |
| 1 | **канал** | strict pass; preferred target | 312 positives, 86.77% middle, only 4.31% first, diversity 0.9936; only 7.08% first-or-after-assistant. It is the cleanest available compromise between count and genuine within-speech placement. | 273/25/14 split is evaluation-limited; TV-domain bias; `каналы` (71) is a substantial confusable. |
| 2 | **валюта** | near-miss: 259 positives | 92.28% middle, 1.93% first, three syllables, 215/35/9 split. | Fails ≥300; only 9 TEST; previous token is `какая` in 65.64%; many inflectional confusables. |
| 3 | **деньги** | near-miss: 228 positives | 79.83% middle, 1.72% first, balanced 196/16/16 relative to its size; no strong utterance-start cue. | Fails ≥300; financial-domain restriction; related forms such as `денег` (134). |
| 4 | **найди** | strict pass | 328 positives, 80.49% middle, 259/24/45 split. | Despite passing the requested position filter, 94.21% are first or immediately after an assistant token and 73.17% are at token index 1; `найти` (100) is a hard confusable. |
| 5 | **включи** | strict pass | Largest usable pool: 466 positives and 386/38/42 split. | 95.49% first-or-after-assistant and 71.24% at index 1; `выключи` (49), `включить` (41), and `включай` (31) create a dense confusable family. |

`карты` is not selected despite 251 positives and diversity 0.9920: 46.85% of occurrences are last, so it replaces a start-boundary shortcut with an end-boundary shortcut, and `карту` (247), `карте` (243), and `карта` (55) are abundant near variants.

## Decision

For a single next controlled target, choose **`канал`**. It is the only candidate that simultaneously passes every stated hard filter and remains far from both recording edges in practice. `найди` and `включи` pass the literal first/middle thresholds but remain invocation-adjacent, so they are secondary controls rather than the cleanest primary target.

This audit does not claim that `канал` is production-ready or that transcript placement proves acoustic quality. It identifies the least shortcut-prone option available in the supplied inventory. No frontend, split, augmentation, feature extraction, or training action was performed.
