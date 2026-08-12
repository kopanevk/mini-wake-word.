# Final controlled KWS target selection

## Decision

**BEST_CONTROLLED_KWS_TARGET: lemma-family `канал`.**

**SECOND_BEST_TARGET: lemma-family `деньги`.**

This is a metadata-only target-selection result for Golos farfield. No model was trained, no split or manifest was created, no audio or previous project holdout was opened, and the existing `алиса` and `салют` experiments were not changed.

The winner is deliberately not the most frequent family. `канал` is the strongest compromise between natural within-speech placement, sample count, context diversity, causal compatibility, acoustic length, and absence of a simple command-template shortcut.

## Scope and method

The audit reads only the three cached metadata files for `bond005/sberdevices_golos_100h_farfield`, pinned at revision `c93949f7140beef4adc404e7b54841e957f81c54`:

| official split | rows | hours | SHA-256 |
| --- | ---: | ---: | --- |
| train | 9,570 | 10.289500 | `387a165dc2f5f8cff9bf1ec57298abba40dbd1ae22ca0b7c6717fc17dd6e4bae` |
| validation | 933 | 1.017432 | `0d34ac0783daaedebdf354a3878d21795ba1c6a5c61779acf986a4e72b60ab55` |
| test | 1,916 | 1.407984 | `fcda928b85c98dec3fa3a61c20c6cbfa5554a1e6b3837e999b6c5b256a368740` |

Normalization is deterministic: NFKC, lowercase, Unicode punctuation/symbols replaced by spaces, then whitespace collapse. Positions and percentages use target-family **occurrences** as the denominator; each utterance and its duration are counted only once in the positive totals even if it contains several target occurrences.

No reliable Russian morphological analyzer or G2P model is available in the frozen local environment. To avoid guessing, the script uses an explicit conservative catalogue of 81 candidate families and comparators. It groups only normal inflectional forms of one lemma; aspectual partners, derivations, and semantic relatives remain separate. Every exact form is required to have one owner. Ambiguous forms are excluded and labelled—for example, `банка` is not assigned to `банк`, because the metadata alone cannot distinguish BANK-genitive from JAR-nominative.

The full exact-token vocabulary was screened automatically for unmapped high-frequency items. The remaining high-frequency items that could otherwise appear competitive are function/discourse words, interrogatives, numbers, assistant/brand tokens, or low-count content words. The catalogue is sufficient for this controlled-target comparison, but it is not a universal Russian morphology dictionary.

Candidate ranking is lexicographic and transparent, not a single opaque score:

1. basic count/content/acoustic viability;
2. boundary risk;
3. template shortcut risk;
4. official-split support;
5. middle-position rate;
6. causal-prefix risk;
7. positive count;
8. transcript diversity;
9. useful close-negative exposure.

The preferred gate is at least 400 positive utterances; 300–399 is allowed when the remaining evidence is especially clean. The strict gate is at least 500 positives, at least 60% middle, at most 30% first, and diversity at least 0.90. Passing a numerical gate does not override a strong shortcut.

## TOP-20 lemma families

`forms` below lists forms actually observed in this metadata. The CSV also contains the complete declared inflection set, including zero-count forms, and per-form occurrence/utterance counts.

| rank | lemma | forms observed | positive utterances | occurrences | train | validation | test | positive hours | first | middle | last | context diversity | confusable negative utterances | prefix risk | template shortcut risk | notes |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | **канал** | канал, канала, каналы | 382 | 401 | 335 | 27 | 20 | 0.385306 | 5.24% | 87.03% | 7.73% | 0.9764 | 14 | LOW | LOW | Allowed ≥300; all principal shortcut checks are low. |
| 2 | **деньги** | денег, деньгами, деньгах, деньги | 368 | 375 | 321 | 26 | 21 | 0.401707 | 1.07% | 78.13% | 20.80% | 0.9620 | 172 | LOW | LOW | Allowed ≥300; useful non-boundary confusables. |
| 3 | **валюта** | валют, валюта, валюте, валютой, валюту, валюты | 421 | 421 | 351 | 50 | 20 | 0.457346 | 1.66% | 90.97% | 7.36% | 0.9572 | 2,027 | MEDIUM | MEDIUM | 66.51% share the preceding question-word group; most close negatives are boundary-start `салют`. |
| 4 | **найти** | найдешь, найди, найти, нашел, нашла | 437 | 437 | 352 | 30 | 55 | 0.456836 | 16.93% | 80.55% | 2.52% | 0.9634 | 50 | LOW | MEDIUM | 84.44% are first or immediately after an assistant name. |
| 5 | **карта** | карт, карта, картам, картах, карте, картой, карту, карты | 831 | 844 | 720 | 72 | 39 | 0.972256 | 0.95% | 52.96% | 46.09% | 0.9711 | 54 | MEDIUM | LOW | Large pool, but strong end-boundary exposure and 35 prefix-confusable utterances. |
| 6 | **включить** | включи, включим, включите, включить | 528 | 530 | 442 | 41 | 45 | 0.519815 | 23.58% | 74.15% | 2.26% | 0.9545 | 260 | LOW | HIGH | Strict numerical pass, but 94.53% are first or immediately after an assistant name. |
| 7 | сделать | сделаем, сделай, сделайте, сделал, сделала, сделали, сделать, сделают | 214 | 214 | 154 | 10 | 50 | 0.234551 | 5.61% | 79.91% | 14.49% | 0.9626 | 104 | LOW | LOW | Count near-miss. |
| 8 | хотеть | хотел, хотела, хотели, хотим, хочет, хочешь, хочу | 261 | 263 | 226 | 26 | 9 | 0.309844 | 8.37% | 89.73% | 1.90% | 0.9655 | 36 | MEDIUM | LOW | Count near-miss; only 9 official-test positives. |
| 9 | перевести | переведи, переведите, перевел, перевела, перевели, перевести | 258 | 258 | 211 | 30 | 17 | 0.306187 | 15.89% | 83.72% | 0.39% | 0.9729 | 190 | LOW | MEDIUM | Count near-miss and assistant-command adjacency. |
| 10 | набрать | набери | 204 | 204 | 5 | 2 | 197 | 0.138169 | 0.49% | 99.51% | 0.00% | 0.9902 | 0 | LOW | HIGH | Severe official-split/template concentration: 5/2/197. |
| 11 | банкомат | банкомат, банкомата, банкоматами, банкомате, банкоматов, банкоматом, банкомату, банкоматы | 263 | 264 | 229 | 21 | 13 | 0.289827 | 2.27% | 58.71% | 39.02% | 0.9620 | 5 | LOW | LOW | Count near-miss and appreciable last-position exposure. |
| 12 | фильм | фильм, фильма, фильмах, фильме, фильмов, фильму, фильмы | 517 | 522 | 437 | 49 | 31 | 0.607610 | 8.24% | 84.67% | 7.09% | 0.9671 | 2 | LOW | LOW | Excellent geometry, but lemma is only one syllable and too short acoustically for the preferred target. |
| 13 | рубль | рублей, рубли, рубль, рублю, рубля, рублях | 313 | 314 | 267 | 30 | 16 | 0.373960 | 0.00% | 52.55% | 47.45% | 0.9840 | 22 | LOW | LOW | One syllable and nearly half last-position. |
| 14 | время | времена, временем, времени, время | 156 | 158 | 132 | 12 | 12 | 0.178979 | 0.00% | 71.52% | 28.48% | 0.9295 | 4 | LOW | LOW | Low count. |
| 15 | узнать | узнай, узнайте, узнал, узнали, узнать, узнаю, узнают | 170 | 170 | 147 | 16 | 7 | 0.202935 | 3.53% | 91.76% | 4.71% | 0.9647 | 83 | LOW | LOW | Low count and only 7 official-test positives. |
| 16 | баланс | баланс, баланса, балансе, балансом, балансу, балансы | 182 | 182 | 163 | 10 | 9 | 0.195875 | 4.95% | 87.91% | 7.14% | 0.9780 | 3 | LOW | LOW | Good geometry, insufficient count. |
| 17 | номер | номер, номера, номере, номером, номеру | 169 | 175 | 149 | 12 | 8 | 0.215075 | 1.71% | 86.29% | 12.00% | 0.9527 | 1 | LOW | LOW | Insufficient count. |
| 18 | город | город, города, городами, городах, городе, городу | 115 | 116 | 93 | 13 | 9 | 0.124201 | 0.00% | 84.48% | 15.52% | 0.9826 | 29 | LOW | LOW | Insufficient count. |
| 19 | перевод | перевод, перевода, переводе, переводу | 145 | 146 | 126 | 14 | 5 | 0.165476 | 4.11% | 81.51% | 14.38% | 0.9655 | 310 | MEDIUM | LOW | Insufficient count; frequent other-lemma continuations. |
| 20 | погода | погода, погоде, погодой, погоду, погоды | 109 | 110 | 95 | 7 | 7 | 0.118864 | 7.27% | 80.00% | 12.73% | 0.9266 | 31 | LOW | LOW | Insufficient count. |

## Detailed TOP-5 comparison

| lemma | distinct observed forms | unique transcripts | p10 / median / p90 duration, s | median / corpus median | first-or-after-assistant | boundary / duration risk |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| **канал** | 3 | 373 | 2.453 / 3.333 / 4.921 | 0.993 | 7.73% | LOW / LOW |
| **деньги** | 4 | 354 | 2.497 / 3.546 / 5.888 | 1.056 | 2.93% | LOW / LOW |
| **валюта** | 6 | 403 | 2.616 / 3.376 / 5.602 | 1.005 | 4.04% | LOW / LOW |
| **найти** | 5 | 421 | 2.356 / 3.320 / 5.762 | 0.989 | 84.44% | LOW / LOW |
| **карта** | 8 | 807 | 2.622 / 3.818 / 6.130 | 1.137 | 2.13% | MEDIUM / LOW |

### 1. `канал`

Declared positive family: `канал`, `канала`, `каналу`, `каналом`, `канале`, `каналы`, `каналов`, `каналам`, `каналами`, `каналах`. The observed per-form occurrence counts are `канал:325`, `канала:5`, `каналы:71`; all other declared forms have zero occurrences in this snapshot.

The family yields 382 unique positive utterances and 401 occurrences. Nineteen positive utterances contain more than one family occurrence. Its 335/27/20 official-split support is not generous for evaluation, but a future grouped custom 70/15/15 split can provide about 57 real positives in both validation and test—materially better than the current low-resource `алиса` case while remaining a compact experiment.

Placement is the cleanest among viable multi-syllable candidates: 5.24% first, 87.03% middle, and 7.73% last. No single transcript exceeds 0.53% of positives. The strongest preceding token is `телевизионный` at 23.19%; the strongest next token is `телевидения` at 14.46%. Median duration is essentially the corpus median, so duration itself is not a plausible label shortcut.

### 2. `деньги`

The family contains `деньги`, `денег`, `деньгам`, `деньгами`, `деньгах`; four forms are observed. It has 368 positives, 375 occurrences, 321/26/21 official-split support, 78.13% middle placement, and no detected other-lemma causal continuation. The 172 close-negative utterances—170 of them noninitial—make it a meaningful KWS task rather than an easy lexical separation.

It loses to `канал` because it has fewer positives, lower middle placement (78.13% vs 87.03%), substantially more last-position exposure (20.80% vs 7.73%), and slightly lower transcript diversity. Its highly alternating forms `деньги`/`денег` also create a wider multi-pronunciation target family, and the contexts are predominantly financial.

### 3. `валюта`

`валюта` has 421 positives, excellent nominal position statistics, and good official validation support. It nevertheless has two important weaknesses. First, 66.51% of occurrences are preceded by the grouped question-word family `какой/какая/...`, which is a medium template shortcut. Second, 9 negative utterances contain causal continuations such as `валютный`, `валютная`, `валютные`, or `валютным` while `валют` itself is a valid positive form.

Its apparently huge close-negative pool is misleading: 2,017 of 2,027 confusable-negative utterances are `салют`, and that token is 99.1% utterance-initial. Only 30 close-negative utterances are noninitial. This supplies a boundary cue rather than the desired position-matched phonetic challenge.

### 4. `найти`

The family has 437 positives and strong 352/30/55 official-split support. It includes normal finite, past, infinitive, and imperative forms but excludes participles. Despite 80.55% nominally middle placement, 67.51% follow an assistant-name group and 84.44% are either first or immediately after an assistant. This is a command-template shortcut. The suppletive-looking acoustic spread from `найди/найти` to `нашел/нашла` also makes the family less like one compact pseudo-wake-word.

### 5. `карта`

The 831-positive pool is the largest non-assistant content family in the shortlist, with high transcript diversity. It is not the winner because 46.09% of occurrences are the final token. In addition, the valid short form `карт` is a causal prefix of other-lemma forms such as `карточку`, `карточке`, `карточки`, and `картинка`; 35 negative utterances are flagged as prefix-confusable. This replaces the rejected start-boundary shortcut with a substantial end-boundary/continuation problem.

### Why `включить` is outside the TOP-5

The mandatory candidate passes the strict numerical filter with 528 positives, 74.15% middle, and diversity 0.9545. It ranks sixth because those aggregate position numbers hide an invocation template: 70.94% immediately follow an assistant-name group and 94.53% are first or immediately after an assistant. Its close-negative set is useful (`выключи`, `включай`, `отключить`, and related forms), but the template shortcut takes priority over raw count.

## Causal-prefix and phonetic-confusable audit

Without a reliable local Russian G2P model, similarity is a **grapheme-phonetic approximation**, not a claim of phoneme-level distance. The script uses weighted Cyrillic edit distance with reduced costs for common voiced/unvoiced and vowel-near substitutions. A close form requires similarity at least 0.70 and a length ratio at least 0.60. A causal continuation is flagged when another token starts with a target form or its same-length prefix has similarity at least 0.90. Counts refer only to utterances that contain no positive family form.

| target | close forms / negative utterances | top approximate negative forms (utterances) | causal continuation utterances | assessment |
| --- | ---: | --- | ---: | --- |
| **канал** | 8 / 14 | канады (2), канада (1), кэнал (1), канаде (3), гана (2), ченал (1), канарах (3), сказала (1) | 1: `канализации` | Small but nonzero hard-negative set; causal risk LOW. |
| **деньги** | 4 / 172 | денежки (2), день (166), дании (2), детки (2) | 0 | Useful noninitial hard negatives; causal risk LOW. |
| **валюта** | 7 / 2,027 | салют (2,017), валуа (2), валютный (4), валютная (3), валютные (1), валютным (1), малюток (1) | 9 | Raw count is dominated by boundary-start `салют`; causal risk MEDIUM. |
| **найти** | 17 / 50 | найтли (1), наше (14), зайди (7), нашем (5), наша (4), зайти (3), нашей (3), зашла (1), насти (1), нажала (1) | 1: `нашлась` | Moderate approximation-based hard set; causal risk LOW. |
| **карта** | 28 / 54 | кард (1), хард (2), марта (6), тарту (2), ката (1), кате (1), марте (1), харди (2), каждой (1), карл (3) | 35; led by `карточку/карточке/карточки/картинка` | Frequent other-lemma continuation; causal risk MEDIUM. |

The approximation intentionally over-includes questionable items (for example, some `карта` neighbors). These lists are reproducible metadata candidates for later listening/mining, not validated phonetic ground truth.

## Why the winner is better than exact-token `канал`

The earlier exact-token inventory had 312 `канал`-positive utterances and 325 occurrences, split 273/25/14. The lemma family has 382 positives and 401 occurrences, split 335/27/20: **70 additional utterances, or +22.4%**, without materially changing placement geometry (family: 5.24/87.03/7.73% first/middle/last; exact token: 4.31/86.77/8.92%).

More importantly, treating `канала` and `каналы` as negatives would be causally inconsistent: the detector hears the complete `канал` prefix before the inflectional ending. Grouping all normal inflections as positives removes that avoidable contradiction. Derivations such as `канализация` and `канальный` remain negative; only one observed utterance (`канализации`) creates a flagged long-prefix continuation.

## Why the winner is better than `салют`

The `салют` family is much larger (2,083 positive utterances), but 98.95% of its occurrences are first, only 0.86% are middle, and 98.99% are first or immediately after an assistant token. Both boundary and template risks are HIGH. `канал` has 87.03% middle placement and LOW boundary/template risks. For this controlled experiment, that difference is more important than a 5.5× larger but shortcut-dominated pool.

The existing `салют` experiment remains untouched; this result only rejects it as the primary honest controlled target.

## Future data design — plan only

No manifests are created by this audit. The following is the proposed protocol after explicit approval:

1. Freeze the pinned metadata revision, normalization, the declared `канал` family, and all utterance IDs before any slicing or augmentation.
2. Group identical normalized transcripts as indivisible units. Assign groups deterministically with a documented hash salt, while approximately stratifying positive groups by observed form and keyword position. Target positive counts are about **268/57/57** for TRAIN/VALIDATION/TEST (70.2/14.9/14.9%); indivisible duplicate groups may move the exact totals slightly.
3. Keep every source utterance and every derivative from it in exactly one split. Transcript grouping prevents exact command-template duplication across splits. Speaker/session IDs are absent, so speaker/session disjointness cannot be guaranteed and must remain a limitation.
4. The current metadata contains 12,037 candidate negative utterances and 12.329609 h before quarantining the single null-transcript row. Allocate negatives by transcript group and duration, not merely row count. A reasonable initial budget is roughly 5.0 h TRAIN, at least 2.5 h VALIDATION, about 1.0 h closed TEST, and at least 3.8 h untouched final FA holdout; rounding/grouping uses the residual. With 2.5 h validation negatives, zero observed false alarms only resolves to the approximate 95% upper bound `3/T = 1.2 FA/h`; 3.8 h final FA gives about `0.79 FA/h`. These are planning targets, not measured results.
5. Use VALIDATION alone for model selection and threshold selection. Do not inspect closed TEST or final FA until the model, checkpoint rule, smoothing, refractory logic, and threshold procedure are frozen.
6. Ensure the validation negative duration is preserved even if this reduces training-negative count. Include natural close negatives in all pools through deterministic stratification, but never select or tune against the final pools.
7. Apply random gain, additive background/noise, interfering non-keyword Golos speech, and optional mild speed perturbation only after splitting and only to TRAIN. Use the same augmentation probabilities and parameter ranges for both labels; source interfering speech only from TRAIN; use identical clipping/padding rules. Augmented clips are derivatives, not new independent positives.
8. After one baseline, hard-negative mining may select the highest-scoring **TRAIN negatives only**. Mined validation, test, or FA examples must never flow back into training.

The plan does not prove acoustic quality, endpoint timing, speaker independence, or future event-level FA/hour performance. Those require a separately frozen experiment. No such experiment is started here.

## Reproducibility and QC

Run from the repository root with Node.js 20+; the script has no third-party runtime dependency. The verified local command uses the bundled Node.js 24.14.0 binary:

```bash
/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node \
  scripts/final_controlled_keyword_selection.mjs \
  --metadata-dir cache/golos \
  --output-csv reports/lemma_keyword_candidates.csv \
  --output-analysis /tmp/final_controlled_keyword_selection.json
```

Checks completed:

- 12,419 metadata rows and 12,419 unique utterance IDs; duplicate IDs: 0.
- Malformed JSON lines: 0.
- Null/empty normalized transcripts: 1 (`farfield:test:848`, duration 0.1 s). It contributes to no positive family and must be quarantined before constructing negative pools.
- Vocabulary: 11,826 exact normalized tokens; audited families/comparators: 81.
- Every declared form has exactly one family owner; duplicate family-form assignment aborts the script.
- Per-form occurrences, position counts, and official-split counts reconcile with family totals.
- CSV has 81 data rows, 64 unique columns, and every row round-trips with the same column count.
- Two consecutive deterministic runs produced identical CSV SHA-256 `47b28965516f168aef2d870f10c7e7165598c77cac37fd476a8556c84c3cf171` and identical analysis JSON SHA-256 `2279c647c0ebf4c08a1ca79b7418c88346e4598465cf1c37de372493d7f7b7f6`.

**STOP:** target selection is complete. No training, data download, split creation, augmentation, architecture change, or old-holdout access follows from this report.
