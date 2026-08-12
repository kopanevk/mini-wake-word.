# Hard-Negative Mining Experiment

## Motivation

This is one post-hoc, hypothesis-driven experiment testing whether the low-FA failure of the frozen `канал` CLEAN model is caused by insufficient exposure to the rare difficult TRAIN-negative tail. The original `PIPELINE_FAILURE` result is preserved and not reinterpreted.

## Frozen Protocol

- Protocol SHA-256: `0c5c09a3a4d8853b71129e51ec452d2ef4e2ee5e1a3b819c43573edbf71d29a4`.
- Frozen target: `канал, канала, каналу, каналом, канале, каналы, каналов, каналам, каналами, каналах`.
- Same TRAIN/VALIDATION, TRAIN-only normalization, frontend, 40,561-parameter causal Conv1D, 605 ms receptive field, TOP-K `k=3`, AdamW, epochs, checkpoint metric, postprocessing, and seeds 17/29/43.
- No augmentation. Existing CLEAN checkpoints are reused after exact hash and metric verification; only three new HARD runs were trained.
- TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE were not opened.

## Hard-Negative Construction

All 4,638 frozen TRAIN negatives were scored by all three original CLEAN checkpoints. Per-model hardness is the maximum valid raw temporal logit; the robust aggregate is the mean descending-rank percentile across seeds. The hard pool is the top `ceil(10% × 4,638)` = **464** eligible rows, frozen at SHA-256 `f62c33962602a3a6a2829cd1f1aa0e6bda47bd063eff7f2a4936bfa923fb40a8`. Threshold aggregate hardness is **0.87721947**.

`телеканал…` compounds: **35/464 (7.54%)** of the hard pool. Top recurring tokens: `[['джой', 104], ['сбер', 94], ['на', 93], ['в', 88], ['салют', 80], ['афина', 77], ['как', 36], ['телеканал', 35], ['пожалуйста', 28], ['банкомат', 26], ['у', 24], ['и', 23], ['что', 22], ['когда', 20], ['я', 19]]`.

- `farfield:train:5332` — джой город барнаул сейчас какая погода (hardness 0.99942)
- `farfield:train:1682` — афина подключи телеканал прнк (hardness 0.99935)
- `farfield:train:342` — включай телеканал нтв сериал (hardness 0.99892)
- `farfield:train:2710` — сбер в каком фильме играла мила йовович с брюсом уиллисом (hardness 0.99878)
- `farfield:train:4024` — джой когда умер иосиф (hardness 0.99770)
- `farfield:train:3200` — сбер покажи телеканал первый вегетарианский (hardness 0.99734)
- `farfield:train:9365` — джой включи телеканал большая азия (hardness 0.99705)
- `farfield:train:3883` — джой смотреть телеканал усадьба (hardness 0.99677)
- `farfield:train:5274` — салют добрый день подскажите пожалуйста как я могу потратить бонусы спасибо (hardness 0.99669)
- `farfield:train:7503` — джой переключить на телеканал ростов папа (hardness 0.99662)

## Label Audit

The transcript/metadata audit excluded **0** `LABEL_SUSPECT` rows. `телеканал` and other compounds remain negatives under the frozen lemma-family definition and are reported separately; no target relabelling occurred. This audit cannot establish waveform/transcript agreement without a new human audio audit.

## Sampling Policy

Every 64-item batch has unchanged 32 positive slots, exactly 16 random-source TRAIN-negative slots, and exactly 16 frozen-hard-source slots. The random component samples all TRAIN negatives, so an incidental hard ID in a random slot remains classified as a random-source presentation. Each epoch still has 9 batches and presents all 267 real positives once before the minimal 21 fills. Mining was performed once; there was no remine/retrain loop.

## Results

| branch | seed | selected epoch | clip AUC | max-frame AUC | FRR, Wilson 95% | actual FA/h, Poisson 95% |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| RANDOM_NEGATIVE_BASELINE (reused) | 17 | 30 | 0.9630 | 0.9656 | 80.70% [68.66, 88.87] | 0.8572 [0.1768, 2.5050] |
| RANDOM_NEGATIVE_BASELINE (reused) | 29 | 30 | 0.9653 | 0.9659 | 70.18% [57.34, 80.47] | 0.8572 [0.1768, 2.5050] |
| RANDOM_NEGATIVE_BASELINE (reused) | 43 | 28 | 0.9543 | 0.9524 | 87.72% [76.75, 93.92] | 0.8572 [0.1768, 2.5050] |
| HARD_NEGATIVE_SAMPLING | 17 | 29 | 0.9758 | 0.9774 | 70.18% [57.34, 80.47] | 0.8572 [0.1768, 2.5050] |
| HARD_NEGATIVE_SAMPLING | 29 | 1 | 0.5901 | 0.5903 | 100.00% [93.69, 100.00] | 0.8572 [0.1768, 2.5050] |
| HARD_NEGATIVE_SAMPLING | 43 | 1 | 0.5696 | 0.5751 | 100.00% [93.69, 100.00] | 0.8572 [0.1768, 2.5050] |

| branch | primary FRR | clip ROC AUC | max-frame ROC AUC |
| --- | --- | --- | --- |
| RANDOM_NEGATIVE_BASELINE | 79.53% ± 8.83 pp | 0.9609 ± 0.0058 | 0.9613 ± 0.0077 |
| HARD_NEGATIVE_SAMPLING | 90.06% ± 17.22 pp | 0.7118 ± 0.2288 | 0.7143 ± 0.2280 |

## Low-FA Comparison

Primary point is the unchanged ~1 FA/h budget: exactly 3 events over 3.499902 h, or **0.857167 FA/h**. CLEAN−HARD paired FRR improvements are `[10.526315789473683, -29.824561403508774, -12.28070175438597]` pp; mean **-10.526 pp**, direction in **1/3** seeds.

| requested budget | CLEAN actual FA/h | CLEAN FRR | HARD actual FA/h | HARD FRR |
| ---: | ---: | ---: | ---: | ---: |
| 0.0000 | 0.0000 | 95.91% | 0.0000 | 94.15% |
| 0.8572 | 0.8572 | 79.53% | 0.8572 | 90.06% |
| 2.0000 | 1.7143 | 73.68% | 1.7143 | 88.89% |
| 5.0000 | 4.8573 | 62.57% | 4.8573 | 83.04% |
| 10.0000 | 9.7146 | 49.71% | 9.7146 | 76.61% |
| 20.0000 | 19.7148 | 33.33% | 19.7148 | 70.18% |
| 50.0000 | 49.7157 | 18.71% | 49.7157 | 63.16% |

## Negative Tail Before vs After

Mean per-seed quantiles of per-utterance maximum smoothed scores:

| branch | negative p95 | p99 | p99.5 | p99.9 | maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| BASELINE | 0.58877 | 0.88084 | 0.93268 | 0.97462 | 0.99318 |
| HARD | 0.38409 | 0.45778 | 0.50680 | 0.54224 | 0.58010 |

| branch | positive p10 | p25 | p50 | p10−neg p99 | p25−neg p99.5 | p50−neg p99.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BASELINE | 0.27551 | 0.69291 | 0.87875 | -0.60533 | -0.23977 | -0.09588 |
| HARD | 0.36552 | 0.43435 | 0.50562 | -0.09226 | -0.07245 | -0.03663 |

Raw-logit distributions are retained in `metrics/summary.json`; AUC or generic score suppression alone does not satisfy the success rule.

| branch | negative logit p99 | p99.5 | p99.9 | max | positive logit p10 | p25 | p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BASELINE | 4.5492 | 5.6578 | 7.3825 | 8.7418 | 0.0318 | 2.8259 | 4.9232 |
| HARD | 0.6757 | 1.2562 | 1.7965 | 2.8121 | -0.4236 | 0.3471 | 1.2107 |

## Telekanal Diagnostic

VALIDATION contains **30** negative `телеканал…` utterances. Mean false-activation events at each seed's primary threshold changed from **2.000** to **0.667**. All other negatives changed from **1.000** to **2.333**. The model was not optimized specifically for this subgroup.

| branch | subgroup | score p50 | p90 | p95 | p99 | maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BASELINE | телеканал… | 0.76099 | 0.96164 | 0.98494 | 0.99147 | 0.99318 |
| BASELINE | all other negatives | 0.02494 | 0.35884 | 0.55663 | 0.84146 | 0.97598 |
| HARD | телеканал… | 0.44672 | 0.51748 | 0.52517 | 0.56534 | 0.58003 |
| HARD | all other negatives | 0.35124 | 0.37334 | 0.38168 | 0.42674 | 0.54697 |

## Memorization Check

Positive values below mean score reduction after hard-negative training:

| group | mean p99 reduction | mean paired reduction | median paired reduction |
| --- | ---: | ---: | ---: |
| mined TRAIN hard | 0.46299 | 0.17515 | 0.17154 |
| non-mined TRAIN negative | 0.09841 | -0.29384 | -0.33310 |
| untouched VALIDATION negative | 0.42306 | -0.24351 | -0.32461 |

Memorization diagnostic: **`NO_MEMORIZATION_ONLY_PATTERN`**. The predeclared trigger requires improvement only on mined TRAIN-hard p99, with no p99 decrease on either non-mined TRAIN negatives or untouched VALIDATION negatives.

## Error Analysis

- seed 17: disappeared=['farfield:train:6321', 'farfield:train:7017']; remained=['farfield:train:7951']; new=['farfield:train:5022', 'farfield:train:952']
- seed 29: disappeared=['farfield:train:2346', 'farfield:train:6321', 'farfield:train:8779']; remained=[]; new=['farfield:train:2540', 'farfield:train:6620', 'farfield:train:7689']
- seed 43: disappeared=['farfield:train:6923', 'farfield:train:7951', 'farfield:train:8662']; remained=[]; new=['farfield:train:4921', 'farfield:train:7137', 'farfield:train:7728']

Full before/after top negatives, disappeared/remained/new FP IDs, scores, transcripts, and recurring tokens are in `artifacts/hard_negative_mining/error_analysis/`.

## Verdict

**`REGRESSION`**

## What This Proves

It tests one fixed hypothesis: whether a single deterministic 50/50 hard/random TRAIN-negative sampling policy improves validation FRR at the same discrete low-FA point. The result applies to this target, split, compact architecture, mining rule, and three seeds.

## What This Does NOT Prove

It does not replace the original predeclared `PIPELINE_FAILURE`, establish generalization to sealed data, validate production FA/hour, create additional independent positives, or justify iterative mining, architecture/loss/RF/target changes. Golos utterances are cut clips, speaker/session metadata remain absent, and only 57 real positives are available in VALIDATION.
