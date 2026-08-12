# Independent Pipeline Failure Review

Scope: forensic re-analysis of the frozen `канал` controlled experiment (protocol SHA-256 `b63937fbe947ce7232df8021f04b06dc2f61bd87d12e1c43aad1e9c6ff8c863d`, independently recomputed from `artifacts/kanal_controlled/protocol.json` — **matches**). No training, no retraining, no gradient step. TEST, FINAL_FA_HOLDOUT and PHONETIC_CONFUSABLE were not read as data; sealed ID files were opened only to confirm disjointness. All numbers below were recomputed from the six frozen checkpoints by read-only inference over the 3,282 development-VALIDATION utterances.

## Verdict on H1

**PARTIALLY SUPPORTED. Confidence: 7/10.**

H1 decomposes into a structural claim and a mechanistic claim, and they do not receive the same support.

- The **structural chain** (high AUC → thin FA budget → threshold pinned by a handful of extreme negatives → most positives fall below → FRR ≈ 80%) is confirmed exactly and arithmetically.
- The **mechanistic claim** — that the trained model fires on *short discriminative fragments* of the keyword which happen to recur in negative speech — is **mechanically possible and empirically permitted** (proven from code and data), but the strongest available evidence about the extreme negative tail **points the other way**: the single most enriched population in the tail is negatives that contain the complete target word as the second morpheme of a compound (`телеканал`). For those, the model is not firing on a fragment; it is firing on the whole keyword that is genuinely present in the audio and labelled 0.
- For the remainder of the tail (negatives with no `канал` token at all, 74 of the 94-utterance cross-seed union top-50, 9 of which are consistent across all three seeds) the repository **cannot determine** what produced the peak. There are no temporal alignments for `канал`, no phonetic labels, and no occlusion artifacts. That part of H1 is untested, not confirmed.

H1 is therefore right about the *arithmetic* of the failure, unproven about its *cause*, and partly contradicted about the *most extreme* part of the tail.

## Metric Reproduction

Independent recomputation: features rebuilt from `artifacts/kanal_controlled/frontend_stats/train_logmel_stats.npz`, forward pass through each frozen checkpoint, `pool_topk`, sigmoid, 5-frame causal moving average, 50-frame refractory, threshold re-selected by the frozen rule (lowest threshold with observed FA events ≤ `floor(budget × T_hours)`).

| arm | seed | max-frame AUC (mine / official) | clip AUC (mine / official) | threshold (mine / official) | FR | FA | FRR |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| CLEAN | 17 | 0.965598 / 0.965598 | 0.962965 / 0.962965 | 0.93752962 / 0.93753016 | 46 / 46 | 3 / 3 | 80.70% |
| CLEAN | 29 | 0.965946 / 0.965946 | 0.965331 / 0.965331 | 0.99227226 / 0.99227202 | 40 / 40 | 3 / 3 | 70.18% |
| CLEAN | 43 | 0.952406 / 0.952406 | 0.954288 / 0.954288 | 0.99625373 / 0.99625373 | 50 / 50 | 3 / 3 | 87.72% |
| AUG | 17 | 0.586438 / 0.586438 | 0.589408 / 0.589408 | 0.53212071 / 0.53212267 | 57 / 57 | 3 / 3 | 100.00% |
| AUG | 29 | 0.975025 / 0.975025 | 0.972338 / 0.972338 | 0.94091284 / 0.94091427 | 40 / 40 | 3 / 3 | 70.18% |
| AUG | 43 | 0.973415 / 0.973415 | 0.971321 / 0.971321 | 0.95511699 / 0.95511770 | 40 / 40 | 3 / 3 | 70.18% |

Every AUC reproduces to all printed digits. Every false-reject count, false-activation count and FRR reproduces exactly. Thresholds agree to ~5×10⁻⁷ (the residual is `np.nextafter` applied to a float64 recomputed through a different accumulation order; it moves no event).

Derived aggregates reproduce as well: CLEAN mean max-frame AUC 0.9613 ± 0.0077, CLEAN mean FRR 79.53% ± 8.83 pp, AUG 0.8450 ± 0.2239 and 80.12% ± 17.22 pp, CLEAN mean middle-position FRR 77.99%. Validation negatives: 3,225 utterances, 3.499902 h, one event = 0.285722 FA/h, `floor(1.0 × 3.4999) = 3` allowed events.

**Implementation audit — no bug found:**

- Sign/direction: `temporal_logits_to_smoothed_probabilities` ([evaluation.py:98](src/miniwakeword/evaluation.py:98)) applies a branch-stable sigmoid; higher logit → higher probability → more events. Correct polarity.
- Threshold inequality: `score >= threshold` ([evaluation.py:123](src/miniwakeword/evaluation.py:123)), and the selection rule uses `nextafter(observed_score, +inf)`, so a threshold never coincides with a negative score. Consistent.
- Smoothing: causal prefix-sum moving average with partial windows at the start (`counts = index + 1 - starts`) — no future leakage, no edge division error.
- Refractory: `next_allowed = index + refractory_frames`; greedy leftmost selection. No double counting. This greedy count is monotone non-increasing in threshold, so the binary search in `select_threshold_for_fa_budget` ([kanal_controlled.py:913](src/miniwakeword/kanal_controlled.py:913)) is valid; I verified the returned threshold independently by exhaustive evaluation.
- Padding/masks: `infer_records` and my re-inference both slice `[:valid_length]` where `valid_length = (T+1)//2` from `output_lengths`; `pool_topk` masks invalid positions with `-inf` before `topk`. No padded frame ever enters a score or a pooled value.
- FRR denominator: 57 (all validation positives), not the detected subset.
- FA→FA/h: total events over negatives divided by summed negative duration in hours. Verified: 3 / 3.499902 = 0.857167.
- Pooling consistency: training and checkpoint selection use `pool_topk` / max-frame logit; event detection uses the per-frame stream. Same logits, no mismatch.

**There is no correctness bug that invalidates the experiment.**

## Negative Tail Analysis

Per-utterance maximum smoothed probability, CLEAN arm:

| seed | neg p50 | p90 | p95 | p99 | p99.5 | p99.9 | max | threshold | pos min | pos p25 | pos p50 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.0160 | 0.1963 | 0.3600 | 0.7557 | 0.8451 | 0.9355 | 0.98149 | 0.93753 | 0.0159 | 0.5062 | 0.7114 |
| 29 | 0.0222 | 0.4522 | 0.6820 | 0.9291 | 0.9655 | 0.9922 | 0.99866 | 0.99227 | 0.0452 | 0.8445 | 0.9660 |
| 43 | 0.0388 | 0.4787 | 0.7243 | 0.9577 | 0.9874 | 0.9962 | 0.99939 | 0.99625 | 0.0466 | 0.7280 | 0.9588 |

**How many negatives set the threshold: exactly 3, in every seed.** The rule permits 3 events and each of the three top negatives contributes exactly one event, so the threshold lands on the 4th-highest negative utterance. In that narrow sense the operating point is decided by four utterances out of 3,225.

**But removing the extremes does not rescue it.** Deleting all 30 `телеканал` negatives from the validation negative pool (diagnostic only — the official result is unchanged):

| seed | threshold | → | FRR | → | false rejects |
| ---: | ---: | --- | ---: | --- | --- |
| 17 | 0.937530 → 0.916706 | | 80.70% → 77.19% | | 46 → 44 |
| 29 | 0.992272 → 0.980769 | | 70.18% → 59.65% | | 40 → 34 |
| 43 | 0.996254 → 0.995263 | | 87.72% → 85.96% | | 50 → 49 |

Mean FRR 79.53% → **74.27%** (−5.26 pp). The tail is **thick, not spiky**: below the four threshold-setting utterances sits a dense population of negatives at 0.90–0.99. The decisive structural fact is that the positive p25 sits at roughly the negative p99 in every seed. Roughly 32 negatives (1% of 3,225) live above the level where a quarter of all positives already sit.

## False Positive Analysis

Union of the top-50 validation negatives across the three CLEAN seeds: **94 distinct utterances**. Cross-seed consistency: 15/50 appear in all three seeds; mean pairwise top-50 overlap 23.7/50 — about half the tail is seed-specific, half is systematic.

Conservative categorisation (transcript-based; no audio was listened to):

| category | count | note |
| --- | ---: | --- |
| `CONTAINS_FULL_TARGET_IN_COMPOUND` | 20 | every one is the token `телеканал` |
| `NO_TARGET_TOKEN` | 74 | ordinary speech; trigger cause **UNKNOWN** |
| omitted target morphology | 0 | no `канал…` inflected form was mislabelled |
| same-root derivative (`канализация`, `каналья`, …) | 0 | none reached the top-50 |
| metadata problem | 0 detected | 85 negative transcripts occur on >1 utterance (210 utterances); one such pair, `сбер какие фильмы снял и сыграл в них стив бушеми` (`farfield:train:8662`, `farfield:train:6923`), occupies ranks 2–3 for seed 43 |

I deliberately did **not** assign a "phonetic lookalike" category. Assigning one from orthography alone is exactly the inference the review brief forbids, and the repository contains no phonetic transcription, no forced alignment and no listening record for these utterances. The 74 are **UNKNOWN**.

### The `телеканал` finding

`телеканал` is the compound *теле-* + *канал*; its second morpheme is the target word itself, carrying the same final stress (`телеканáл` / `канáл`). The label pipeline is exact whole-token matching — `target_forms_in_tokens` is `set(tokens) & TARGET_FORM_SET` ([kanal_controlled.py:354](src/miniwakeword/kanal_controlled.py:354)) — so every such utterance is labelled 0.

The confusable router cannot catch them either. `token_is_confusable` ([kanal_controlled.py:570](src/miniwakeword/kanal_controlled.py:570)) tests a **prefix** (`token.startswith(form)` or high similarity on `token[:len(form)]`) and a whole-token similarity gated by `length_ratio >= 0.60`. For `канал` (5) vs `телеканал` (9) the ratio is 0.556, so the second branch is skipped, and `телеканал` does not start with `канал`, so the first branch fails. Verified by direct call: `телеканал → False`, `телеканала → False`, `телеканалы → False`, `радиоканал → False` — while `канализация → True`, `каналья → True`, `аналог → True`. **The classifier is structurally blind to compounds where the target is the second morpheme, which are precisely the acoustically identical cases.**

Counts and enrichment:

- VALIDATION: 30 / 3,225 negatives (0.93%, 0.0299 h) contain `телеканал`.
- TRAIN: 45 / 4,638 negatives (0.97%) — 44 `телеканал` + 1 `балакововодоканал`.
- None flagged by `token_is_confusable`; none routed to the sealed PHONETIC_CONFUSABLE set.

| seed | median score, `телеканал` negatives | median score, other negatives | median percentile in the negative tail | top-10 | top-30 | top-50 | top-100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.5970 | 0.0157 | 2.17% | 4 (×43) | 9 (×32) | 11 (×24) | 18 (×19) |
| 29 | 0.8997 | 0.0215 | 1.55% | 6 (×65) | 10 (×36) | 15 (×32) | 20 (×22) |
| 43 | 0.7862 | 0.0376 | 3.97% | 3 (×32) | 9 (×32) | 13 (×28) | 14 (×15) |

Enrichment of 15–65× over chance, in every seed. The same pattern appears in the saved TRAIN-negative artifact: **25 of the top-100 TRAIN negatives are `телеканал`** (`error_analysis/hard_negative_candidates_clean.json`). The existing report's per-FP note "no deterministic transcript-only reason" is a false negative of the diagnostic classifier, not an absence of a reason.

Two consequences worth separating. (i) For evaluation, these are label errors: an acoustic keyword spotter that fires on `телеканал` is behaving correctly. (ii) For training, 45 TRAIN negatives instruct the model *not* to fire on the target sequence. I tested whether the model absorbed that pressure, by comparing validation positives whose own transcript contains a `теле*` token (n = 27) against the rest (n = 30): medians 0.731/0.708, 0.962/0.966, 0.966/0.939 for seeds 17/29/43. **No suppression effect** — the model does not distinguish `канал` from `телеканал` at all. Combined with 288 negative presentations per epoch (6.21% coverage → ≈2.8 `телеканал` presentations/epoch, ≈84 over 30 epochs) against 8,640 positive presentations, the contradictory gradient is real but small, and the evidence says it did not train a `теле`-conditioned suppressor.

## Temporal Peak Analysis

Raw per-frame sigmoid probabilities (before smoothing); one output frame = 20 ms; `t(j) = 0.025 + 0.020·j` s; RF = 59 log-Mel frames = 605 ms.

| seed | group | n | width @50% of peak | @75% | @90% | total frames > 0.5 | peak prob | peak position (fraction of utterance) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | detected positives | 11 | 100 ms | 100 ms | 80 ms | 100 ms | 0.998 | 0.55 |
| 17 | false-rejected positives | 46 | 70 ms | 60 ms | 40 ms | 70 ms | 0.947 | 0.48 |
| 17 | top-25 negatives **with** `телеканал` | 7 | 100 ms | 80 ms | 80 ms | 100 ms | 0.996 | 0.41 |
| 17 | top-25 negatives **without** | 18 | 100 ms | 80 ms | 60 ms | 100 ms | 0.991 | 0.42 |
| 29 | detected positives | 17 | 140 ms | 120 ms | 120 ms | 140 ms | 1.000 | 0.47 |
| 29 | false-rejected positives | 40 | 100 ms | 80 ms | 80 ms | 100 ms | 0.988 | 0.46 |
| 29 | top-25 negatives **with** `телеканал` | 8 | 140 ms | 110 ms | 100 ms | 140 ms | 0.999 | 0.44 |
| 29 | top-25 negatives **without** | 17 | 120 ms | 100 ms | 100 ms | 120 ms | 0.996 | 0.42 |
| 43 | detected positives | 7 | 160 ms | 140 ms | 120 ms | 160 ms | 1.000 | 0.52 |
| 43 | false-rejected positives | 50 | 100 ms | 100 ms | 80 ms | 120 ms | 0.994 | 0.50 |
| 43 | top-25 negatives **with** `телеканал` | 8 | 130 ms | 130 ms | 100 ms | 130 ms | 1.000 | 0.47 |
| 43 | top-25 negatives **without** | 17 | 140 ms | 120 ms | 100 ms | 140 ms | 0.998 | 0.52 |

Answering the A/B/C question: the response is **B — a short temporal spike**, uniformly. It is not broad over the keyword duration, and it is not repeated: counting contiguous regions with p ≥ 0.5 (gap > 5 frames starts a new region), 46/57 positives have exactly one region, 7 have none, 3 have two, 1 has three; among the top-25 negatives, 24/25 have exactly one region; among all 3,225 negatives, 2,969 have none.

Two calibration points for interpreting the width. Forms of `канал` run roughly 350–500 ms. A detector that responds whenever a pattern of length *L* lies anywhere inside a 605 ms causal RF produces a plateau of about (605 − *L*) ms: ≈ 150–250 ms for the full word, ≈ 450 ms for a 150 ms fragment. The observed 100–160 ms is **narrower than the full-word figure and far narrower than the short-fragment figure**, which means the model has learned a *position-specific* response inside its RF (endpoint-like), not an "anywhere in the window" one. This weighs mildly against the naive fragment reading, but it is an indirect argument and I do not treat it as decisive.

**Explicit limitation.** The peak geometry of true positives, of `телеканал` negatives and of non-`канал` negatives is statistically indistinguishable. There are no `канал` time annotations in this repository (`reports/alisa_temporal_annotations.csv` covers a different target), so **the existing artifacts cannot establish which phonetic segment produced any peak.** No claim of the form "the model detects /нал/" is supported by anything in this repository, and I make none.

## TOP-K Objective Audit

From code ([kanal_controlled.py:845](src/miniwakeword/kanal_controlled.py:845)), the clip score is
`pooled = (1/k) · Σ topk(masked_logits, k=3)`, with BCE applied to `pooled`.

- **Which frames get gradient:** exactly the 3 argmax positions per utterance. `torch.topk` routes gradient only to the selected indices; every other valid frame receives zero gradient from the clip loss. With typical validation lengths of ~170 valid output frames, that is ≈1.8% of the temporal stream per positive presentation.
- **How many frames influence the positive clip loss:** 3, weighted 1/3 each.
- **Temporal continuity required:** none. The three indices are chosen by value; the loss is invariant to any permutation of the time axis.
- **Complete keyword coverage required:** none. There is no coverage, duration, alignment or ordering term anywhere in the objective.
- **Can a single repeated fragment satisfy the loss:** yes. Three adjacent frames spanning 60 ms are sufficient, and so are three scattered frames.

Empirically, this is what happens. Span between the lowest and highest of the three pooled indices, over the 57 validation positives:

| seed | span == 2 frames (perfectly contiguous, 60 ms) | span ≤ 5 frames (≤ 100 ms) |
| ---: | ---: | ---: |
| 17 | 52/57 (91%) | 53/57 |
| 29 | 55/57 (96%) | 55/57 |
| 43 | 53/57 (93%) | 54/57 |

**H1's mechanism is not merely possible — the clip objective is in fact being satisfied by a single ~60 ms window in more than 90% of positives.** Note carefully what this does and does not show: it shows the *supervision* constrains only 60 ms per clip. It does not show that the 60 ms window the model chose is a proper sub-part of the keyword rather than the keyword's acoustic endpoint (where a 605 ms causal RF has just finished ingesting the whole word). Those two are indistinguishable from the pooled indices alone.

## Alternative Explanations

| explanation | status | evidence |
| --- | --- | --- |
| A. insufficient positive data | **POSSIBLE** | 267 TRAIN / 57 VALIDATION positives; each positive is presented 1.08×/epoch (not oversampled), 8,640 presentations over 30 epochs. No data-scaling experiment exists, so this is untested either way. It cannot by itself explain a *tail-shaped* failure with AUC 0.96. |
| B. excessive capacity / overfit | **UNLIKELY** | 40,561 parameters. CLEAN train balanced loss plateaus at 0.13–0.18 and validation balanced loss at 0.26–0.30 — a small gap and no divergence; seeds 17/29 selected the **last** epoch (30), i.e. validation AUC was still improving when the budget ran out. This is under-training if anything, not overfit. |
| C. RF too short | **UNLIKELY** | RF 605 ms vs `канал` ≈ 350–500 ms. The whole word fits, with margin. |
| D. RF too long | **UNLIKELY** | A 605 ms window ending at the keyword offset admits ≈100–250 ms of preceding context — insufficient to explain the tail, and the observed 100–160 ms peaks show the model is not integrating over the whole window anyway. |
| E. position shortcut | **UNLIKELY as an explanation of the tail; but a real onset effect exists** | Positive score by position: middle (n=53) median 0.731 vs first (n=4) median 0.606 (seed 17); 79% of positive peaks fall in the middle third, matching the 87% middle-position corpus statistic. However **first-position FRR is 4/4 = 100% in all three CLEAN seeds** — with causal zero-padding a keyword at t≈0 has no left context. Structurally real, n=4, and it moves the aggregate by at most ~7 pp. |
| F. transcript/template shortcut | **POSSIBLE, unquantified** | 85 negative transcripts recur across >1 utterance (210 utterances); one duplicated pair occupies ranks 2–3 for seed 43. Positive transcripts shared TRAIN/VAL: 0. |
| G. normalization leakage | **RULED OUT** | Statistics recomputed from the new TRAIN only (`artifacts/kanal_controlled/frontend_stats/`), config SHA-checked at load, `center=False`, applied identically at train and eval. |
| H. split leakage | **RULED OUT (at ID/transcript level)** | TRAIN ∩ VAL = 0 IDs; development ∩ sealed = 0 IDs; exact transcripts shared TRAIN/VAL = 0; exact positive transcripts shared = 0. Speaker/session disjointness remains **unverifiable** — those metadata do not exist in Golos. |
| I. padding/length shortcut | **RULED OUT** | Masks verified end to end. corr(duration, score) = +0.138 overall, +0.170 on negatives, +0.033 on positives; positives are *shorter* than negatives on average (3.748 s vs 3.907 s), so any length cue works against the observed labels. |
| J. evaluation bug | **RULED OUT** | Full reproduction above; every metric matches. |
| K. threshold instability from 3.5 h of negatives | **SUPPORTED** | One event = 0.2857 FA/h, so the budget grid is coarse; the operating point is decided by the 4th-highest of 3,225 utterances; Poisson exact 95% interval for the observed 3 events is [0.177, 2.505] FA/h — the true rate at this threshold is uncertain by an order of magnitude. |
| L. morphology/label contamination | **SUPPORTED** | 30 VALIDATION + 45 TRAIN negatives contain the complete target morpheme (`телеканал`), enriched 15–65× in the score tail, 0 flagged by `token_is_confusable`, 20 of the 94-utterance cross-seed union top-50. Removing them moves mean FRR by only −5.26 pp, so this is a **real defect of limited magnitude**. |
| M. architecture cannot represent task | **POSSIBLE, untested** | Only one architecture was run; no capacity ablation exists. AUC 0.96 shows it represents *something* useful. |
| N. post-processing settings | **UNLIKELY** | 5-frame (100 ms) smoothing and 50-frame (1 s) refractory are mild; 24/25 top negatives have a single high region, so refractory merging is not manufacturing or hiding events. |
| O. hard-negative scarcity | **POSSIBLE** | Only 6.21% of TRAIN negatives are seen per epoch (288/4,638); the model never sees most of the negative pool in any given epoch. No hard-negative mining was performed (correctly, per protocol). |
| P. checkpoint-selection problem | **RULED OUT for CLEAN; SUPPORTED for AUG seed 17** | Selection maximises validation max-frame ROC AUC — the right family of metric. CLEAN seeds selected epochs 30/30/28, near the compute budget. AUG seed 17 selected epoch 2 of 8 because early stopping fired while the run was still at chance (see below). |

## Threshold vs Ranking

Q1 (can the model discriminate?) and Q2 (can it operate in the low-FA tail?) separate cleanly.

CLEAN mean FRR versus requested FA budget, recomputed from the frozen checkpoints (diagnostic only; the official operating point remains 1.0 FA/h → 0.857 actual):

| budget FA/h | 0.0 | 0.5 | 1.0 | 2.0 | 5.0 | 10.0 | 20.0 | 50.0 | 100.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 17 | 98.25 | 92.98 | 80.70 | 77.19 | 68.42 | 54.39 | 31.58 | 17.54 | 14.04 |
| seed 29 | 91.23 | 82.46 | 70.18 | 59.65 | 49.12 | 45.61 | 29.82 | 15.79 | 12.28 |
| seed 43 | 98.25 | 92.98 | 87.72 | 84.21 | 70.18 | 49.12 | 38.60 | 22.81 | 14.04 |
| **CLEAN mean** | **95.91** | **89.47** | **79.53** | **73.68** | **62.57** | **49.71** | **33.33** | **18.71** | **13.45** |
| AUG mean | 85.38 | 84.80 | 80.12 | 78.95 | 67.84 | 58.48 | 47.95 | 40.35 | 33.33 |

The first six CLEAN columns reproduce the existing report's DET table exactly; the 20/50/100 columns are new.

**The failure is specifically a tail problem.** FRR falls monotonically and substantially as the budget is relaxed — 79.5% at 1 FA/h, 49.7% at 10, 33.3% at 20, 18.7% at 50. A model that could not detect the keyword would stay near 100% everywhere; this one reaches 18.7% FRR once the FA budget is relaxed ~58×. So Q1 is answered yes and Q2 is answered no, and the gap between them is the whole story. Note also that the predeclared gate (mean FRR ≤ 50%) would have been met at roughly a 10 FA/h budget — the gate and the budget were chosen jointly, and the result is a statement about that pair, not about the model alone.

## Augmentation Failure Review

I inspected the augmentation implementation ([kanal_controlled.py:754](src/miniwakeword/kanal_controlled.py:754)) against the listed failure modes:

- **SNR computation / RMS scaling:** `background_scale = fg_rms / (bg_rms · 10^(snr/20))`, applied after gain, with RMS computed in float64 over the full signal. Correct.
- **Zero-energy handling:** guarded by `rms_epsilon = 1e-8` on both foreground and background, with a documented fallback category. Correct.
- **Clipping:** no hard clip; a global rescale to `peak_limit = 0.999` preserves the mixture's SNR. Recorded `peak_rescales_by_label` is `{0: 0, 1: 0}` for the CLEAN arm; the mechanism exists and was instrumented.
- **Class-dependent augmentation:** `label_independent: true`, and the observed presentation counts are near-identical across labels (`clean` 5,627/5,589; `gain_only` 3,753/3,764; `background_only` 3,821/3,739; `gain+background` 5,519/5,628). No class asymmetry.
- **Negative + negative mixing:** permitted by design (background is always a different TRAIN negative). With 45/4,638 TRAIN negatives containing `телеканал`, ≈1% of background draws inject the target morpheme at 5–20 dB below the foreground. Present, but far too small to drive the result.
- **RNG determinism:** per-presentation generator seeded by `sha256(seed | epoch | slot | utterance_id)` ([kanal_controlled.py:736](src/miniwakeword/kanal_controlled.py:736)); the sampled ID sequence is identical between arms for the same seed, so the arms are properly paired.
- **Gain range / probability / normalization interaction:** ±6 dB with TRAIN-only fixed normalization statistics — the frontend is a log-Mel, so a gain of *g* dB is an additive constant on all 40 bands before normalization. Benign.

**No implementation bug found.** The seed-17 collapse is a training-dynamics artifact:

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AUG s17 train loss | 0.6938 | 0.6920 | 0.6928 | 0.6926 | 0.6922 | 0.6904 | 0.6886 | 0.6950 |
| AUG s17 val max-frame AUC | 0.5677 | **0.5864** | 0.5587 | 0.5255 | 0.5758 | 0.5745 | 0.5725 | 0.5492 |
| CLEAN s17 train loss | 0.6935 | 0.6908 | 0.6807 | 0.6481 | 0.6276 | 0.5726 | 0.5345 | 0.5174 |
| CLEAN s17 val max-frame AUC | 0.6148 | 0.6698 | 0.7720 | 0.7890 | 0.8001 | 0.8466 | 0.8557 | 0.8857 |

The augmented seed-17 run **never left the chance plateau** (ln 2 = 0.6931) in any of its 8 epochs. CLEAN seed 17 began on the same plateau and escaped only at epochs 3–4; augmented seeds 29 and 43 escaped by epoch 3 and went on to reach 0.9750 and 0.9734 — the two **highest** max-frame AUCs of all six runs. Because seed 17's last improvement was epoch 2, patience 6 terminated it at epoch 8, before it had a chance to escape.

Diagnosis: **genuine optimization variance, converted into a dead run by the interaction between a slow start and patience-6 early stopping.** Not destructive augmentation, not an implementation bug. The consequence is that `0.8450 ± 0.2239` and `80.12% ± 17.22 pp` average one dead run with two runs that beat every clean run, and the reported augmentation effect of −0.585 pp is not interpretable as an effect of augmentation.

## What Is Proven

1. **No correctness bug.** All six runs reproduce exactly from the frozen checkpoints; the event, threshold, FA/h and FRR machinery is correct in sign, masking, refractory logic, denominators and monotonicity.
2. **The protocol hash is genuine** — recomputed `b63937fb…c863d` matches the stored value.
3. **AUC 0.96 with FRR 80% is arithmetically consistent**, not paradoxical: 57 positives against 3,225 negatives (3.4999 h), a 3-event budget, an operating point at ≈ the 99.91st percentile of the negative distribution, and a positive p25 sitting at ≈ the negative p99.
4. **The threshold is pinned by exactly 4 utterances** (3 above, 1 setting the level) in every seed.
5. **But the tail is thick, not spiky:** removing all 30 `телеканал` negatives moves mean FRR only 79.53% → 74.27%.
6. **The failure is a tail problem, not an inability to detect:** FRR falls to 49.7% at 10 FA/h and 18.7% at 50 FA/h.
7. **TOP-K permits, and in practice uses, ~60 ms of evidence per positive clip** — 91–96% of positives have all three pooled frames perfectly contiguous. The objective contains no continuity, coverage, ordering or duration term.
8. **A label-definition defect exists and is quantified:** 30 VALIDATION and 45 TRAIN negatives contain the complete target morpheme; they are enriched 15–65× in the score tail and 0 of them are caught by `token_is_confusable`, whose prefix-only test and `length_ratio ≥ 0.60` gate are structurally blind to suffix compounds.
9. **The model does not distinguish `канал` from `телеканал`,** and did not learn a `теле`-conditioned suppressor (positives with a `теле*` token score the same as those without).
10. **Score peaks are short spikes (100–160 ms), single-region, and identical in shape** for true positives, `телеканал` negatives and non-`канал` negatives.
11. **The augmented seed-17 collapse is an early-stopping/slow-start artifact,** not augmentation damage; the two augmented runs that trained reached the best AUCs in the study.
12. Split integrity holds at ID and transcript level; normalization, masking and length effects are ruled out.

## What Is NOT Proven

1. **That the model uses a fragment shortcut.** The objective permits it and the pooled-index evidence shows a 60 ms decision window, but a 60 ms window at the *offset* of a 605 ms causal RF that has just ingested the entire keyword is observationally identical to a fragment detector. Nothing in the repository separates these.
2. **That the 74 non-`канал` top negatives contain fragments of `канал`.** Cause **UNKNOWN**. No phonetic transcription, no alignment, no occlusion evidence, no listening record.
3. **That "the model detects /нал/"** or any other specific sub-sequence. Unsupported; not claimed.
4. **That 382 positives are insufficient.** No data-scaling curve exists. Under-training is at least as consistent with the evidence: CLEAN seeds 17/29 selected epoch 30 of 30, still improving.
5. **That capacity is the limit.** One architecture, no ablation.
6. **That augmentation does or does not help.** With one dead run of three, the arm's mean is uninterpretable; the two live runs point weakly positive on AUC.
7. **That the observed 0.857 FA/h is the true rate at that threshold.** The Poisson exact 95% interval is [0.177, 2.505] FA/h.
8. **That speaker leakage is absent.** Golos has no speaker/session metadata; unverifiable, permanently.
9. **That fixing the `телеканал` labelling would rescue the pipeline.** The diagnostic counterfactual says it would recover ~5 pp of 30 pp needed to reach the gate.

## One Decisive Diagnostic

**Causal context-length sweep (temporal occlusion) on the existing checkpoints. No training, no sealed data.**

For each of the 57 VALIDATION positives, the 30 `телеканал` negatives, and the ~20 highest-scoring non-`канал` negatives, locate the model's peak output frame *j\** and its receptive-field window ending at sample `400 + 320·j*`. Re-run each frozen CLEAN checkpoint on truncated versions of that window in which only the last L ∈ {80, 120, 160, 240, 320, 420, 520, 605} ms of audio is retained and everything earlier in the window is replaced by silence, and record the peak logit as a function of L.

- **Fragment detection** predicts the score is essentially recovered at small L (≈ 80–160 ms) and flat thereafter.
- **Full-keyword detection** predicts a steep rise between L ≈ 250 ms and L ≈ 450 ms, tracking the duration of `канал`, and little gain past it.

Read the *shape* of the curve, not absolute values, and compare the three groups against each other — the silence splice creates an onset transient that is common to all groups and cancels in the comparison. Add one control: the same sweep anchored at a random non-peak frame of the same utterances.

This is one script over cached audio and the six saved checkpoints, a few minutes of CPU. It is the only measurement that separates "fragment shortcut" from "endpoint-aligned full-keyword detector" without alignments, new labels, or new training. If the `телеканал` negatives and the true positives produce the same curve — which is what I expect — that also confirms the label-contamination reading directly.

## Final Recommendation

1. **Keep `PIPELINE_FAILURE`.** Under the frozen protocol the gate (mean FRR ≤ 50% at 1 FA/h, plus middle-position FRR ≤ 55%) failed by a wide, reproducible margin: 79.53% and 77.99%. Nothing found here changes that call, and the verdict should not be revised.
2. **Correct one factual claim in `reports/kanal_clean_vs_augmented.md`.** The three CLEAN false positives are annotated "no deterministic transcript-only reason"; two of the three, and 20 of the 94-utterance cross-seed top-50 union, contain the token `телеканал`, i.e. the complete target morpheme. The `token_is_confusable` limitation should be documented as a known defect of the confusable router, with the counterfactual (−5.26 pp mean FRR) stated so nobody mistakes it for a rescue.
3. **Restate the augmentation verdict as `NOT_ASSESSED — one of three runs failed to train`,** with the seed-17 loss trace as evidence, rather than letting `0.8450 ± 0.2239` stand as a measurement of augmentation.
4. **Report the negative result in ranking-vs-tail terms.** The defensible claim is: *a 40,561-parameter causal Conv1D trained with clip-level TOP-K reaches max-frame ROC AUC 0.961 ± 0.008 on `канал`, but cannot be operated below ~1 FA/h — FRR is 79.5% at 1 FA/h and only reaches 18.7% at 50 FA/h — and the weak clip-level objective constrains only ~60 ms of the temporal stream per positive.* That is supported by everything above.
5. **Do not claim the mechanism.** "OBJECTIVE → EVENT-DETECTION mismatch" is a well-motivated hypothesis whose *permissiveness* half is proven and whose *empirical* half is not. Either run the single occlusion diagnostic above and report its result, or state the mechanism as untested. Both are honest; asserting it without the diagnostic is not.
6. **Leave TEST, FINAL_FA_HOLDOUT and PHONETIC_CONFUSABLE sealed.** Nothing in this review needs them, and the validation set has now driven checkpoint selection, threshold selection, gate evaluation and this forensic review.

---

### Answers to the ten questions

1. **Any correctness bug invalidating the experiment?** No. All six runs reproduce exactly from the frozen checkpoints; sign, masking, smoothing, refractory, event counting, FA/h conversion and FRR denominator are all correct. The protocol hash verifies.
2. **Is AUC ≈ 0.96 compatible with FRR ≈ 80% here?** Yes, and necessarily so. With 3,225 negatives over 3.4999 h and 3 permitted events, the operating point sits at the ≈99.91st percentile of the negative distribution, while the positive p25 sits at ≈ the negative p99. High global ranking and a bad extreme-tail operating point are routinely compatible.
3. **Is the low-FA failure primarily driven by the negative tail?** It is driven by the *shape* of the tail, not by a few outliers. Exactly 3 negatives sit above threshold in every seed, but deleting all 30 contaminated negatives recovers only 5.26 pp of FRR. The tail is thick.
4. **Does TOP-K mathematically allow fragment shortcuts?** Yes, provably. Gradient reaches exactly 3 of ~170 valid frames; the loss has no continuity, coverage, ordering or duration term; three adjacent frames spanning 60 ms suffice. And empirically the three pooled frames are contiguous in 91–96% of positives.
5. **Evidence that THIS model actually uses them?** Not established. The 60 ms decision window is real, but it is indistinguishable from an endpoint-aligned response of a 605 ms causal RF that has just consumed the whole word. The most enriched tail population (`телеканал`, 15–65×) contains the *complete* keyword, which argues against a fragment reading there. The remaining 74 non-`канал` top negatives are **UNKNOWN**.
6. **Can insufficient data alone explain the result?** Not demonstrated, and it does not fit comfortably: no data-scaling experiment exists, and two of three CLEAN seeds selected the final epoch (30/30) with validation AUC still rising — that is a compute-budget limit, not obviously a data limit.
7. **Can insufficient capacity explain it?** Unlikely as the primary cause and untested as a secondary one. 40,561 parameters already reach AUC 0.96; train/validation balanced losses (0.13–0.18 vs 0.26–0.30) show no overfit and no saturation.
8. **Did augmentation test the suspected failure mechanism?** No. Gain and background mixing change acoustic conditions while leaving the TOP-K clip objective, the receptive field and the label definition untouched — none of which is the suspected mechanism. It also could not have addressed the `телеканал` labelling. And with one of three runs stuck at chance, the arm does not cleanly test anything.
9. **Is `PIPELINE_FAILURE` correct under the frozen protocol?** Yes. Mean FRR 79.53% against a ≤50% gate, mean middle-position FRR 77.99% against ≤55%; both fail in all three CLEAN seeds. The AUC sub-criteria pass, which is exactly why the failure is informative.
10. **Most likely root cause?** A compound one, in descending order of evidential support: **(i)** the operating point is far out in a *thick* negative tail that this model's score distribution cannot clear — positive p25 ≈ negative p99, and 3.5 h of negatives cannot resolve a 1 FA/h target anyway (Poisson 95% interval [0.177, 2.505]); **(ii)** a genuine but bounded label defect — `телеканал` places the complete target morpheme in the negative class, enriched 15–65× in the tail and invisible to the confusable router, worth ~5 pp of FRR; **(iii)** an objective that supervises only ~60 ms per positive clip and therefore never requires whole-keyword evidence — proven permissive, unproven as the operative cause. I would not currently rank "insufficient data" or "insufficient capacity" above any of these.
