# Causal Context Occlusion Diagnostic

One read-only diagnostic on the three frozen CLEAN `канал` checkpoints, run to resolve the ambiguity left open by the independent review: does the trained model need the full acoustic keyword context, or is a short fragment enough?

No training, no fine-tuning, no gradient step. Checkpoint SHA-256 verified identical before and after the sweep. VALIDATION only. TEST, FINAL_FA_HOLDOUT and PHONETIC_CONFUSABLE were never read.

Artifacts: [`artifacts/causal_context_occlusion/`](../artifacts/causal_context_occlusion/) — `protocol.json`, `per_example.csv` (411 rows), `position_profile.csv` (411 rows), `summary.json`, `tp_curve.svg`, `telekanal_curve.svg`, `other_fp_curve.svg`, `group_comparison.svg`, `position_profile.svg`. Script: [`scripts/run_causal_context_occlusion.py`](../scripts/run_causal_context_occlusion.py).

## Frozen Setup

| item | value |
| --- | --- |
| checkpoints | `clean/checkpoints/seed_{17,29,43}.pt`, unmodified (SHA-256 re-verified after the run) |
| model | Standard Causal Conv1D, 40,561 parameters, receptive field 59 input frames = 605 ms |
| output grid | `t(j) = 0.025 + 0.020·j` s; the newest input frame of output `j` is frame `2j` |
| frontend | frozen kanal TRAIN normalization statistics, 40 log-Mel, 25 ms / 10 ms, `center=False` |
| data | 3,282 development-VALIDATION utterances |
| peak position | `argmax` raw temporal logit over valid outputs of the **unmodified** full-context pass, per seed |
| runtime | Python 3.14, numpy 2.3.5, torch 2.13.0, CPU, `torch.use_deterministic_algorithms(True)` |

Groups, per seed:

| group | n per seed | definition |
| --- | ---: | --- |
| `TP` | 57 | all VALIDATION positives (the target family is genuinely present in every one) |
| `TELEKANAL` | 30 | all VALIDATION negatives containing the token `телеканал` |
| `OTHER_FP` | 50 | top-50 VALIDATION negatives by max smoothed probability, excluding any token containing `канал` |

Groups are disjoint (asserted in code). No negative carries an exact target form (asserted in code).

## Diagnostic Method

Occlusion is applied to the **TRAIN-normalized log-Mel features**, so the masking value `0.0` is exactly the TRAIN mean in log-Mel space. No noise mask, no validation statistics, no mask optimisation, no future frames.

For a peak output index `j` the causal receptive field is input frames `[2j − 58, 2j]`. Retaining the `k` newest of those frames retains `400 + 160·(k − 1)` samples of acoustic history ending at the output time, i.e.

```
L(k) = 10·k + 15  ms
```

Everything strictly older than the retained window is set to `0.0`; nothing at or after frame `2j` is touched. The score is then read at **the same output position `j`**.

Requested context lengths and the achievable grid (rule fixed in advance: smallest achievable `L ≥ requested`):

| requested (ms) | 100 | 150 | 200 | 250 | 300 | 400 | 500 | 605 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frames `k` | 9 | 14 | 19 | 24 | 29 | 39 | 49 | 59 |
| **exact L (ms)** | **105** | **155** | **205** | **255** | **305** | **405** | **505** | **605** |

Primary metric is calibration-safe: `delta_logit(L) = occluded_logit(L) − original_logit`. Probabilities are shown only as a view; no ratios of probabilities are taken.

`effective_context_ms` = the smallest grid `L` with `original_logit − occluded_logit(L) ≤ tolerance`. **Tolerance 0.5 logit was fixed before any result was inspected**, with 1.0 as a declared sensitivity. This is a diagnostic quantity, not a claim about the physical receptive field.

The decision rule was likewise pre-declared (`protocol.json → decision_rule`):

- `FRAGMENT_SUPPORTED` — TP median `effective_context_ms ≤ 250` **and** TP median `delta_logit` at L = 305 ms `≥ −0.5`.
- `FULL_CONTEXT_SUPPORTED` — TP median `effective_context_ms ≥ 400` **and** TP median `delta_logit` at L = 205 ms `≤ −1.0`.
- `MIXED` — neither branch, or the three seeds disagree.
- `INCONCLUSIVE` — any sanity check fails.

### One control added after the cumulative sweep

The cumulative sweep has an obvious confound: the amount of masked input grows as `L` shrinks, so a monotone collapse could mean "the mean-valued mask suppresses the output wherever it lands" rather than "specific acoustic history was removed". After seeing the cumulative result I added a **position-swept control**: a **constant** 10-frame (100 ms) mask placed at offsets 0, 5, …, 45, 49 frames from the oldest edge of the receptive field. Masked area is identical at every offset, so any dependence on placement is a property of the model.

This control is flagged `declared_before_results: false` in `protocol.json`. It does **not** feed the pre-declared decision rule; it only tests whether the primary result is interpretable.

## Sanity Checks

All checks are exact — `abs_diff = 0.0`, bit-identical, not merely within tolerance — for every seed.

| check | result |
| --- | --- |
| **A.** L = full RF (k = 59) reproduces the original logit | `abs_diff = 0.0` for all three seeds |
| **B.** masking strictly outside the receptive field changes nothing | `abs_diff = 0.0` for all three seeds |
| **C.** future frames cannot influence the tested output (159/173/163 frames after `2j` overwritten with 7.5) | `abs_diff = 0.0` for all three seeds |
| **D.** peak always inside the valid region; single-utterance batches, no padding | 0 violations |
| **E.** determinism — repeated identical call | `abs_diff = 0.0` |
| **F.** occlusion never touches a frame inside the retained window; all older frames are exactly zero | `untouched = true`, `older_frames_zeroed = true` |
| **G.** all three CLEAN checkpoints unchanged | SHA-256 identical before/after |

A full re-run of the script reproduced every reported number bit-identically.

## True Positive Context Dependence

`delta_logit` over 171 rows (57 positives × 3 seeds):

| L (ms) | median | p25 | p75 | frac. drop > 0.5 | > 1.0 | > 2.0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | −14.84 | −17.72 | −12.36 | 0.994 | 0.994 | 0.994 |
| 155 | −15.27 | −17.51 | −13.06 | 0.994 | 0.994 | 0.994 |
| 205 | −15.76 | −17.79 | −13.07 | 0.994 | 0.994 | 0.994 |
| 255 | −14.38 | −16.74 | −12.08 | 0.994 | 0.994 | 0.994 |
| 305 | −14.42 | −16.33 | −11.86 | 0.994 | 0.994 | 0.988 |
| 405 | −11.25 | −13.67 | −8.81 | 0.994 | 0.994 | 0.988 |
| 505 | −5.13 | −6.99 | −2.82 | 0.936 | 0.918 | 0.830 |
| 605 | 0.00 | 0.00 | 0.00 | — | — | — |

![TP curve](../artifacts/causal_context_occlusion/tp_curve.svg)

Short contexts are catastrophic: at 205 ms the median logit falls by 15.8, and 99.4% of examples lose more than 2.0 logits. Even removing only the **oldest 100 ms** of the field (L = 505) costs a median 5.1 logits, and 83% of examples lose more than 2.0. Recovery is not reached anywhere on the grid short of the full field.

Splitting positives by their unmodified score changes nothing qualitative: the 155 rows with original probability ≥ 0.5 have median `delta_logit` −16.21 at L = 205, and the 16 low-scoring rows have −9.68. Both need essentially the whole field.

## Telekanal Context Dependence

90 rows (30 negatives × 3 seeds):

| L (ms) | 105 | 155 | 205 | 255 | 305 | 405 | 505 | 605 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| median `delta_logit` | −14.10 | −14.39 | −15.00 | −14.21 | −14.16 | −11.07 | −5.19 | 0.00 |
| frac. drop > 2.0 | 0.978 | 0.978 | 0.978 | 0.978 | 0.978 | 0.978 | 0.867 | — |

![Telekanal curve](../artifacts/causal_context_occlusion/telekanal_curve.svg)

**`телеканал` negatives require the same acoustic history as true positives, at every context length.** The largest gap between the two curves anywhere on the grid is 0.76 logits (at L = 105), against effect sizes of 5–16 logits. Median `effective_context_ms` is 605 for both groups, in every seed.

## Other False Positive Context Dependence

150 rows (top-50 non-`канал` negatives × 3 seeds):

| L (ms) | 105 | 155 | 205 | 255 | 305 | 405 | 505 | 605 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| median `delta_logit` | −14.25 | −14.88 | −15.03 | −13.81 | −13.89 | −10.98 | −5.39 | 0.00 |
| frac. drop > 2.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.853 | — |

![Other FP curve](../artifacts/causal_context_occlusion/other_fp_curve.svg)

![Group comparison](../artifacts/causal_context_occlusion/group_comparison.svg)

**The high-scoring ordinary negatives are not fragment-driven activations.** Their curve is indistinguishable from the true-positive curve — the three group medians agree to within 1.0 logit at every one of the eight context lengths, and 100% of these rows lose more than 2.0 logits at every L up to 405 ms. Whatever produces these activations consumes the same amount of causal history as a real keyword.

### Position-swept control

Constant 100 ms mask, median `delta_logit`, pooled over three seeds. The x-axis is the mask centre in ms before the peak output time (older on the left):

| mask centre (ms before peak) | 535 | 485 | 435 | 385 | 335 | 285 | 235 | 185 | 135 | 85 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP | −5.14 | −6.40 | −7.69 | **−9.47** | −9.38 | −6.33 | −4.21 | −1.80 | −1.60 | −1.03 | **+0.13** |
| TELEKANAL | −5.34 | −6.68 | −8.06 | −9.19 | −9.21 | −6.15 | −3.81 | −2.03 | −1.18 | −0.67 | +0.45 |
| OTHER_FP | −5.39 | −5.95 | −7.53 | −9.82 | −9.96 | −6.69 | −4.86 | −2.38 | −1.49 | −0.96 | +0.14 |

![Position profile](../artifacts/causal_context_occlusion/position_profile.svg)

This settles the confound. **Masking the newest 100 ms of history is free** (+0.13 median for TP — a slight *increase*), while masking the same 100 ms at 340–430 ms back costs 9.5 logits. The mask is not a generic suppressor; the model's dependence is strongly position-specific, and the sensitivity mass spans roughly **190–580 ms before the peak**, about 390 ms of genuinely used history, with the oldest 100 ms still worth 5.1 logits.

Two further observations, stated as observations only. First, the peak output fires with its informative material centred roughly 340–430 ms in the past, and the most recent ~90 ms contributes nothing — the score peak lags the acoustic evidence. Second, the profile is identical for all three groups here too, at every offset.

## Effective Context Length

`effective_context_ms`, pre-declared tolerance 0.5 logit (sensitivity 1.0 in parentheses where it differs — it does not):

| group | rows | median | mean | p25 | p75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP | 171 | **605** | 596.2 | 605 | 605 |
| TELEKANAL | 90 | **605** | 586.1 | 605 | 605 |
| OTHER_FP | 150 | **605** | 600.3 | 605 | 605 |

The interquartile range is degenerate at 605 for every group: at least three quarters of examples in every group need the entire receptive field to stay within 0.5 logit of their original score. The sensitivity tolerance of 1.0 gives the same medians (TP mean 594.5).

Because 605 ms is the top of the grid, this measurement is **right-censored**: the diagnostic can say the model uses essentially all of the context it has, but it cannot say how much more it would use if it had more.

## Cross-seed Stability

Pre-declared decision inputs, per seed:

| seed | TP median `effective_context_ms` | TP median `delta` at 305 ms | TP median `delta` at 205 ms | branch |
| ---: | ---: | ---: | ---: | --- |
| 17 | 605 | — | — | FULL_CONTEXT_SUPPORTED |
| 29 | 605 | — | — | FULL_CONTEXT_SUPPORTED |
| 43 | 605 | — | — | FULL_CONTEXT_SUPPORTED |
| pooled | 605 | −14.42 | −15.76 | FULL_CONTEXT_SUPPORTED |

All three seeds land in the same branch independently, so the verdict is not an averaging artifact.

The position-swept control is stable in **span** but not in **mode**. TP medians per seed:

| mask centre (ms before peak) | 535 | 485 | 435 | 385 | 335 | 285 | 235 | 185 | 135 | 85 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 17 (n=57) | −7.14 | −6.24 | −8.92 | **−12.28** | −9.85 | −4.28 | −1.05 | −1.13 | −1.57 | −1.01 | +0.31 |
| seed 29 (n=55) | −2.34 | −4.88 | −5.76 | −3.99 | −3.98 | −7.57 | **−8.20** | −5.67 | −2.05 | −0.43 | −0.16 |
| seed 43 (n=56) | −5.42 | −8.41 | −8.57 | −10.53 | **−11.60** | −7.80 | −4.21 | −1.24 | −1.03 | −1.60 | +0.13 |

Every seed agrees that the newest 100 ms is free and that a broad band of older history is load-bearing, but the most sensitive point sits at ~385 ms back for seed 17, ~335 ms for seed 43 and ~235 ms for seed 29 — a spread of ~150 ms. Three seeds cannot resolve where the mode "really" is. (Per-seed n is 55–57 rather than 57 because a few peaks sit close enough to the utterance start that the field extends before the first frame; those examples are excluded from the control only.)

## Verdict

**FULL_CONTEXT_SUPPORTED**

Pre-declared rule, pre-declared tolerance, all sanity checks exact, all three seeds independently in the same branch, and the added position-swept control rules out the mask-artifact reading.

## Implication for H1

**1. Does the trained model use only a short context?**
No. Retaining 205 ms of causal history costs a median 15.8 logits on true positives; 99.4% of examples lose more than 2.0 logits. Removing only the oldest 100 ms of the field still costs a median 5.1 logits.

**2. Does the true keyword require most of the 605 ms receptive field?**
Yes. Median `effective_context_ms` is 605 at tolerance 0.5 in every seed, with a degenerate p25–p75 range. The position control shows genuinely used history spanning roughly 190–580 ms before the peak. The measurement is right-censored at 605 ms.

**3. Does `телеканал` behave like an embedded full keyword?**
Yes, as far as this diagnostic reaches. Its context-retention curve and its position profile are indistinguishable from true positives — group medians within 0.76 logits at every context length. That is consistent with the model responding to a complete keyword that is genuinely present in the audio, and it is *not* consistent with a different, shorter shortcut. This does not identify which phonetic material drives the response; the diagnostic cannot do that.

**4. Do other false positives differ from true positives in required context?**
No. Indistinguishable at every L and every mask offset, with 100% of rows losing more than 2.0 logits at every L up to 405 ms. So the high-scoring ordinary negatives are not short-context activations sitting alongside long-context true detections.

**5. Does this weaken or strengthen H1?**
It **weakens H1's mechanistic half decisively, and leaves its structural half untouched.** H1 step 1 said the model "can assign large temporal scores to short discriminative fragments/subsequences of the keyword". For these three trained checkpoints that is contradicted: the responses require nearly the full field, and the false activations require exactly as much as the true ones. H1's operating-point arithmetic — high AUC, a thin FA budget, a threshold pinned by a few extreme negatives, most positives below it — is unaffected by this diagnostic and still holds.

This also **corrects the natural misreading of the earlier finding** that 91–96% of positives have their three TOP-K-pooled outputs contiguous. Those three outputs span 60 ms *of output positions*, but each carries a 605 ms receptive field, and this diagnostic shows each one actually consumes ~390 ms of it. The evidence window feeding a pooled clip score is therefore roughly 645 ms, not 60 ms. The earlier review flagged that ambiguity explicitly; it is now resolved against the fragment reading.

**6. Is there a basis for increasing the temporal receptive field?**
Not from this diagnostic, and I would not act on it. The model does saturate the context it has — the oldest 100 ms is still worth 5.1 logits, which is what right-censoring at 605 ms looks like. But "uses all available context" is not evidence that more context would improve the low-FA operating point, and nothing here can establish that without training, which is out of scope.

**7. Is there a basis for changing the TOP-K objective?**
Not on fragment-shortcut grounds. The specific worry — that `k = 3` lets the model satisfy the loss with a sliver of acoustic evidence — is empirically false for these checkpoints. Any remaining case for changing the objective must rest on a different argument.

**8. What is the most likely cause of the low-FA failure after this diagnostic?**
The ordering from the independent review changes. The "objective permits fragment shortcuts" branch drops out as an operative cause, leaving:

1. **A precision-in-the-tail limit, not a context limit.** The model is a genuine full-context detector whose score distribution simply cannot separate the top ~1% of negatives from the bulk of positives: positive p25 ≈ negative p99, and the operating point sits at roughly the 99.91st percentile of the negative distribution. The false activations look like real detections to the model because they engage the same machinery over the same time span.
2. **The `телеканал` label defect**, now with direct mechanistic support: those negatives are processed exactly like positives. Bounded in size — removing all 30 moves mean FRR only 79.53% → 74.27%.
3. **An operating point that 3.5 h of validation negatives cannot resolve** — one event is 0.286 FA/h and the Poisson exact 95% interval for the observed 3 events is [0.177, 2.505] FA/h.

### What this diagnostic does not show

It measures only how much causal acoustic history the existing model needs to keep its score. It does not identify which phonemes drive the response; it does not show the model "understands" a whole word; it does not show that a longer receptive field would fix low-FA KWS; and it does not show that TOP-K is or is not a contributing cause of the failure. The right-censoring at 605 ms and the ~150 ms cross-seed spread in the sensitivity mode are both real limits on how far these numbers can be pushed.

**STOP.** No retraining, no fine-tuning, no receptive-field change, no pooling change, no hard-negative mining. TEST, FINAL_FA_HOLDOUT and PHONETIC_CONFUSABLE remain sealed.
