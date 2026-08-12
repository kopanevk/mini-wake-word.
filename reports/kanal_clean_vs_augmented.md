# `канал`: CLEAN baseline vs acoustic augmentation

## Validation result

**Pipeline verdict: `PIPELINE_FAILURE`.**  
**Augmentation verdict: `NOT_ASSESSED_AS_PIPELINE_FAILED`.**

The primary predeclared comparison is event FRR at a validation budget of **1.0 FA/hour**. TEST, FINAL_FA_HOLDOUT, and PHONETIC_CONFUSABLE were not opened; this report stops at validation.

## Frozen experiment

- Target family: `канал, канала, каналу, каналом, канале, каналы, каналов, каналам, каналами, каналах`.
- Real positives: 382 total; TRAIN/VALIDATION/sealed TEST = 267/57/58.
- Negative hours: TRAIN 5.000004 h; VALIDATION 3.499902 h; sealed FINAL_FA 3.794010 h; sealed confusable 0.035665 h.
- Frontend: 16 kHz mono, 25 ms / 10 ms, 40 natural-log Mel bands, `center=False`; normalization recomputed from new TRAIN only.
- Model: unchanged Standard Causal Conv1D, 40,561 parameters, 59-frame receptive field.
- Loss: BCE over mean TOP-K(`k=3`) valid temporal logits. Optimizer: AdamW, lr 1e-3, weight decay 1e-4, clip norm 1.0.
- Checkpoint: maximize validation clip max-frame ROC AUC, patience 6, min_delta 1e-4.
- Seeds: 17, 29, 43; exactly two arms × three seeds = six runs.

Split integrity is ID-disjoint and exact/declared-near-transcript-disjoint. Development TRAIN/VALIDATION overlap is 0 IDs and 0 exact transcripts. As a conservative pre-gradient scope guard, development contains zero upstream TEST rows; all upstream TEST rows remained in sealed pools. The custom sealed positive TEST also contains grouped upstream TRAIN/VALIDATION positives and is therefore not identical to the official test partition. Speaker/session/recording disjointness remains unverifiable because those metadata do not exist.

## Sampler semantics

Each epoch has **9 batches**. It presents all **267/267 unique TRAIN positives**, with presentations per positive mean/p50/p95 = **1.079/1.0/2.0**. Negative coverage is **288/4638 = 6.21% per epoch**. The sampled ID sequence is identical between arms for the same seed.

## Augmentation formulation

The augmented arm uses stochastic on-the-fly views: 30% clean, 20% gain only, 20% background only, and 30% gain plus background. Gain is uniform in [-6, +6] dB. Background is a different TRAIN-negative utterance only and is RMS-scaled to a uniform 5–20 dB SNR. Any over-peak mixture is globally rescaled, preserving SNR; NaN/Inf and zero-energy cases are guarded. The policy and ranges are identical for both labels.

Observed presentation counts across the three runs are stored in `metrics/summary.json`: `{"0": {"background_only": 3821, "clean": 5627, "gain_and_background": 5519, "gain_only": 3753}, "1": {"background_only": 3739, "clean": 5589, "gain_and_background": 5628, "gain_only": 3764}}`. These are stochastic views of **267 real TRAIN positives**, not new independent observations.

## Six validation runs

| arm | seed | epoch | clip ROC AUC | max-frame ROC AUC | FRR @ 1.0 budget, Wilson 95% | observed FA/h, Poisson 95% | FR | FA events |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| CLEAN_BASELINE | 17 | 30 | 0.9630 | 0.9656 | 80.70% [68.66, 88.87] | 0.8572 [0.1768, 2.5050] | 46 | 3 |
| CLEAN_BASELINE | 29 | 30 | 0.9653 | 0.9659 | 70.18% [57.34, 80.47] | 0.8572 [0.1768, 2.5050] | 40 | 3 |
| CLEAN_BASELINE | 43 | 28 | 0.9543 | 0.9524 | 87.72% [76.75, 93.92] | 0.8572 [0.1768, 2.5050] | 50 | 3 |
| ACOUSTIC_AUGMENTATION | 17 | 2 | 0.5894 | 0.5864 | 100.00% [93.69, 100.00] | 0.8572 [0.1768, 2.5050] | 57 | 3 |
| ACOUSTIC_AUGMENTATION | 29 | 27 | 0.9723 | 0.9750 | 70.18% [57.34, 80.47] | 0.8572 [0.1768, 2.5050] | 40 | 3 |
| ACOUSTIC_AUGMENTATION | 43 | 21 | 0.9713 | 0.9734 | 70.18% [57.34, 80.47] | 0.8572 [0.1768, 2.5050] | 40 | 3 |

## Mean ± sample std

| arm | primary FRR | observed FA/h | clip ROC AUC | max-frame ROC AUC |
| --- | --- | --- | --- | --- |
| CLEAN_BASELINE | 79.53% ± 8.83 pp | 0.8572 ± 0.0000 | 0.9609 ± 0.0058 | 0.9613 ± 0.0077 |
| ACOUSTIC_AUGMENTATION | 80.12% ± 17.22 pp | 0.8572 ± 0.0000 | 0.8444 ± 0.2208 | 0.8450 ± 0.2239 |

Paired CLEAN−AUGMENTED primary-FRR improvements by seed are `[-19.298245614035093, 0.0, 17.543859649122805]` percentage points; mean = **-0.585 pp**, with improvement in **1/3** paired seeds. The predeclared AUGMENTATION_HELPED gate requires ≥5.0 pp mean improvement, ≥2/3 improved seeds, and no mean max-frame-AUC drop greater than 0.01.

## DET context

| requested FA/h budget | CLEAN mean FRR | AUGMENTED mean FRR | mean observed FA/h CLEAN / AUG |
| ---: | ---: | ---: | ---: |
| 0.0000 | 95.91% | 85.38% | 0.0000 / 0.0000 |
| 0.5000 | 89.47% | 84.80% | 0.2857 / 0.2857 |
| 1.0000 | 79.53% | 80.12% | 0.8572 / 0.8572 |
| 2.0000 | 73.68% | 78.95% | 1.7143 / 1.7143 |
| 5.0000 | 62.57% | 67.84% | 4.8573 / 4.8573 |
| 10.0000 | 49.71% | 58.48% | 9.7146 / 9.7146 |

The validation negative duration is 3.499902 h, so one event is 0.285722 FA/h. Zero events have approximate `3/T = 0.857167` FA/h and exact two-sided Poisson upper 95% bound 1.053995 FA/h. The primary point permits at most 3 observed events; zero FA is not required.

The paired DET artifact is `artifacts/kanal_controlled/metrics/validation_det_comparison.svg`.

## Validation error examples

| arm | type | utterance_id | score | duration s | transcript | diagnostic reason |
| --- | --- | --- | ---: | ---: | --- | --- |
| CLEAN_BASELINE | FP | `farfield:train:6321` | 0.99866 | 3.112 | смотреть телеканал первый образовательный | no deterministic transcript-only reason |
| CLEAN_BASELINE | FP | `farfield:train:2346` | 0.99666 | 3.171 | телеканал первый образовательный | no deterministic transcript-only reason |
| CLEAN_BASELINE | FP | `farfield:train:8779` | 0.99254 | 4.998 | салют название нижнесилезское воеводство на языке оригинала | no deterministic transcript-only reason |
| CLEAN_BASELINE | FN | `farfield:train:8484` | 0.04519 | 3.333 | афина покажи канал телевидения россия двадцать четыре | positive:middle; forms=канал |
| CLEAN_BASELINE | FN | `farfield:train:8801` | 0.07458 | 3.441 | джой покажи мне канал в гостях у сказки | positive:middle; forms=канал |
| CLEAN_BASELINE | FN | `farfield:train:868` | 0.11728 | 3.043 | канал телевиденья восток тв | positive:first; forms=канал |
| ACOUSTIC_AUGMENTATION | FP | `farfield:train:6321` | 0.97245 | 3.112 | смотреть телеканал первый образовательный | no deterministic transcript-only reason |
| ACOUSTIC_AUGMENTATION | FP | `farfield:train:1393` | 0.96418 | 2.399 | афина поставь охотник и рыболов | no deterministic transcript-only reason |
| ACOUSTIC_AUGMENTATION | FP | `farfield:train:1675` | 0.95473 | 3.833 | сбер включи пожалуйста телевизор через час и десять минут | no deterministic transcript-only reason |
| ACOUSTIC_AUGMENTATION | FN | `farfield:train:868` | 0.03509 | 3.043 | канал телевиденья восток тв | positive:first; forms=канал |
| ACOUSTIC_AUGMENTATION | FN | `farfield:train:8484` | 0.04761 | 3.333 | афина покажи канал телевидения россия двадцать четыре | positive:middle; forms=канал |
| ACOUSTIC_AUGMENTATION | FN | `farfield:validation:676` | 0.18541 | 5.150 | афина переключить на канал нтв | positive:middle; forms=канал |

Full per-run top negatives, low positives, FP and FN lists are under `artifacts/kanal_controlled/error_analysis/`. Transcript-only diagnostics explicitly check for omitted target forms, other-lemma `канал…` continuations, and approximate phonetic confusables. The target family was not changed after error inspection.

The top 100 TRAIN-negative scores for one validation-selected representative checkpoint per arm are also saved there. This is analysis only: no hard-negative retraining was performed.

## What the validation result can and cannot establish

The frozen gate calls a pipeline working only if at least one arm has mean max-frame AUC ≥0.90, every seed ≥0.80, mean primary FRR ≤50%, and mean middle-position FRR ≤55%. This is deliberately much better than the 98.25% pre-specified low-resource `алиса` FRR, while requiring performance on naturally middle-positioned target examples.

Limitations remain material:

- only 382 real positives exist, and validation has only 57;
- speaker/session metadata are absent;
- augmentation does not create independent samples;
- Golos farfield contains cut utterances rather than continuous always-on streams;
- only one compact architecture is tested;
- production-level low FA/hour requires far more independent negative audio.

**STOP:** no TEST, FINAL_FA_HOLDOUT, or PHONETIC_CONFUSABLE evaluation; no DSConv, architecture/loss/target change, extra seed, or hard-negative retraining.
