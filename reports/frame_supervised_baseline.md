# Phase 1E frame-supervised Standard Causal Conv1D

## Verdict

**C. TEMPORAL SUPERVISION FAILED**

Mean event FRR does not improve by the predeclared 10-percentage-point minimum.

## Human annotation input

The experiment uses the validated manual boundaries in `alisa_temporal_annotations.csv`: 65 TRAIN and 19 VALIDATION positives, all `LABELED`. No timestamp was corrected automatically. One VALIDATION interval (`farfield:train:8`, 0.170 s) remains flagged as a sanity warning but satisfies all bounds.

## Frozen endpoint target and exact alignment

- Frontend: 16 kHz, 400-sample/25 ms window, 160-sample/10 ms hop, `center=False`.
- Model stem: causal kernel 3, stride 2. Model output `j` has current frontend frame `2j`.
- Output score availability/right-edge sample: `400 + 320*j`; score time: `0.025 + 0.020*j` seconds.
- Frozen model receptive field: 59 frontend frames = 9,680 waveform samples = 605 ms, ending at the score availability time; early negative-time context is causal zero padding.
- Endpoint target: score is 1 iff its exact availability sample is within ±1,600 samples (±100 ms) of the human `keyword_end_sec`; all other valid frames are 0. No sweep was performed.
- Negative utterances have all-zero targets. Padding is excluded by the model-derived output-length mask.

## Loss and training protocol

`BCEWithLogitsLoss(reduction=none)` is reduced as `0.5 × mean(target-frame BCE) + 0.5 × mean(valid background-frame BCE)`. This is the only frame-imbalance correction: no `pos_weight` and no window sampling. The existing controlled 32-positive/32-negative clip batches, AdamW configuration, gradient clipping, maximum 30 epochs, patience 6, and deterministic CPU seeds 17/29/43 are unchanged.

Checkpoint selection uses minimum balanced VALIDATION frame BCE. Threshold selection uses only VALIDATION and the frozen rule `nextafter(max validation-negative causal-smoothed probability, +∞)`. Postprocessing remains sigmoid → five-output-frame (100 ms) causal moving average → threshold → 50-output-frame (1 s) refractory period.

## Validation results

| Seed | Best/run epochs | Val balanced frame BCE | Frame ROC AUC | Threshold | False rejects / FRR | Wilson 95% CI | FA/h | Poisson 95% CI | Median abs endpoint error | Peak in endpoint window |
|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| 17 | 1/7 | 0.427852 | 0.888196 | 0.997792 | 19/19 = 100.00% | [83.18%, 100.00%] | 0.000000 | [0.000000, 3.663162] | — | 11/19 |
| 29 | 1/7 | 0.585504 | 0.862558 | 0.996093 | 19/19 = 100.00% | [83.18%, 100.00%] | 0.000000 | [0.000000, 3.663162] | — | 8/19 |
| 43 | 1/7 | 0.452302 | 0.883387 | 0.995424 | 18/19 = 94.74% | [75.36%, 99.06%] | 0.000000 | [0.000000, 3.663162] | 0.085 s | 8/19 |

Mean ± sample standard deviation across three seeds:

- Event FRR: **98.2456% ± 3.0387%**.
- Validation FA/hour: 0.0000 ± 0.0000.
- Validation frame ROC AUC: 0.8780 ± 0.0136.
- Validation balanced frame BCE: 0.4886 ± 0.0848.
- Selected threshold: 0.9964 ± 0.0012.
- Median absolute endpoint error: 0.0850 ± 0.0000 (defined for 1/3 seeds) s.
- Raw-score peak inside endpoint ±100 ms: 47.3684% ± 9.1161%.

VALIDATION negatives remain 925 utterances / 1.007021 h. With zero observed events, the point estimate is 0 FA/h but the exact two-sided 95% upper limit remains about 3.663 FA/h; this is not production evidence of zero FA.

## Comparison with Phase 1D TOP-K

Phase 1D TOP-K mean clip AUC was 0.9329, mean max-frame AUC 0.9421, and mean event FRR 82.46%. The frame-supervised experiment has target-frame AUC 0.8780, clip max-frame AUC 0.7494, and event FRR 98.25%. Mean FRR changes by -15.79 percentage points (positive means better). Target-frame AUC is a different task from the Phase 1D clip/max-frame AUCs; all values are VALIDATION-only and are not final-set estimates.

## Temporal trace analysis

Nineteen per-utterance plots in `artifacts/frame_supervised/figures/validation_positive_traces/` show raw sigmoid probabilities for all three seeds, human keyword start/end, and the fixed endpoint window. The selected checkpoint is seed 17; its median absolute endpoint error among detected positives is undefined because the selected zero-FA checkpoint produced no positive events.

![Learning curves](../artifacts/frame_supervised/figures/learning_curves.svg)

![Validation DET](../artifacts/frame_supervised/figures/validation_det.svg)

## Efficiency

The frozen architecture has 40,561 parameters, 162,244 raw FP32 bytes, and 2,018,400 MAC/s. No architecture or receptive-field change was made.

| Seed | Parameters | Raw FP32 bytes | Serialized state-dict bytes | Checkpoint bytes | MAC/s |
|---:|---:|---:|---:|---:|---:|
| 17 | 40,561 | 162,244 | 165,957 | 502,227 | 2,018,400 |
| 29 | 40,561 | 162,244 | 165,957 | 502,227 | 2,018,400 |
| 43 | 40,561 | 162,244 | 165,957 | 502,227 | 2,018,400 |

## Leakage and limitations

- Training/evaluation loaded only frozen TRAIN and VALIDATION manifests, metadata and audio. Final TEST and FA manifests were read earlier only as annotation-ID exclusion guards; their metadata/audio were not opened. CONFUSABLE was not read.
- VALIDATION has only 19 real positives, so FRR steps are 5.26 percentage points and Wilson intervals remain wide.
- The same VALIDATION drives early stopping, checkpoint/seed selection, threshold selection, and this diagnostic verdict; repeated Phase 1C/1D/1E use can overfit scientific decisions to it.
- Speaker/session/device IDs are unavailable; speaker-disjointness remains unverifiable.
- Equal frame-class reduction and controlled clip batches are a deliberate single experiment, not a claim that the loss is optimal.
- Timing is reported on the exact causal score-availability grid; five-frame causal smoothing can delay threshold crossings.

No TEST/FA/CONFUSABLE evaluation, DSConv, augmentation, forced alignment, architecture sweep, or further automatic repair was performed.
