# MobvoiHotwords Phase 0: metadata, target duration, and RF audit

Date: 2026-08-11  
Dataset: MobvoiHotwords / OpenSLR SLR87  
Final Phase-0 verdict: **`STOP_RF_OR_DATA_MISMATCH`**

No Mobvoi gradient, checkpoint, DEV threshold, or TEST score was produced. The full 17 GB archive was not downloaded.

## Executive finding

Claude's six top-level utterance counts and the 474/78/236 positive-speaker counts reproduce **exactly** from the publisher's metadata archive. Positive-speaker splits and all known speaker IDs are pairwise disjoint; all six utterance-ID sets are pairwise disjoint.

The unresolved risk does not pass, however. On a bounded, TRAIN-only audio sample of 316 positive clips from 220 speakers, the default active-speech proxy gives:

| Target | Proxy detections / available | p25 | Median | Median / 605 ms RF | Detected clips ≤ RF |
|---|---:|---:|---:|---:|---:|
| HiXiaowen | 133 / 153 | 764 ms | **924 ms** | 1.53× | 12.0% |
| NihaoWenwen | 153 / 163 | 892 ms | **1,020 ms** | 1.69× | 5.9% |

HiXiaowen is the shorter candidate, and its TRAIN count and speaker diversity are marginally better/equal. It is nevertheless not compatible with the premise that one frozen temporal output should ingest the phrase: even its p25 exceeds 605 ms. Across VAD thresholds 0.35/0.50/0.65, its median is 1,020/924/892 ms; NihaoWenwen is 1,105/1,020/988 ms. A separate conservative energy-span proxy over all clips gives medians 1,215/1,195 ms. The STOP conclusion therefore does not depend on one VAD threshold.

The operational Phase-0 rule is deliberately minimal: the median estimated active phrase must fit the single-output RF. Neither target passes. Assuming that a partial suffix is sufficient would be the exact unsupported assumption Phase 0 was designed to prevent.

## Sources and download integrity

- Official dataset page: [OpenSLR SLR87](https://www.openslr.org/87/). It identifies Apache-2.0 licensing, two wake phrases, 788 subjects, 1/3/5 m collection, TV/music background, and approximately 220 h of negative audio.
- Official label mapping cross-check: [Kaldi `prepare_data.py`](https://github.com/kaldi-asr/kaldi/blob/master/egs/mobvoihotwords/v1/local/prepare_data.py), where `keyword_id=0` is `HiXiaowen`, `1` is `NihaoWenwen`, and `-1` is `FREETEXT`.
- Publisher checksum file: metadata archive MD5 `4a0e92a90f27155f747a0926e3cc62da`; downloaded archive matches.
- Downloaded metadata archive: 6,398,136 bytes, SHA-256 `b6b83fcf038fc73337bf2a9dcf23c38a0c2f989aa8d87dd389efca99b5e5b432`.
- Official audio archive HEAD: 17,869,366,577 bytes (16.64 GiB), MD5 published as `fa01b74800c7c50194e4beb9fbc86a32`.
- Only a bounded 130,441,216-byte prefix (0.730% of the audio archive) was acquired for Phase 0; SHA-256 `eaf62cf8059397998a687cecf96fc4e78ec1ebfb150a472df7d66128765f590c`. The full archive was not downloaded.

Raw official JSON hashes:

| File | Bytes | SHA-256 |
|---|---:|---|
| `p_train.json` | 13,705,902 | `baf5b1ad0a3449504a60b765060ebf965dd25e61bda8938f2ccb3fb12c4661da` |
| `n_train.json` | 16,730,722 | `c9fa28b7d93bbaee0f99c3d2dc0c109bd8b0991ef6e99bef6eccf51a33eaaf6c` |
| `p_dev.json` | 2,311,388 | `4664b633203ee68f32682e9bf7fa1f42d3027fa39880f3e0d94bd544ea417aff` |
| `n_dev.json` | 3,915,430 | `6fce5f87d5749d269b26aad16118a359ffc3c6e75deb59282005d22f5a396526` |
| `p_test.json` | 6,686,159 | `933bc77a626f2f373d9cf7a7d3d5ed791cd5c4f6863b247e51766e94b9a79fd0` |
| `n_test.json` | 6,601,432 | `55ea88708f2abd8cd507f4ae516ac62b810a68c4a34a395b50c12c151afdd145` |

## Independent metadata reproduction

| Official file | Rows | id=0 | id=1 | id=−1 | Known speakers | Missing speaker ID |
|---|---:|---:|---:|---:|---:|---:|
| `p_train.json` | **43,625** | 21,825 | 21,800 | — | **474** | 0 |
| `p_dev.json` | **7,357** | 3,680 | 3,677 | — | **78** | 0 |
| `p_test.json` | **21,282** | 10,641 | 10,641 | — | **236** | 0 |
| `n_train.json` | **130,967** | — | — | 130,967 | 38 | 110,241 |
| `n_dev.json` | **31,173** | — | — | 31,173 | 6 | 28,468 |
| `n_test.json` | **52,177** | — | — | 52,177 | 11 | 46,055 |

Integrity results:

- Duplicate IDs inside any file: 0.
- Pairwise utterance-ID overlap across all six files: 0 for every pair.
- Positive speaker overlap TRAIN/DEV/TEST: 0.
- Pairwise overlap among **known** speaker IDs across all six files, including positive-vs-negative: 0.
- Positive speaker union: 474 + 78 + 236 = **788**.
- Each positive speaker has both target IDs in its official split: target-specific speaker counts are also 474/78/236.
- Negative speaker disjointness is only partially auditable because 184,764 / 214,317 negative rows have no speaker ID.
- Positive schema contains distance, angle, noise type/volume, gender, and age. Negative schema contains only utterance ID, speaker ID, and label.
- There are **no timestamp, alignment, or duration fields** in the six official JSON files.

The claimed counts therefore converge exactly. No STOP is caused by count or split disagreement.

## Metadata caveats Claude did not resolve

Speaker-disjointness is sound, but demographic metadata is not perfectly self-consistent:

- 21 / 788 positive speaker IDs carry more than one age or gender combination.
- 335 positive rows disagree with the modal age/gender for their speaker ID.
- Some discrepancies are minor one-year shifts; others are implausible ID collisions, for example one speaker ID carrying mostly `f/40` and some `f/8` rows.

This is not large enough to alter the count audit, but any future gender/age slicing must declare the issue and either use row-level official fields or a frozen modal-speaker repair policy. It must not silently present these fields as clean person-level truth.

The speaker-level modal age distribution is child-dominant:

| Age group | Speakers |
|---|---:|
| 3–5 | 212 |
| 6–12 | 356 |
| 13–17 | 0 |
| 18–29 | 126 |
| 30–49 | 67 |
| 50–65 | 27 |

568 / 788 speakers (72.1%) are age 12 or below; median age is 8. This corpus must not be described as a general adult deployment benchmark.

## Correct single-target label policy

The earlier independent report proposed combining the two wake words into one positive class. That policy is rejected for this experiment.

For a hypothetical HiXiaowen track:

| Split | Positive HiXiaowen | Excluded NihaoWenwen | Ordinary negative |
|---|---:|---:|---:|
| TRAIN | 21,825 | 21,800 | 130,967 |
| DEV | 3,680 | 3,677 | 31,173 |
| TEST | 10,641 | 10,641 | 52,177 |

For a hypothetical NihaoWenwen track, the two positive/excluded columns swap. The second wake word is **excluded**, not converted into a random negative. All official `n_*` utterances remain negative. Because Phase 0 stopped, neither hypothetical policy was promoted to a trainable backend.

## Audio sampling protocol

The publisher ships one flat gzip-compressed tar, so individual hashed WAVs cannot be requested by split. To avoid the full download, a bounded prefix was decompressed and then intersected with `p_train.json`. The audit loader hard-restricts itself to official TRAIN positives.

The resulting diagnostic sample has:

- 316 TRAIN clips, 220 speakers;
- HiXiaowen 153, NihaoWenwen 163;
- distance 1/3/5 m = 94/101/121;
- TV/music = 198/118;
- 00/15/30 dB = 70/117/129;
- 30 / 36 official TRAIN target × distance × noise-type × volume cells, minimum 5 clips in each covered cell;
- the six uncovered cells are the extremely rare `music/00db` combinations (23 / 43,625 official TRAIN positives in total, 0.053%);
- sample ID-list SHA-256 `05f0e3395d9334d3c47088972e02001a2a03a1c2e597242bdd17339de6f1d96c`.

All 316 inspected WAVs are mono, PCM16, 16 kHz. The existing frontend therefore needs no resampling for this sample. This is a representative diagnostic across declared conditions, but it is an archive-prefix availability sample, not a probability sample from all TRAIN audio.

## Full clip duration is not phrase duration

Full WAV quantiles, seconds:

| Target / distance | n | p10 | p25 | median | p75 | p90 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HiXiaowen / all | 153 | 1.584 | 1.712 | 1.874 | 2.032 | 2.168 | 2.311 |
| HiXiaowen / 1 m | 40 | 1.635 | 1.747 | 1.939 | 2.079 | 2.156 | 2.227 |
| HiXiaowen / 3 m | 52 | 1.582 | 1.668 | 1.846 | 2.028 | 2.222 | 2.312 |
| HiXiaowen / 5 m | 61 | 1.492 | 1.736 | 1.874 | 2.027 | 2.167 | 2.352 |
| NihaoWenwen / all | 163 | 1.520 | 1.687 | 1.845 | 2.073 | 2.373 | 2.539 |
| NihaoWenwen / 1 m | 54 | 1.520 | 1.687 | 1.816 | 2.090 | 2.247 | 2.391 |
| NihaoWenwen / 3 m | 49 | 1.592 | 1.674 | 1.838 | 1.976 | 2.431 | 2.554 |
| NihaoWenwen / 5 m | 60 | 1.514 | 1.698 | 1.860 | 2.098 | 2.348 | 2.548 |

The full-clip medians are almost reversed relative to phrase length. Using full WAV duration to claim target compatibility would therefore be invalid.

## Active-speech duration proxy

The official release has no alignment. The primary estimate is the longest contiguous speech segment from a pinned [Silero VAD](https://github.com/snakers4/silero-vad) JIT at upstream commit `76e3dc408eb2a5c655c34e230d2d5459b4439daa`, default threshold 0.50, 250 ms minimum speech, 100 ms minimum silence, and 30 ms padding. Model SHA-256: `e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720`.

This is **not forced alignment**. It can include TV/music speech and can miss quiet far-field foreground speech. Quantiles below are over detected clips only; missing counts are explicit rather than converted to zero.

Active-speech proxy quantiles, seconds:

| Target / distance | detected | missing | p10 | p25 | median | p75 | p90 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HiXiaowen / all | 133 | 20 | 0.578 | 0.764 | **0.924** | 1.130 | 1.308 | 1.467 |
| HiXiaowen / 1 m | 36 | 4 | 0.556 | 0.764 | 0.956 | 1.084 | 1.308 | 1.324 |
| HiXiaowen / 3 m | 45 | 7 | 0.521 | 0.764 | 0.924 | 1.180 | 1.434 | 1.652 |
| HiXiaowen / 5 m | 52 | 9 | 0.636 | 0.732 | 0.927 | 1.139 | 1.212 | 1.318 |
| NihaoWenwen / all | 153 | 10 | 0.738 | 0.892 | **1.020** | 1.151 | 1.366 | 1.577 |
| NihaoWenwen / 1 m | 47 | 7 | 0.770 | 0.892 | 1.020 | 1.150 | 1.363 | 1.526 |
| NihaoWenwen / 3 m | 49 | 0 | 0.764 | 0.892 | 1.020 | 1.116 | 1.161 | 1.506 |
| NihaoWenwen / 5 m | 57 | 3 | 0.687 | 0.924 | 1.052 | 1.276 | 1.412 | 1.532 |

Sensitivity checks:

| Method | HiXiaowen median | NihaoWenwen median | Both > 605 ms |
|---|---:|---:|---:|
| VAD threshold 0.35 | 1.020 s | 1.105 s | yes |
| VAD threshold 0.50 | 0.924 s | 1.020 s | yes |
| VAD threshold 0.65 | 0.892 s | 0.988 s | yes |
| Conservative RMS active span, all clips | 1.215 s | 1.195 s | yes |

The distance slices do not reveal a condition where either target's median fits. VAD misses make the primary detected-only summary potentially optimistic; the all-clips energy proxy points in the same STOP direction.

Noise-slice primary proxy medians:

| Target | TV | Music | 00 dB | 15 dB | 30 dB |
|---|---:|---:|---:|---:|---:|
| HiXiaowen | 0.956 s | 0.892 s | 0.892 s | 0.930 s | 0.939 s |
| NihaoWenwen | 1.020 s | 1.052 s | 0.972 s | 1.052 s | 1.084 s |

All observed noise-slice medians also exceed 605 ms. These are duration-proxy slices, not model FRR slices.

## Why TOP-K does not rescue the Phase-0 premise

The existing TOP-K objective averages the three largest temporal logits. It does not enforce ordering, contiguity, or complete phrase coverage. The earlier repository diagnostic found the three selected positions contiguous within roughly 60 ms for more than 90% of positives. Thus it is not valid to argue, before gradients, that TOP-K will automatically combine multiple disjoint RF windows into a whole-phrase representation.

At 50 output scores/s, even three adjacent outputs expand the union of 605 ms RF windows only modestly. More importantly, each classification logit still lacks the complete median Mobvoi phrase. A suffix-only detector might work, but this experiment's stated purpose is to test the **same** compact model without silently accepting that new assumption.

## Repository audit and reuse decision

The project already contains the reusable implementation required for a same-model track:

| Concern | Existing component | Audit result |
|---|---|---|
| Frontend | `src/miniwakeword/frontend.py` | 16 kHz, mono, 400/160 samples, 40 Slaney log-Mel, `center=False`; deterministic windowed-sinc fallback; frozen global stats supported |
| Model | `src/miniwakeword/models/baseline.py` | Standard causal Conv1D, 40→48→1, dilations 1/2/4, temporal outputs |
| TOP-K | `src/miniwakeword/pooling.py` and `kanal_controlled.py` | mean top-3 valid logits; masking is explicit |
| Training | `kanal_controlled.py` | AdamW 1e-3, wd 1e-4, clip 1.0, seeds 17/29/43; positive-once epoch semantics already exist |
| Checkpoint | `checkpoint_diagnostic.py` | maximize DEV max-valid-frame ROC AUC |
| Events | `evaluation.py` | causal five-frame smoothing, 50-frame refractory, event counting |
| Metrics | `evaluation.py` / `kanal_controlled.py` | ROC AUC, DET, Wilson FRR CI, exact Poisson FA-rate CI, budget-constrained threshold |
| Protocols | `artifacts/kanal_controlled/` | JSON protocol, hashes, split snapshots, separate checkpoints/metrics |

No parallel Mobvoi training pipeline or dataset backend was created because Phase C is downstream of the failed gate. The new code is Phase-0 audit-only and has no training entry point.

Previous CLEAN/HARD/AUG artifacts remain unchanged. Their relevant lesson is retained: chance-plateau runs must be marked degenerate instead of averaged. That criterion would have been frozen in Phase D, but Phase D was not reached.

## Current model engineering numbers

Measured from the unchanged class on this Mac:

- Parameters: **40,561**.
- Raw FP32 parameter bytes: 162,244 (158.44 KiB).
- Estimated parameter-only INT8 bytes: 40,561 (39.61 KiB).
- Compute: **2.0184 MMAC/s** at 100 frontend frames/s.
- RF: 59 input frames, **605 ms**, output stride 20 ms / 50 Hz.
- Causal smoothing: 0 ms lookahead; 100 ms evidence window.
- Batch-1 model-only streaming-like forward over the latest 59-frame context, one CPU thread, 100 warmups + 1,000 measurements: median **0.104 ms**, p95 **0.112 ms**. This is model-only synthetic-input latency, not end-to-end microphone/frontend latency.

The model was not optimized or changed for latency.

## Disk and exact-hours gate

Before any possible full download, measured free space was approximately 321.9 GiB. Expected storage is approximately:

- compressed archive: 16.64 GiB;
- extracted positives, projected from the TRAIN sample: 4.08 GiB;
- extracted negatives, projected from OpenSLR's approximate 220 h statement: 23.61 GiB;
- archive plus extraction: about 44.34 GiB; a conservative 55 GiB free-space requirement was recorded.

This is a projection, not an exact tar inventory. Because Phase 0 stopped, downloading and decoding every negative solely to compute exact DEV negative hours would be unnecessary. Therefore:

- exact DEV negative count: **31,173**;
- exact DEV negative duration: **not measured**;
- `1/T_dev_neg_hours` and `3/T_dev_neg_hours`: **not computed**;
- Claude's 32–37 h estimate remains an estimate and is not promoted to a project result.

Had Phase 0 passed, exact DEV WAV-header duration would have been a mandatory pre-gradient Phase-D input and the metric would have been labelled **SEGMENTED-AUDIO FA/hour SURROGATE**.

## Stop-point consequences

- Phase A — repository and metadata audit: complete.
- Phase B — target duration/RF audit: **STOP**.
- Phase C — Mobvoi backend/integration: not started.
- Phase D — compute-bounded optimizer-step protocol: not frozen.
- Phase E — seeds 17/29/43: not run.
- Phase F — DEV validation: not run.
- TEST metadata was used only for release-integrity counts. No TEST duration/VAD/model-score result exists. **TEST SEALED = YES** for model development.

## Final verdict

### `STOP_RF_OR_DATA_MISMATCH`

HiXiaowen is the preferred target *conditional on changing the RF question*: it is about 96 ms shorter at the primary median, has 25 more TRAIN positives, and has identical speaker diversity and comparable condition coverage. It is **not selected for this frozen same-model benchmark**, because its phrase duration still materially exceeds the 605 ms single-output RF.

No architecture change is authorized inside this experiment. A future, separately predeclared RF ablation could revisit HiXiaowen; that would answer a different question from the requested dataset-only swap.

Machine-readable evidence: [`artifacts/mobvoi/phase0/phase0_summary.json`](../artifacts/mobvoi/phase0/phase0_summary.json), [`metadata_audit.json`](../artifacts/mobvoi/phase0/metadata_audit.json), [`audio_duration_audit.json`](../artifacts/mobvoi/phase0/audio_duration_audit.json), and [`protocol.json`](../artifacts/mobvoi/protocol.json).
