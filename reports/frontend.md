# Phase 1B — acoustic frontend

## Status and scope

Phase 1B implements a model-agnostic, streaming-compatible acoustic frontend:

`waveform → mono → 16 kHz → framing/STFT → Mel power → log-Mel → frozen TRAIN normalization`.

Phase 1A remains frozen. The frontend does not slice recordings, augment audio, align the keyword, choose a threshold, define a model, or train anything.

## Exact configuration

The single source of truth is `FrontendConfig` in [`../src/miniwakeword/frontend.py`](../src/miniwakeword/frontend.py). Its canonical configuration SHA-256 is `9f33e03ce8c13abaa1b60b20438b5a11c5bd183eaef5eddc037c811a9889c6ba`.

| Parameter | Frozen value | Meaning |
|---|---:|---|
| target sample rate | 16,000 Hz | resample only when the input rate differs |
| mono conversion | arithmetic channel mean | input convention is `[samples]` or `[channels, samples]` |
| window length | 400 samples = 25 ms | one analysis frame |
| hop length | 160 samples = 10 ms | **100 feature frames/second** on a continuous stream |
| `n_fft` | 400 | equal to the window; no implicit FFT zero-padding, 40 Hz bin spacing |
| STFT centering | `center=False` | no symmetric padding and no hidden future context |
| window | periodic Hann | `w[n] = 0.5 - 0.5 cos(2πn/400)`, `0 ≤ n < 400` |
| spectrum | real FFT, 201 bins | no FFT/window-energy normalization |
| power | `Re(X)^2 + Im(X)^2 = |X|^2` | squared magnitude (`power=2`) |
| Mel channels | 40 | output feature width |
| Mel scale / normalization | Slaney / Slaney area normalization | triangular filters |
| frequency range | 20–8,000 Hz | upper edge is Nyquist at 16 kHz |
| log | natural logarithm | `log(max(M, 1e-10))` |
| normalization | fixed per-Mel-channel TRAIN mean/std | never per utterance |
| std clamp | `max(std, 1e-5)` | protects channels with near-zero variance |
| output dtype | `float32` | NumPy tensor/array |

`n_fft` deliberately equals the 400-sample window. A larger FFT would interpolate the sampled spectrum but add another otherwise arbitrary parameter; the 40 Hz resolution is sufficient for the fixed 40-channel Mel representation.

For a 16 kHz waveform with `N` samples, the offline frame count is:

```text
T = 1                                      if 0 < N < 400
T = 1 + floor((N - 400) / 160)            if N >= 400
```

Audio shorter than one window is right-zero-padded to one frame. For audio of at least one window, a final incomplete frame is dropped. This rule is explicit and tested; there is no start padding.

## Transform and tensor shapes

For frame `t` and Mel channel `c`:

```text
x_mono[n] = mean_channel x[channel, n]
X[t, k]   = RFFT(w[n] · x_mono[t·160 + n], n_fft=400)
P[t, k]   = |X[t, k]|²
M[t, c]   = Σ_k P[t, k] · mel_filter[k, c]
L[t, c]   = ln(max(M[t, c], 1e-10))
Z[t, c]   = (L[t, c] - mean_train[c]) / max(std_train[c], 1e-5)
```

A single utterance returns contiguous `float32 [T, 40]`. `LogMelFrontend.to_conv1d_batch()` changes one utterance to `[1, 40, T]`; a future multi-utterance collator may pad variable `T` to `[B, 40, T_max]`. No model-specific padding, context stacking, deltas, or channel expansion is part of this frontend.

Non-16 kHz audio uses the deterministic windowed-sinc resampler in the same module (radius 16 source samples, Hann taper, anti-alias cutoff `0.95 · min(1, target_rate/source_rate)`). Frozen TRAIN audio is already mono 16 kHz, so the statistics path does not resample it.

## Frozen TRAIN normalization

[`../scripts/build_frontend_stats.py`](../scripts/build_frontend_stats.py) performs the following guarded procedure:

1. Verify the exact SHA-256 of all five frozen Phase 1A manifests and verify zero cross-manifest ID overlap.
2. Read exactly 4,770 IDs from `train_ids.txt` (65 positives and 4,705 ordinary negatives; 5.114483 h in the Phase 1A audit).
3. Cache only uncached TRAIN WAVs under ignored `cache/frontend_audio/`; no FA holdout, validation, positive-test, or confusable audio contributes to statistics.
4. Verify each decoded WAV duration against frozen metadata.
5. Accumulate raw log-Mel moments in `float64`, weighting every feature frame equally.
6. Store population mean/std as `float32 [40]` and run a second complete TRAIN pass after normalization.

For `F` total TRAIN frames:

```text
mean[c] = (1/F) Σ_t L[t, c]
std[c]  = sqrt(max((1/F) Σ_t L[t, c]² - mean[c]², 0))
```

The artifact embeds the frontend config/hash, frozen TRAIN manifest hash, frame and utterance counts, duration, observed sample rates, source revision context, and Python/NumPy versions. Validation, positive test, negative FA holdout, and confusable IDs are never supplied to the accumulator. This is fixed corpus normalization, not per-utterance normalization, so it does not consume future utterance frames at inference.

### Statistics artifact

| Property | Validated value |
|---|---|
| file | `artifacts/frontend/train_logmel_stats.npz` |
| file size | 6,270 bytes |
| file SHA-256 | `91e1a9105dd37fd663fc29ed8dc006c037b407c9e6ae8a6138e5b881501c59b9` |
| TRAIN manifest SHA-256 | `9901b365208a7384caaf40094b1349b0759b6bab901c0960d5df3ae2939a720e` |
| TRAIN utterances / audio | 4,770 / 5.114482604 h |
| feature frames | 1,831,694 |
| mean shape / std shape | `[40]` / `[40]` |
| finite mean/std | true / true |
| aggregate normalized TRAIN check | max `|channel mean| = 2.15187e-7`; max `|channel std - 1| = 5.41751e-8` |

Rebuild command (after installing [`../requirements-frontend.txt`](../requirements-frontend.txt)):

```bash
python3 scripts/build_frontend_stats.py
```

Hugging Face Dataset Viewer audio links are signed and expire. The CLI therefore refreshes only pages containing uncached TRAIN row IDs, verifies that returned URLs retain the audited dataset revision, and then downloads only selected WAVs. Raw audio remains ignored by git. See the official [Dataset Viewer rows/audio documentation](https://huggingface.co/docs/dataset-viewer/rows).

During the validated build, cached signed URLs had expired and the anonymous `/rows` endpoint returned persistent HTTP 429. To avoid partial statistics, audio caching was completed with a temporary DuckDB scan of only the revision-pinned upstream `train` and `validation` Parquet files needed by frozen TRAIN. The fallback verified global-to-shard row mapping by exact transcription, preserved embedded RIFF/WAV bytes without conversion, checked every selected duration, and persisted exactly 4,770 TRAIN WAVs. Because the audio column is stored in large Parquet row groups, the transient network transfer necessarily included compressed bytes for unselected neighboring source rows; those rows were neither persisted nor passed to the frontend. No upstream test/FA or crowd file was read. DuckDB was temporary and is not a project/runtime dependency. The final statistics build itself was rerun offline with `--no-download`.

## Offline/streaming consistency

With `center=False`, frame `t` uses exactly samples `[160t, 160t + 399]`. It can be emitted once its last sample is available:

- relative to the frame start, the analysis wait/lookahead is 400 samples = 25 ms (24.94 ms to the last discrete sample);
- relative to a center timestamp, it is 12.5 ms;
- there is no additional symmetric-padding lookahead;
- fixed normalization is immediately applicable to each emitted frame.

A future stateful chunk frontend should buffer until 400 samples are available, emit the frame, advance by 160 samples, and retain the 240-sample overlap. Arbitrary chunk boundaries must not reset that state. At an end-of-utterance signal it must reproduce the exact offline tail rule: emit one right-padded frame only when the entire utterance is shorter than 400 samples; otherwise drop the incomplete tail.

The current resampler and STFT wrapper are offline/stateless. A production streaming resampler will need persistent filter state and an explicitly tested delay convention; a chunked frontend is intentionally not implemented in Phase 1B.

## Focused validation and visual sanity

The standard-library test suite is in [`../tests/test_frontend.py`](../tests/test_frontend.py). It covers:

1. no unnecessary resampling at 16 kHz;
2. conversion from a different sample rate;
3. stereo-to-mono behavior;
4. `[T, 40]`, `float32`, finite output and `[1, 40, T]` conversion;
5. exact known lengths with `center=False`;
6. aggregate TRAIN-style normalization to channel mean ≈ 0/std ≈ 1;
7. statistics iteration over supplied TRAIN IDs only;
8. deterministic repeated output;
9. finite silence handling;
10. explicit short-audio right padding;
11. statistics artifact shape and round trip.

Validated test result: **11/11 passed** with Python 3.12.13 and NumPy 2.3.5.

[`../scripts/frontend_sanity.py`](../scripts/frontend_sanity.py) renders waveform, raw log-Mel and normalized log-Mel for one frozen TRAIN positive, one frozen TRAIN ordinary negative, and one held-out confusable sample. Outputs:

- `artifacts/frontend/sanity.png`;
- `artifacts/frontend/sanity_summary.json`.

Validated samples:

- TRAIN positive `farfield:train:355`: 3.762063 s, waveform `[1, 60193]`, raw/normalized log-Mel `[374, 40]`;
- TRAIN ordinary negative `farfield:train:4`: 2.640375 s, waveform `[1, 42246]`, raw/normalized log-Mel `[262, 40]`.

All displayed tensors are finite. The waveform is peak-normalized **for drawing only**; features use untouched samples. The held-out confusable WAV was not already cached, so it was deliberately omitted rather than downloading extra evaluation audio. Each spectrogram panel is percentile-scaled for visibility. This is a transform sanity check only; no class-separability conclusion is made.

## Known limitations

- The local project environment had no PyTorch/torchaudio, so the minimal implementation uses pinned NumPy and returns `float32 numpy.ndarray`. A later model adapter may convert `[T, 40]` to a framework tensor without changing acoustic values.
- A clean audio-cache rebuild depends on expiring Dataset Viewer URLs and its anonymous rate limit. The guarded default CLI handles expiry/retry, but a prolonged HTTP 429 can delay reproduction; the validated artifact was completed with the revision-pinned fallback described above.
- The custom resampler is deterministic and covered by focused duration/shape tests, but frozen TRAIN is entirely 16 kHz. Before production use on other rates, compare its frequency response and streaming state against the chosen deployment resampler.
- Full stateful chunk processing is not implemented; only causal frame boundaries and the required buffer/tail semantics are frozen here.
- Exact floating-point last bits may vary across CPU/FFT implementations despite pinned Python dependencies; config and manifest hashes prevent silent semantic drift.
- Phase 1A still lacks speaker/session/device identifiers, so recording/speaker independence cannot be strengthened by this frontend.

No model, baseline, CNN, augmentation, forced alignment, threshold selection, or training was run.
