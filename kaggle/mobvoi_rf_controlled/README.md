# Kaggle workflow: `mobvoi-rf-controlled-v1`

This workflow runs the same repository code and frozen protocol; it is not a
notebook-specific reimplementation. Attach two Kaggle inputs:

1. a source snapshot containing this repository;
2. the official OpenSLR SLR87 archives plus the pinned Silero JIT used by the
   Phase-0 audit.

Copy the source snapshot to `/kaggle/working/mini-wake-word` so reports and
artifacts are writable. Keep the 17.9 GB audio archive under `/kaggle/input` and
do not duplicate it.

## A. Verify inputs

```bash
cd /kaggle/working/mini-wake-word
python scripts/extract_mobvoi_development_audio.py \
  --archive /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset.tgz \
  --resources-dir /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset_resources \
  --output-dir /kaggle/working/mobvoi-audio \
  --split train \
  --summary-json artifacts/mobvoi_rf_controlled/integrity/train_extraction.json
```

The extractor checks the official byte count and MD5, streams the flat gzip
tar, and extracts only IDs listed in `p_train.json`/`n_train.json`. TEST is not
extracted.

## B. Complete TRAIN-only audit and freeze data/RF decisions

```bash
PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py train-audit \
  --resources-dir /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset_resources \
  --audio-dir /kaggle/working/mobvoi-audio \
  --vad-model /kaggle/input/mobvoi-slr87/silero_vad_76e3dc4.jit
```

Inspect `artifacts/mobvoi_rf_controlled/protocol.json`. If its status is
`STOPPED_BEFORE_GRADIENTS`, stop: the pre-registered RF menu did not pass. Do
not improvise another dilation.

## C. Materialize DEV and build split caches

Only after a valid TRAIN-only RF decision:

```bash
python scripts/extract_mobvoi_development_audio.py \
  --archive /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset.tgz \
  --resources-dir /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset_resources \
  --output-dir /kaggle/working/mobvoi-audio \
  --split dev --skip-md5 \
  --summary-json artifacts/mobvoi_rf_controlled/integrity/dev_extraction.json

PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py prepare-dev \
  --resources-dir /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset_resources \
  --audio-dir /kaggle/working/mobvoi-audio

PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py benchmark-frontend \
  --audio-dir /kaggle/working/mobvoi-audio --utterances 1024

PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py build-cache \
  --split train --audio-dir /kaggle/working/mobvoi-audio

PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py build-cache \
  --split dev --audio-dir /kaggle/working/mobvoi-audio
```

The cache stores raw float16 log-Mel shards once. TRAIN and DEV have separate
provenance; normalization statistics are computed only from TRAIN. No TEST
cache command exists.

## D. Optional reusable cache dataset

After verifying cache summaries and SHA-256 hashes, the directory
`artifacts/mobvoi_rf_controlled/feature_cache/` and
`frontend_stats/train_logmel_stats.npz` may be published as a private Kaggle
Dataset. Keep `protocol.json`, manifests, and cache summaries with it. Do not
publish or materialize TEST features.

## E. RF tests, target-hardware benchmark, and exactly six runs

```bash
PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py rf-tests
PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py finalize --device cuda
PYTHONPATH=src python scripts/run_mobvoi_rf_controlled.py --device cuda
```

`finalize` performs a quality-independent subset benchmark before gradients and
changes protocol status to `READY_FOR_EXACTLY_SIX_RUNS`. The runner has no
arbitrary arm/seed CLI: it executes only ORIGINAL_RF/LONG_RF × 17/29/43 and
resumes interrupted registered runs from their latest 500-step snapshot.

PyTorch deterministic algorithms, deterministic cuDNN settings, and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` are requested. Bitwise identity across
different GPU models, CUDA drivers, or library versions is not claimed.

## F. Export

Export the following from `/kaggle/working/mini-wake-word`:

- `artifacts/mobvoi_rf_controlled/protocol.json`;
- `manifests/`, `frontend_stats/`, `rf_tests/`;
- six best/latest checkpoints;
- `metrics/`, `slices/`, `streaming_benchmark/`;
- the four Mobvoi reports.

Stop after the six DEV runs. Do not evaluate TEST, add seeds, alter RF, tune a
loss, add augmentation, or run hard-negative mining.
