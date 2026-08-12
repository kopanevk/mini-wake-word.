# Kaggle workflow: `mobvoi-rf-controlled-v2`

This workflow runs the same repository code and frozen protocol; it is not a
notebook-specific reimplementation. Attach three Kaggle inputs:

1. a source snapshot containing this repository;
2. the official OpenSLR SLR87 archive and metadata resources;
3. the immutable v1 output snapshot whose `protocol.json` records
   `STOPPED_BEFORE_GRADIENTS`.

Copy the source snapshot to `/kaggle/working/mini-wake-word` so reports and
artifacts are writable. Keep the 17.9 GB audio archive under `/kaggle/input` and
do not duplicate it.

## Pre-gradient v2 amendment

v1 stopped as `STOPPED_BEFORE_GRADIENTS`: combined TRAIN active-speech p90 was
1372 ms, so its allowed LONG_RF interval was [1542,1772] ms, while the old
candidate menu ended at the programmatically computed 1405 ms span of
`(1,4,12)`. No DEV or TEST input informed this amendment.

v2 changes only the protocol identity/provenance and appends these five fixed
LONG_RF candidates: `(1,4,13)`, `(1,5,13)`, `(1,5,14)`, `(1,5,15)`, and
`(1,5,16)`. The existing RF calculation derives their spans; the deterministic
shortest admissible choice for the frozen v1 p90 is expected to be `(1,5,13)`
at 1565 ms. ORIGINAL_RF, model/frontend, data and splits, representation, loss,
optimizer, fixed-step budget, seeds 17/29/43, metrics, verdicts, and the exact
six-run runner are unchanged. TEST remains sealed.

## A. Restore and amend the stopped v1 protocol

Restore the v1 artifacts into the working tree, including its TRAIN audit,
TRAIN manifest, integrity records, and stopped protocol. Then run the amendment
command against that exact protocol:

```bash
cd /kaggle/working/mini-wake-word
mkdir -p artifacts
cp -a /kaggle/input/mobvoi-rf-v1-stopped/mobvoi_rf_controlled artifacts/

PYTHONPATH=src python scripts/prepare_mobvoi_rf_controlled.py amend-v2 \
  --v1-protocol artifacts/mobvoi_rf_controlled/protocol.json
```

`amend-v2` reads only the v1 JSON protocol. It validates the stopped status,
1372 ms TRAIN p90, [1542,1772] ms bounds, exact old seven-entry RF menu,
ORIGINAL_RF, six-run grid, and sealed-TEST fields. It also verifies that every
frozen source hash except the RF/amendment implementation is unchanged. Before
atomically replacing `protocol.json`, it preserves the original bytes at
`integrity/protocol_v1_stopped_before_gradients.json` and records their SHA-256.
It does not open TRAIN, DEV, or TEST metadata, audio, features, or scores.

Inspect the frozen amendment and selected arm before proceeding:

```bash
jq '{experiment_id,version,amendment,selected_long_rf:.arms.LONG_RF}' \
  artifacts/mobvoi_rf_controlled/protocol.json
```

It must report `version: "v2"`, v1 status `STOPPED_BEFORE_GRADIENTS`, and
LONG_RF dilations `[1,5,13]` with a computed 1565 ms span. Otherwise stop; do
not improvise another dilation. Do not rerun `train-audit` as part of this
amendment: its frozen v1 result is the amendment input.

## B. Restore TRAIN audio without changing the frozen audit

```bash
python scripts/extract_mobvoi_development_audio.py \
  --archive /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset.tgz \
  --resources-dir /kaggle/input/mobvoi-slr87/mobvoi_hotword_dataset_resources \
  --output-dir /kaggle/working/mobvoi-audio \
  --split train \
  --summary-json /tmp/train_extraction_recheck.json
```

The extractor checks the official byte count and MD5, streams the flat gzip
tar, and extracts only IDs listed in `p_train.json`/`n_train.json`. Compare the
recheck with the frozen v1 extraction record; do not overwrite that record.
TEST is not extracted.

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
