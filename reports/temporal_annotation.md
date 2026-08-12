# Phase 1E human temporal annotation report

Imported at: `2026-08-10T16:11:00.339097+00:00`  
Input CSV: `/Users/mac/Downloads/alisa_temporal_annotations.csv`  
Input SHA-256: `32cd0db2f0933e15c13253532ee6e22c8990365f4b55069d7ae562246c6efe2e`

This report validates human timestamps only. It does not generate frame targets or training labels.

## Status summary

| Split | Total | LABELED | UNCERTAIN | INVALID | UNREVIEWED | Missing CSV rows |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN | 65 | 65 | 0 | 0 | 0 | 0 |
| VALIDATION | 19 | 19 | 0 | 0 | 0 | 0 |

Missing annotations (UNREVIEWED, including absent CSV rows): **0 / 84**.

## Keyword duration statistics

Statistics include valid `LABELED` and `UNCERTAIN` rows; `INVALID` and `UNREVIEWED` are excluded.

| Split | N | Mean | Median | p5 | p95 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 65 | 0.455831 | 0.475000 | 0.253000 | 0.617600 | 0.206000 | 0.717000 |
| VALIDATION | 19 | 0.420053 | 0.418000 | 0.283400 | 0.623200 | 0.170000 | 0.634000 |

![Keyword duration histogram](figures/temporal_keyword_duration_histogram.svg)

## Sanity warnings

Durations below 0.2 s or above 1.2 s are reported but never corrected automatically.

| ID | Split | Duration, s | Status |
|---|---|---:|---|
| `farfield:train:8` | VALIDATION | 0.170000 | LABELED |

## Split-integrity result

The imported IDs are a subset of the frozen TRAIN/VALIDATION positives and have zero intersection with the frozen final positive test and FA-holdout IDs. The FA manifest was read only as an ID-exclusion guard; no FA audio or metadata was loaded. The confusable manifest was not read.
