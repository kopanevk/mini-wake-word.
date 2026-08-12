# Mobvoi same-model validation

Status: **NOT RUN — STOPPED AT PHASE B**  
Phase-0 verdict: **`STOP_RF_OR_DATA_MISMATCH`**  
TEST SEALED: **YES**

The requested controlled TRAIN/DEV experiment was not started. The Phase-0 audit found that neither target's median estimated active-speech duration fits the frozen 605 ms single-output receptive field:

| Target | Active-speech proxy p25 | Median | RF |
|---|---:|---:|---:|
| HiXiaowen | 764 ms | 924 ms | 605 ms |
| NihaoWenwen | 892 ms | 1,020 ms | 605 ms |

This remained true across VAD threshold sensitivity checks and an all-clips energy-span proxy. Per the required workflow, Phase C integration, Phase D compute freezing, and Phase E gradients were not authorized.

Consequently:

- selected target: none;
- compute protocol: not frozen;
- seed 17/29/43 results: not run;
- DEV max-frame ROC AUC / DET / FRR at 1 FA/h: not measured;
- distance/noise model slices: not measured;
- exact DEV negative hours: not measured because the full archive was not needed after STOP;
- TEST thresholds, scores, and slices: not read;
- old Golos/Alice/`канал` CLEAN/HARD/AUG artifacts: unchanged.

The full evidence and audit limitations are in [`mobvoi_phase0_audit.md`](mobvoi_phase0_audit.md). The stopped machine-readable protocol is in [`artifacts/mobvoi/protocol.json`](../artifacts/mobvoi/protocol.json).
