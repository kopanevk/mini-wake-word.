#!/usr/bin/env python3
"""Causal context-length occlusion diagnostic for the frozen CLEAN `канал` checkpoints.

Read-only. No gradients, no training, no checkpoint modification. VALIDATION only.
TEST / FINAL_FA_HOLDOUT / PHONETIC_CONFUSABLE are never read as data.

The diagnostic answers one question: how much causal acoustic history does the already
trained model need in order to keep the logit it produced at its own peak output position?
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from miniwakeword.data import load_wav, sha256_file  # noqa: E402
from miniwakeword.evaluation import PostprocessConfig, temporal_logits_to_smoothed_probabilities  # noqa: E402
from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend  # noqa: E402
from miniwakeword.kanal_controlled import TARGET_FORM_SET  # noqa: E402
from miniwakeword.models.baseline import CausalKWSBaseline, compute_receptive_field  # noqa: E402

EXPERIMENT = "kanal-causal-context-occlusion-v1"
SEEDS = (17, 29, 43)
STEM_STRIDE = 2
HOP_MS = 10.0
WIN_MS = 25.0

# Requested context lengths and the achievable frame counts on this frontend grid.
# Keeping the k newest input frames of the causal receptive field retains exactly
# 400 + 160*(k-1) samples = 10*k + 15 ms of acoustic history ending at the output time.
REQUESTED_MS = (100, 150, 200, 250, 300, 400, 500, 605)

# PRE-DECLARED before any result was inspected.
PRIMARY_TOLERANCE = 0.5      # logit drop allowed when defining effective context length
SENSITIVITY_TOLERANCE = 1.0
OLDER_HALF_MS = 305          # nearest achievable point to half of the 605 ms field
SHORT_CONTEXT_MS = 205       # representative "short context" point

# Position-swept control (added after the cumulative sweep; see protocol.position_control).
POSITION_WIDTH = 10          # frames == 100 ms
POSITION_OFFSETS = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49)
DECISION_RULE = {
    "FRAGMENT_SUPPORTED": (
        "TP median effective_context_ms <= 250 AND TP median delta_logit at "
        f"L={OLDER_HALF_MS} ms >= -{PRIMARY_TOLERANCE}"
    ),
    "FULL_CONTEXT_SUPPORTED": (
        "TP median effective_context_ms >= 400 AND TP median delta_logit at "
        f"L={SHORT_CONTEXT_MS} ms <= -{SENSITIVITY_TOLERANCE}"
    ),
    "MIXED": "neither branch holds, or the three seeds disagree on which branch holds",
    "INCONCLUSIVE": "a sanity check fails",
}


def frames_for_ms(target_ms: float, receptive_frames: int) -> int:
    """Smallest frame count k whose retained history (10k + 15 ms) reaches target_ms."""
    for k in range(1, receptive_frames + 1):
        if HOP_MS * k + (WIN_MS - HOP_MS) >= target_ms:
            return k
    return receptive_frames


def retained_ms(k: int) -> float:
    return HOP_MS * k + (WIN_MS - HOP_MS)


def occlude(features: np.ndarray, peak_output: int, keep_frames: int) -> np.ndarray:
    """Zero every input frame older than the retained window (0 == TRAIN mean in log-Mel space)."""
    newest = STEM_STRIDE * peak_output
    start = newest - keep_frames + 1
    masked = np.array(features, dtype=np.float32, copy=True)
    if start > 0:
        masked[:start, :] = 0.0
    return masked


def occlude_window(features: np.ndarray, peak_output: int, offset: int, width: int,
                   receptive_frames: int) -> np.ndarray:
    """Zero a fixed-width window at `offset` frames from the oldest edge of the receptive field.

    Control for the cumulative sweep: the masked area is constant, so any dependence on
    `offset` is a property of the model, not of how much input was replaced.
    """
    oldest = STEM_STRIDE * peak_output - receptive_frames + 1
    start = oldest + offset
    masked = np.array(features, dtype=np.float32, copy=True)
    masked[max(start, 0):max(start + width, 0), :] = 0.0
    return masked


def logit_at(model: CausalKWSBaseline, features: np.ndarray, index: int) -> float:
    inputs = torch.from_numpy(np.ascontiguousarray(features.T)[None, :, :])
    with torch.no_grad():
        return float(model(inputs)[0, 0, index].item())


def full_stream(model: CausalKWSBaseline, features: np.ndarray) -> np.ndarray:
    inputs = torch.from_numpy(np.ascontiguousarray(features.T)[None, :, :])
    lengths = torch.tensor([features.shape[0]], dtype=torch.long)
    with torch.no_grad():
        logits = model(inputs)
        valid = int(model.output_lengths(lengths).item())
    return logits[0, 0, :valid].numpy().astype(np.float32)


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
    }


def line_chart(path: Path, title: str, xs: list[float], series: dict[str, list[float]],
               ylabel: str, bands: dict[str, tuple[list[float], list[float]]] | None = None,
               xlabel: str = "retained causal context L (ms), receptive field = 605 ms") -> None:
    """Minimal dependency-free SVG line chart."""
    width, height = 720, 420
    left, right, top, bottom = 74, 18, 46, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    all_y = [v for values in series.values() for v in values]
    if bands:
        for low, high in bands.values():
            all_y.extend(low + high)
    y_min, y_max = min(all_y + [0.0]), max(all_y + [0.0])
    pad = max(0.25, 0.08 * (y_max - y_min))
    y_min, y_max = y_min - pad, y_max + pad
    x_min, x_max = min(xs), max(xs)

    def px(x: float) -> float:
        return left + plot_w * (x - x_min) / max(x_max - x_min, 1e-9)

    def py(y: float) -> float:
        return top + plot_h * (1.0 - (y - y_min) / max(y_max - y_min, 1e-9))

    colors = ["#1f6feb", "#d1242f", "#1a7f37", "#8250df"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Helvetica,Arial,sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="26" font-size="15" font-weight="600" fill="#1f2328">{title}</text>',
    ]
    for frac in range(6):
        value = y_min + (y_max - y_min) * frac / 5
        y = py(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e6e8eb"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" fill="#57606a">{value:.1f}</text>')
    zero_y = py(0.0)
    parts.append(f'<line x1="{left}" y1="{zero_y:.1f}" x2="{left+plot_w}" y2="{zero_y:.1f}" stroke="#8c959f" stroke-dasharray="4 3"/>')
    for x in xs:
        parts.append(f'<line x1="{px(x):.1f}" y1="{top}" x2="{px(x):.1f}" y2="{top+plot_h}" stroke="#f2f4f6"/>')
        parts.append(f'<text x="{px(x):.1f}" y="{top+plot_h+20}" text-anchor="middle" fill="#57606a">{int(x)}</text>')
    parts.append(f'<text x="{left+plot_w/2:.0f}" y="{height-16}" text-anchor="middle" fill="#1f2328">'
                 f'{xlabel}</text>')
    parts.append(f'<text x="18" y="{top+plot_h/2:.0f}" text-anchor="middle" fill="#1f2328" '
                 f'transform="rotate(-90 18 {top+plot_h/2:.0f})">{ylabel}</text>')
    if bands:
        for index, (name, (low, high)) in enumerate(bands.items()):
            color = colors[index % len(colors)]
            pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, high))
            pts += " " + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(reversed(xs), reversed(low)))
            parts.append(f'<polygon points="{pts}" fill="{color}" fill-opacity="0.10"/>')
    for index, (name, values) in enumerate(series.items()):
        color = colors[index % len(colors)]
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, values))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for x, y in zip(xs, values):
            parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" fill="{color}"/>')
        parts.append(f'<rect x="{left+12+index*168}" y="{top+8}" width="11" height="11" fill="{color}"/>')
        parts.append(f'<text x="{left+29+index*168}" y="{top+18}" fill="#1f2328">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-cache", type=Path, default=ROOT / "cache" / "frontend_audio")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "causal_context_occlusion")
    parser.add_argument("--other-fp-top", type=int, default=50)
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)

    receptive = compute_receptive_field()
    receptive_frames = int(receptive["input_frames"])
    keep_grid = []
    for requested in REQUESTED_MS:
        k = frames_for_ms(requested, receptive_frames)
        keep_grid.append({"requested_ms": requested, "keep_frames": k, "exact_ms": retained_ms(k)})
    keep_frames_list = [entry["keep_frames"] for entry in keep_grid]
    exact_ms_list = [entry["exact_ms"] for entry in keep_grid]

    split_dir = ROOT / "artifacts" / "kanal_controlled" / "splits"
    rows = [json.loads(line) for line in (split_dir / "development_validation.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = {seed: ROOT / f"artifacts/kanal_controlled/clean/checkpoints/seed_{seed}.pt" for seed in SEEDS}
    checkpoint_sha_before = {seed: sha256_file(path) for seed, path in checkpoints.items()}

    protocol = {
        "experiment": EXPERIMENT,
        "scope": "read-only diagnostic on frozen CLEAN checkpoints; VALIDATION only",
        "declared_before_results": True,
        "no_training": True,
        "sealed_sets_untouched": ["TEST", "FINAL_FA_HOLDOUT", "PHONETIC_CONFUSABLE"],
        "seeds": list(SEEDS),
        "receptive_field": {
            "input_frames": receptive_frames,
            "waveform_ms": 25.0 + (receptive_frames - 1) * 10.0,
            "output_stride_frames": int(receptive["output_stride_frames"]),
            "output_rate_hz": 50.0,
            "output_score_time_seconds": "t(j) = 0.025 + 0.020*j",
            "newest_input_frame_of_output_j": "2*j",
        },
        "context_grid": {
            "relation": "keeping the k newest input frames retains 10*k + 15 ms of causal history",
            "selection_rule": "smallest achievable L >= requested",
            "points": keep_grid,
        },
        "occlusion": {
            "domain": "TRAIN-normalized log-Mel features",
            "baseline_value": 0.0,
            "baseline_meaning": "TRAIN mean in log-Mel space (frozen TRAIN normalization statistics)",
            "masked_region": "every input frame strictly older than the retained window",
            "future_frames_used": False,
            "mask_optimized": False,
            "noise_mask": False,
            "validation_statistics_used": False,
        },
        "peak_selection": "argmax raw temporal logit over valid outputs of the unmodified full-context pass, per seed",
        "metric": {
            "primary": "delta_logit(L) = occluded_logit(L) - original_logit",
            "probability_view": "sigmoid only, for visualization",
            "ratios_of_probabilities": False,
        },
        "effective_context_length": {
            "definition": "smallest L on the grid with original_logit - occluded_logit(L) <= tolerance",
            "primary_tolerance_logit": PRIMARY_TOLERANCE,
            "sensitivity_tolerance_logit": SENSITIVITY_TOLERANCE,
            "note": "diagnostic quantity only; not a claim about the physical receptive field",
        },
        "groups": {
            "TP": "all VALIDATION positives (target family genuinely present)",
            "TELEKANAL": "all VALIDATION negatives containing the token 'телеканал'",
            "OTHER_FP": f"top-{args.other_fp_top} VALIDATION negatives by max smoothed probability, per seed, "
                        f"excluding any token containing 'канал'",
        },
        "decision_rule": DECISION_RULE,
        "position_control": {
            "declared_before_results": False,
            "reason": "added after the cumulative sweep, to rule out the confound that a mean-valued "
                      "mask suppresses the output wherever it is placed rather than because specific "
                      "acoustic history was removed",
            "method": f"zero a fixed {POSITION_WIDTH}-frame ({POSITION_WIDTH * 10} ms) window at varying "
                      "offsets from the oldest edge of the receptive field; masked area is constant",
            "offsets_frames": list(POSITION_OFFSETS),
            "status": "control only; it does not feed the pre-declared decision rule",
        },
        "frozen_input_sha256": {
            **{f"clean/checkpoints/seed_{seed}.pt": sha for seed, sha in checkpoint_sha_before.items()},
            "splits/development_validation.jsonl": sha256_file(split_dir / "development_validation.jsonl"),
            "frontend_stats/train_logmel_stats.npz": sha256_file(
                ROOT / "artifacts/kanal_controlled/frontend_stats/train_logmel_stats.npz"),
            "src/miniwakeword/models/baseline.py": sha256_file(ROOT / "src/miniwakeword/models/baseline.py"),
            "src/miniwakeword/frontend.py": sha256_file(ROOT / "src/miniwakeword/frontend.py"),
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                    "device": "cpu"},
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"protocol written; context grid ms = {exact_ms_list}", flush=True)

    stats = FrontendStats.load(ROOT / "artifacts/kanal_controlled/frontend_stats/train_logmel_stats.npz", FrontendConfig())
    frontend = LogMelFrontend(FrontendConfig(), stats)
    post = PostprocessConfig()

    features: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    for row in rows:
        uid = str(row["utterance_id"])
        waveform, sample_rate = load_wav(args.audio_cache / str(row["split"]) / f"{int(row['row_index']):06d}.wav")
        if sample_rate != 16_000:
            raise RuntimeError(f"{uid}: unexpected sample rate {sample_rate}")
        features[uid] = frontend(waveform, 16_000, normalize=True)
        info[uid] = {
            "label": int(row["label"]),
            "duration": float(row["duration"]),
            "transcript": row.get("normalized_transcription", ""),
            "tokens": list(row.get("tokens", [])),
            "target_position": row.get("target_position", "none"),
        }
    print(f"featurized {len(features)} VALIDATION utterances", flush=True)

    def embedded(uid: str) -> bool:
        return any("канал" in token and token not in TARGET_FORM_SET for token in info[uid]["tokens"])

    positives = sorted(u for u in info if info[u]["label"] == 1)
    negatives = sorted(u for u in info if info[u]["label"] == 0)
    telekanal = sorted(u for u in negatives if embedded(u))
    for uid in negatives:
        if set(info[uid]["tokens"]) & TARGET_FORM_SET:
            raise RuntimeError(f"{uid}: negative carries an exact target form")

    sanity: dict[str, object] = {}
    per_example: list[dict] = []
    position_rows: list[dict] = []

    for seed in SEEDS:
        payload = torch.load(checkpoints[seed], map_location="cpu", weights_only=False)
        model = CausalKWSBaseline()
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        streams = {uid: full_stream(model, features[uid]) for uid in features}
        smoothed_max = {uid: float(temporal_logits_to_smoothed_probabilities(streams[uid], post).max()) for uid in features}
        other_fp = sorted((u for u in negatives if not embedded(u)), key=lambda u: -smoothed_max[u])[:args.other_fp_top]
        groups = {"TP": positives, "TELEKANAL": telekanal, "OTHER_FP": other_fp}
        selected = sorted({uid for members in groups.values() for uid in members})
        if len(selected) != len(positives) + len(telekanal) + len(other_fp):
            raise RuntimeError("group membership is not disjoint")

        # ---- sanity checks, this seed ----
        probe = positives[0]
        peak_probe = int(streams[probe].argmax())
        original_probe = float(streams[probe][peak_probe])
        checks = {}
        # A. full receptive field reproduces the original logit
        full_rf = logit_at(model, occlude(features[probe], peak_probe, receptive_frames), peak_probe)
        checks["A_full_rf_matches_original"] = {"original": original_probe, "occluded": full_rf,
                                                "abs_diff": abs(full_rf - original_probe)}
        # B. masking strictly outside the receptive field changes nothing
        outside = np.array(features[probe], copy=True)
        cut = STEM_STRIDE * peak_probe - receptive_frames + 1
        if cut > 0:
            outside[:cut, :] = 0.0
        checks["B_mask_outside_rf_no_change"] = {"abs_diff": abs(logit_at(model, outside, peak_probe) - original_probe)}
        # C. future frames cannot influence the tested output
        future = np.array(features[probe], copy=True)
        newest = STEM_STRIDE * peak_probe
        if newest + 1 < future.shape[0]:
            future[newest + 1:, :] = 7.5
        checks["C_future_frames_no_influence"] = {
            "frames_overwritten": int(max(0, future.shape[0] - newest - 1)),
            "abs_diff": abs(logit_at(model, future, peak_probe) - original_probe),
        }
        # D. no padding involved: single-utterance batches, peak inside the valid region
        checks["D_peak_inside_valid_region"] = {
            "violations": sum(1 for uid in selected if not 0 <= int(streams[uid].argmax()) < streams[uid].size)
        }
        # E. determinism
        checks["E_repeat_identical"] = {
            "abs_diff": abs(logit_at(model, occlude(features[probe], peak_probe, 19), peak_probe)
                            - logit_at(model, occlude(features[probe], peak_probe, 19), peak_probe))
        }
        # occlusion must not touch frames inside the retained window
        keep = 19
        masked = occlude(features[probe], peak_probe, keep)
        start = STEM_STRIDE * peak_probe - keep + 1
        untouched = np.array_equal(masked[max(start, 0):], features[probe][max(start, 0):])
        older_zeroed = bool(start <= 0 or np.all(masked[:start] == 0.0))
        checks["F_retained_window_untouched"] = {"untouched": bool(untouched), "older_frames_zeroed": older_zeroed}
        sanity[f"seed_{seed}"] = checks

        # ---- sweep ----
        for group, members in groups.items():
            for uid in members:
                stream = streams[uid]
                peak = int(stream.argmax())
                original = float(stream[peak])
                record = {
                    "seed": seed, "group": group, "utterance_id": uid, "label": info[uid]["label"],
                    "duration_seconds": round(info[uid]["duration"], 6),
                    "peak_output_index": peak,
                    "peak_time_seconds": round(0.025 + 0.020 * peak, 6),
                    "available_history_ms": round(min(retained_ms(receptive_frames),
                                                      retained_ms(STEM_STRIDE * peak + 1)), 1),
                    "original_logit": round(original, 6),
                    "original_probability": round(float(1.0 / (1.0 + np.exp(-original))), 6),
                    "transcript": info[uid]["transcript"],
                }
                deltas = []
                for entry, keep_frames in zip(keep_grid, keep_frames_list):
                    value = logit_at(model, occlude(features[uid], peak, keep_frames), peak)
                    delta = value - original
                    deltas.append(delta)
                    record[f"logit_L{int(entry['exact_ms'])}"] = round(value, 6)
                    record[f"delta_L{int(entry['exact_ms'])}"] = round(delta, 6)
                for tolerance, key in ((PRIMARY_TOLERANCE, "effective_context_ms_tol0_5"),
                                       (SENSITIVITY_TOLERANCE, "effective_context_ms_tol1_0")):
                    hit = next((ms for ms, delta in zip(exact_ms_list, deltas) if -delta <= tolerance), None)
                    record[key] = hit if hit is not None else exact_ms_list[-1]
                per_example.append(record)

                # position-swept control: constant masked area, varying placement
                if STEM_STRIDE * peak - receptive_frames + 1 >= 0:
                    entry = {"seed": seed, "group": group, "utterance_id": uid,
                             "original_logit": round(original, 6)}
                    for offset in POSITION_OFFSETS:
                        masked_input = occlude_window(features[uid], peak, offset, POSITION_WIDTH, receptive_frames)
                        entry[f"delta_off{offset}"] = round(logit_at(model, masked_input, peak) - original, 6)
                    entry["fully_inside_utterance"] = True
                    position_rows.append(entry)
        print(f"seed {seed}: swept {len(selected)} utterances "
              f"(TP {len(positives)} / TELEKANAL {len(telekanal)} / OTHER_FP {len(other_fp)})", flush=True)

    checkpoint_sha_after = {seed: sha256_file(path) for seed, path in checkpoints.items()}
    sanity["G_checkpoints_unchanged"] = {
        "unchanged": checkpoint_sha_before == checkpoint_sha_after,
        "sha256": checkpoint_sha_after,
    }

    fieldnames = list(per_example[0].keys())
    with (args.out / "per_example.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_example)
    with (args.out / "position_profile.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(position_rows[0].keys()))
        writer.writeheader()
        writer.writerows(position_rows)

    # ---- aggregation ----
    def subset(group: str, seed: int | None = None, predicate=None) -> list[dict]:
        return [r for r in per_example
                if r["group"] == group and (seed is None or r["seed"] == seed)
                and (predicate is None or predicate(r))]

    summary: dict[str, object] = {
        "experiment": EXPERIMENT,
        "context_grid_ms": exact_ms_list,
        "sanity_checks": sanity,
        "group_sizes": {g: {"per_seed": len(subset(g, SEEDS[0])), "rows": len(subset(g))}
                        for g in ("TP", "TELEKANAL", "OTHER_FP")},
        "curves": {},
        "effective_context": {},
        "per_seed_effective_context": {},
    }
    for group in ("TP", "TELEKANAL", "OTHER_FP"):
        rows_g = subset(group)
        curve = {}
        for ms in exact_ms_list:
            deltas = [r[f"delta_L{int(ms)}"] for r in rows_g]
            entry = quantiles(deltas)
            entry["fraction_drop_gt_0_5"] = float(np.mean([d < -0.5 for d in deltas]))
            entry["fraction_drop_gt_1_0"] = float(np.mean([d < -1.0 for d in deltas]))
            entry["fraction_drop_gt_2_0"] = float(np.mean([d < -2.0 for d in deltas]))
            curve[str(int(ms))] = entry
        summary["curves"][group] = curve
        summary["effective_context"][group] = {
            "tol_0_5": quantiles([r["effective_context_ms_tol0_5"] for r in rows_g]),
            "tol_1_0": quantiles([r["effective_context_ms_tol1_0"] for r in rows_g]),
        }
        summary["per_seed_effective_context"][group] = {
            str(seed): quantiles([r["effective_context_ms_tol0_5"] for r in subset(group, seed)]) for seed in SEEDS
        }

    # position-swept control aggregation; offset o masks history
    # [t - (58-o)*10 ms, t - (58-o-9)*10 ms] before the output time t
    summary["position_control"] = {
        "width_frames": POSITION_WIDTH,
        "width_ms": POSITION_WIDTH * 10,
        "offsets": {},
    }
    for group in ("TP", "TELEKANAL", "OTHER_FP"):
        rows_g = [r for r in position_rows if r["group"] == group]
        profile = {}
        for offset in POSITION_OFFSETS:
            deltas = [r[f"delta_off{offset}"] for r in rows_g]
            profile[str(offset)] = {
                **quantiles(deltas),
                "history_window_ms_before_peak": [
                    round((receptive_frames - 1 - offset) * 10.0, 1),
                    round((receptive_frames - 1 - offset - (POSITION_WIDTH - 1)) * 10.0, 1),
                ],
            }
        summary["position_control"]["offsets"][group] = profile
    tp_profile = summary["position_control"]["offsets"]["TP"]
    newest_effect = tp_profile[str(POSITION_OFFSETS[-1])]["median"]
    worst_offset = min(POSITION_OFFSETS, key=lambda o: tp_profile[str(o)]["median"])
    summary["position_control"]["mask_is_not_a_generic_artifact"] = {
        "tp_median_delta_masking_newest_100ms": newest_effect,
        "tp_worst_offset": worst_offset,
        "tp_median_delta_at_worst_offset": tp_profile[str(worst_offset)]["median"],
        "conclusion": "position-dependent" if abs(newest_effect) < 1.0 else "possibly-uniform",
    }

    tp_detected = {}
    for name, predicate in (("detected", lambda r: r["original_probability"] >= 0.5),
                            ("low_scoring", lambda r: r["original_probability"] < 0.5)):
        rows_g = subset("TP", predicate=predicate)
        if rows_g:
            tp_detected[name] = {
                "n": len(rows_g),
                "effective_context_tol_0_5": quantiles([r["effective_context_ms_tol0_5"] for r in rows_g]),
                "median_delta_at_205": float(np.median([r["delta_L205"] for r in rows_g])),
                "median_delta_at_305": float(np.median([r["delta_L305"] for r in rows_g])),
            }
    summary["tp_split_by_original_score"] = tp_detected

    tp_median = summary["effective_context"]["TP"]["tol_0_5"]["median"]
    tp_at_older_half = summary["curves"]["TP"][str(OLDER_HALF_MS)]["median"]
    tp_at_short = summary["curves"]["TP"][str(SHORT_CONTEXT_MS)]["median"]
    per_seed_median = {seed: float(np.median([r["effective_context_ms_tol0_5"] for r in subset("TP", seed)]))
                       for seed in SEEDS}

    def branch(median_value: float, older_half: float, short: float) -> str:
        if median_value <= 250 and older_half >= -PRIMARY_TOLERANCE:
            return "FRAGMENT_SUPPORTED"
        if median_value >= 400 and short <= -SENSITIVITY_TOLERANCE:
            return "FULL_CONTEXT_SUPPORTED"
        return "MIXED"

    seed_branches = {
        seed: branch(per_seed_median[seed],
                     float(np.median([r[f"delta_L{OLDER_HALF_MS}"] for r in subset("TP", seed)])),
                     float(np.median([r[f"delta_L{SHORT_CONTEXT_MS}"] for r in subset("TP", seed)])))
        for seed in SEEDS
    }
    sanity_ok = (
        sanity["G_checkpoints_unchanged"]["unchanged"]
        and all(c["A_full_rf_matches_original"]["abs_diff"] < 1e-4 for c in
                (sanity[f"seed_{s}"] for s in SEEDS))
        and all(c["B_mask_outside_rf_no_change"]["abs_diff"] < 1e-4 for c in
                (sanity[f"seed_{s}"] for s in SEEDS))
        and all(c["C_future_frames_no_influence"]["abs_diff"] < 1e-6 for c in
                (sanity[f"seed_{s}"] for s in SEEDS))
        and all(c["D_peak_inside_valid_region"]["violations"] == 0 for c in
                (sanity[f"seed_{s}"] for s in SEEDS))
        and all(c["F_retained_window_untouched"]["untouched"] for c in (sanity[f"seed_{s}"] for s in SEEDS))
    )
    pooled = branch(tp_median, tp_at_older_half, tp_at_short)
    verdict = "INCONCLUSIVE" if not sanity_ok else (pooled if len(set(seed_branches.values())) == 1 else "MIXED")
    summary["verdict_inputs"] = {
        "tp_median_effective_context_ms": tp_median,
        "tp_median_delta_at_older_half": tp_at_older_half,
        "tp_median_delta_at_short_context": tp_at_short,
        "per_seed_tp_median_effective_context_ms": per_seed_median,
        "per_seed_branch": seed_branches,
        "sanity_ok": bool(sanity_ok),
    }
    summary["verdict"] = verdict
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for group, filename, title in (
        ("TP", "tp_curve.svg", "TRUE POSITIVES — causal context retention (all 57 VALIDATION positives × 3 seeds)"),
        ("TELEKANAL", "telekanal_curve.svg", "«телеканал» NEGATIVES — causal context retention (30 × 3 seeds)"),
        ("OTHER_FP", "other_fp_curve.svg", "OTHER HIGH-SCORING NEGATIVES — causal context retention (top-50 × 3 seeds)"),
    ):
        curve = summary["curves"][group]
        median = [curve[str(int(ms))]["median"] for ms in exact_ms_list]
        low = [curve[str(int(ms))]["p25"] for ms in exact_ms_list]
        high = [curve[str(int(ms))]["p75"] for ms in exact_ms_list]
        line_chart(args.out / filename, title, list(exact_ms_list),
                   {"median delta_logit": median}, "delta_logit  (occluded − original)",
                   bands={"median delta_logit": (low, high)})
    overlay_median = {
        f"{g} median": [summary["curves"][g][str(int(ms))]["median"] for ms in exact_ms_list]
        for g in ("TP", "TELEKANAL", "OTHER_FP")
    }
    line_chart(args.out / "group_comparison.svg", "Group comparison — median delta_logit vs retained causal context",
               list(exact_ms_list), overlay_median, "delta_logit  (occluded − original)")

    centres = [round((receptive_frames - 1 - o - (POSITION_WIDTH - 1) / 2) * 10.0, 1) for o in POSITION_OFFSETS]
    position_series = {
        f"{g} median": [summary["position_control"]["offsets"][g][str(o)]["median"] for o in POSITION_OFFSETS]
        for g in ("TP", "TELEKANAL", "OTHER_FP")
    }
    line_chart(args.out / "position_profile.svg",
               f"CONTROL — constant {POSITION_WIDTH * 10} ms mask swept across the receptive field",
               centres, position_series, "delta_logit  (occluded − original)",
               xlabel="mask centre (ms before the peak output time) — older left, newer right")

    print(f"\nVERDICT: {verdict}")
    print(f"TP median effective context (tol 0.5) = {tp_median:.0f} ms; per seed {per_seed_median}")
    for group in ("TP", "TELEKANAL", "OTHER_FP"):
        line = "  ".join(f"{int(ms)}:{summary['curves'][group][str(int(ms))]['median']:+.2f}" for ms in exact_ms_list)
        print(f"  {group:10s} median delta_logit  {line}")
    print("\nCONTROL — constant 100 ms mask, swept by offset (ms before peak, window centre):")
    print("  offset_ms  " + "".join(f"{c:>8.0f}" for c in centres))
    for group in ("TP", "TELEKANAL", "OTHER_FP"):
        line = "".join(f"{summary['position_control']['offsets'][group][str(o)]['median']:>8.2f}"
                       for o in POSITION_OFFSETS)
        print(f"  {group:10s}{line}")
    print(f"  mask artifact check: {summary['position_control']['mask_is_not_a_generic_artifact']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
