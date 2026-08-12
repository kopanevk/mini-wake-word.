from __future__ import annotations

import unittest
from pathlib import Path
import tempfile
import wave

import torch
import numpy as np

from miniwakeword.evaluation import PostprocessConfig
from miniwakeword.frontend import FrontendConfig, FrontendStats
from miniwakeword.kanal_controlled import write_jsonl
from miniwakeword.mobvoi_cache import (
    FeatureCache,
    RepresentationConfig,
    build_feature_cache,
    represent_waveform,
)
from miniwakeword.mobvoi_data import (
    _segments_from_probabilities,
    boundary_features,
    development_manifest_rows,
)
from miniwakeword.mobvoi_metrics import (
    MobvoiInferenceRecord,
    canonical_mobvoi_metrics,
    max_frame_roc_auc,
    select_canonical_threshold,
    select_project_threshold,
)
from miniwakeword.mobvoi_rf_controlled import (
    BoundaryAuditConfig,
    MobvoiModelConfig,
    MobvoiTrainingConfig,
    NoValidRFSchedule,
    ORIGINAL_DILATIONS,
    RFControlledCausalKWS,
    RF_MENU,
    analytical_input_frames,
    causal_perturbation_checks,
    duration_diagnostic_partition,
    empirical_input_support,
    fixed_window_ms_from_train_positive_durations,
    input_lag_support,
    model_arm_summary,
    schedule_is_gap_free,
    select_long_rf_schedule,
    waveform_span_ms,
)
from miniwakeword.mobvoi_training import FixedBalancedSampler, classify_run_health


class MobvoiRFControlledTests(unittest.TestCase):
    @staticmethod
    def _record(
        utterance_id: str,
        label: int,
        duration: float,
        logits: list[float],
        keyword_id: int | None = None,
    ) -> MobvoiInferenceRecord:
        return MobvoiInferenceRecord(
            utterance_id=utterance_id,
            label=label,
            keyword_id=(-1 if label == 0 else 0) if keyword_id is None else keyword_id,
            duration_seconds=duration,
            pooled_logit=float(np.mean(logits)),
            temporal_logits=np.asarray(logits, dtype=np.float32),
        )

    def test_arm_architecture_and_compute_are_exactly_equal(self) -> None:
        original = model_arm_summary(ORIGINAL_DILATIONS)
        for dilations, _ in RF_MENU:
            long_arm = model_arm_summary(dilations)
            self.assertEqual(original["parameter_count"], 40_561)
            self.assertEqual(long_arm["parameter_count"], 40_561)
            self.assertEqual(original["raw_fp32_parameter_bytes"], 162_244)
            self.assertEqual(long_arm["raw_fp32_parameter_bytes"], 162_244)
            self.assertEqual(original["macs_per_second"], 2_018_400)
            self.assertEqual(long_arm["macs_per_second"], 2_018_400)

    def test_declared_rf_menu_matches_programmatic_rf(self) -> None:
        self.assertEqual(analytical_input_frames(ORIGINAL_DILATIONS), 59)
        self.assertEqual(waveform_span_ms(ORIGINAL_DILATIONS), 605.0)
        for dilations, declared_ms in RF_MENU:
            self.assertEqual(waveform_span_ms(dilations), declared_ms)

    def test_every_registered_schedule_is_gap_free(self) -> None:
        for dilations in (ORIGINAL_DILATIONS, *(item[0] for item in RF_MENU)):
            support = input_lag_support(dilations)
            self.assertTrue(schedule_is_gap_free(dilations))
            self.assertEqual(support, frozenset(range(analytical_input_frames(dilations))))
        self.assertFalse(schedule_is_gap_free((2, 4, 8)))
        with self.assertRaises(ValueError):
            MobvoiModelConfig(block_dilations=(2, 4, 8))  # type: ignore[arg-type]

    def test_analytical_rf_equals_empirical_rf_without_holes(self) -> None:
        for dilations in (ORIGINAL_DILATIONS, *(item[0] for item in RF_MENU)):
            model = RFControlledCausalKWS(MobvoiModelConfig(block_dilations=dilations))
            empirical = empirical_input_support(model)
            self.assertEqual(empirical, input_lag_support(dilations))

    def test_future_and_outside_rf_frames_cannot_influence_current_output(self) -> None:
        torch.manual_seed(91)
        for dilations in (ORIGINAL_DILATIONS, (1, 3, 9), (1, 4, 12)):
            model = RFControlledCausalKWS(
                MobvoiModelConfig(block_dilations=dilations)
            ).eval()
            result = causal_perturbation_checks(model)
            self.assertEqual(result["outside_rf_past_max_abs_difference"], 0.0)
            self.assertEqual(result["future_max_abs_difference"], 0.0)
            self.assertFalse(result["outside_rf_influence"])
            self.assertFalse(result["future_influence"])

    def test_cached_streaming_matches_offline_with_stride_two_alignment(self) -> None:
        torch.manual_seed(23)
        for dilations in (ORIGINAL_DILATIONS, *(item[0] for item in RF_MENU)):
            model = RFControlledCausalKWS(
                MobvoiModelConfig(block_dilations=dilations)
            ).eval()
            for frames in (1, 2, 3, 58, 59, 60, 117):
                inputs = torch.randn(2, 40, frames)
                with torch.no_grad():
                    offline = model(inputs)
                    streaming = model.streaming_forward(inputs)
                self.assertEqual(streaming.shape, offline.shape)
                torch.testing.assert_close(streaming, offline, rtol=1e-5, atol=1e-5)

    def test_streaming_cache_size_reflects_rf_but_not_compute(self) -> None:
        original = model_arm_summary(ORIGINAL_DILATIONS)
        long_arm = model_arm_summary((1, 3, 9))
        self.assertEqual(original["streaming_cache_fp32_bytes"], 5_696)
        self.assertEqual(long_arm["streaming_cache_fp32_bytes"], 10_304)
        self.assertEqual(original["macs_per_second"], long_arm["macs_per_second"])

    def test_long_rf_selection_uses_bounds_and_minimal_candidate(self) -> None:
        selected = select_long_rf_schedule(0.900)
        self.assertEqual(selected["chosen_dilations"], [1, 3, 9])
        self.assertEqual(selected["lower_bound_ms"], 1_070.0)
        with self.assertRaises(NoValidRFSchedule) as stopped:
            select_long_rf_schedule(1.350)
        self.assertEqual(len(stopped.exception.decision["candidate_menu"]), len(RF_MENU))
        self.assertFalse(
            any(
                candidate["passes_bounds"]
                for candidate in stopped.exception.decision["candidate_menu"]
            )
        )

    def test_boundary_decisions_are_deterministic_and_frozen(self) -> None:
        self.assertEqual(MobvoiTrainingConfig().warmup_steps, 750)
        self.assertEqual(BoundaryAuditConfig().duration_auc_trigger, 0.70)
        self.assertEqual(
            duration_diagnostic_partition("abc"), duration_diagnostic_partition("abc")
        )
        self.assertEqual(
            fixed_window_ms_from_train_positive_durations([1.7, 1.8, 2.2, 2.49]),
            2_500,
        )

    def test_boundary_features_are_finite_and_test_manifest_is_forbidden(self) -> None:
        features = boundary_features(np.zeros(16_000, dtype=np.float32))
        self.assertTrue(all(np.isfinite(float(value)) for value in features.values()))
        self.assertEqual(features["leading_silence_seconds"], 1.0)
        self.assertEqual(features["trailing_silence_seconds"], 1.0)
        with self.assertRaises(ValueError):
            development_manifest_rows("test", [], [], "/tmp")

    def test_vad_probability_hysteresis_and_padding_are_deterministic(self) -> None:
        probabilities = [0.01] * 5 + [0.9] * 12 + [0.01] * 5
        first = _segments_from_probabilities(probabilities, 22 * 512)
        second = _segments_from_probabilities(probabilities, 22 * 512)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)
        start, end = first[0]
        self.assertLess(start, 5 * 512)
        self.assertGreater(end, 17 * 512)

    def test_fixed_representation_is_end_anchored_for_both_classes(self) -> None:
        config = RepresentationConfig("fixed_end_anchored", 2_000)
        short = np.arange(16_000, dtype=np.float32)
        represented = represent_waveform(short, config)
        self.assertEqual(represented.shape, (32_000,))
        np.testing.assert_array_equal(represented[-16_000:], short)
        np.testing.assert_array_equal(represented[:16_000], 0.0)
        long = np.arange(40_000, dtype=np.float32)
        np.testing.assert_array_equal(represent_waveform(long, config), long[-32_000:])

    def test_train_and_dev_feature_caches_are_separate_and_train_normalized(self) -> None:
        generator = np.random.default_rng(55)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio"
            audio.mkdir()

            def write_wav(name: str, values: np.ndarray) -> None:
                pcm = np.asarray(np.clip(values, -1.0, 1.0) * 32767, dtype="<i2")
                with wave.open(str(audio / name), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(16_000)
                    handle.writeframes(pcm.tobytes())

            manifests: dict[str, Path] = {}
            for split, count in (("train", 3), ("dev", 2)):
                rows = []
                for index in range(count):
                    name = f"{split}-{index}.wav"
                    values = generator.normal(0, 0.1 + index * 0.01, 16_000 + index * 800).astype(
                        np.float32
                    )
                    write_wav(name, values)
                    rows.append(
                        {
                            "utterance_id": f"{split}-{index}",
                            "source_split": split,
                            "audio_filename": name,
                            "frame_count": len(values),
                            "label": index % 2,
                            "keyword_id": 0 if index % 2 else -1,
                            "duration_seconds": len(values) / 16_000,
                        }
                    )
                path = root / f"{split}.jsonl"
                write_jsonl(path, rows)
                manifests[split] = path

            representation = RepresentationConfig("fixed_end_anchored", 2_000)
            cache_root = root / "cache"
            train_summary = build_feature_cache(
                split="train",
                manifest_path=manifests["train"],
                audio_dir=audio,
                output_dir=cache_root,
                representation=representation,
                shard_mib=1,
            )
            stats_path = root / "frontend_stats" / "train_logmel_stats.npz"
            dev_summary = build_feature_cache(
                split="dev",
                manifest_path=manifests["dev"],
                audio_dir=audio,
                output_dir=cache_root,
                representation=representation,
                train_stats_path=stats_path,
                shard_mib=1,
            )
            stats = FrontendStats.load(stats_path, FrontendConfig())
            cache = FeatureCache(cache_root, "dev", stats)
            features = cache.features(0)
            self.assertEqual(features.shape[1], 40)
            self.assertTrue(np.all(np.isfinite(features)))
            self.assertEqual(train_summary["split"], "train")
            self.assertEqual(dev_summary["split"], "dev")
            self.assertFalse(train_summary["test_materialized"])
            self.assertFalse(dev_summary["test_materialized"])
            with self.assertRaises(ValueError):
                FeatureCache(cache_root, "test", stats)

    def test_fixed_step_sampler_is_balanced_deterministic_and_resumable(self) -> None:
        labels = [1] * 64 + [0] * 96
        first = FixedBalancedSampler(labels, 17)
        second = FixedBalancedSampler(labels, 17)
        for _ in range(5):
            left = first.next_batch()
            right = second.next_batch()
            np.testing.assert_array_equal(left, right)
            selected = np.asarray(labels)[left]
            self.assertEqual(int(selected.sum()), 32)
            self.assertEqual(int((selected == 0).sum()), 32)
        state = first.state_dict()
        resumed = FixedBalancedSampler(labels, 17)
        resumed.load_state_dict(state)
        np.testing.assert_array_equal(first.next_batch(), resumed.next_batch())

    def test_run_health_boundary_is_strict_and_predeclared(self) -> None:
        self.assertEqual(classify_run_health(0.649999)["status"], "HEALTHY")
        self.assertEqual(classify_run_health(0.65)["status"], "DEGENERATE")

    def test_canonical_metric_counts_at_most_one_fp_per_negative_utterance(self) -> None:
        records = [
            self._record("p0", 1, 1.0, [-4.0, 4.0], 0),
            self._record("p1", 1, 1.0, [-4.0, -3.0], 1),
            self._record("n0", 0, 3_600.0, [4.0, -4.0, 4.0]),
            self._record("n1", 0, 3_600.0, [-4.0, -4.0]),
        ]
        metrics = canonical_mobvoi_metrics(records, 0.5)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_rejects"], 1)
        self.assertEqual(metrics["fa_per_hour"], 0.5)

    def test_canonical_and_project_threshold_protocols_remain_separate(self) -> None:
        records = [
            self._record("p0", 1, 1.0, [5.0, -5.0], 0),
            self._record("p1", 1, 1.0, [4.0, -5.0], 1),
            self._record("n0", 0, 3_600.0, [3.0] * 60),
            self._record("n1", 0, 3_600.0, [-5.0] * 60),
        ]
        _, canonical = select_canonical_threshold(records, 0.5)
        _, project = select_project_threshold(records, 1.0, PostprocessConfig())
        self.assertLessEqual(canonical["false_positives"], 1)
        self.assertLessEqual(project["false_activations"], 2)
        self.assertIn("maximum one FP", canonical["semantics"])
        self.assertIn("multiple events", project["semantics"])
        self.assertGreater(max_frame_roc_auc(records), 0.5)


if __name__ == "__main__":
    unittest.main()
