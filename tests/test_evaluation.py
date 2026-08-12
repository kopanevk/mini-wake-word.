from __future__ import annotations

import math
import unittest

import numpy as np

from miniwakeword.evaluation import (
    InferenceRecord,
    PostprocessConfig,
    binary_average_precision,
    binary_roc_auc,
    causal_moving_average,
    event_indices,
    event_metrics,
    poisson_exact_rate_interval,
    select_zero_validation_fa_threshold,
    temporal_logits_to_smoothed_probabilities,
    wilson_interval,
)


def record(utterance_id: str, label: int, smoothed: list[float], duration: float = 3_600.0) -> InferenceRecord:
    values = np.asarray(smoothed, dtype=np.float32)
    return InferenceRecord(
        utterance_id=utterance_id,
        label=label,
        duration_seconds=duration,
        pooled_logit=0.0,
        temporal_logits=np.zeros_like(values),
        smoothed_probabilities=values,
    )


class EvaluationTests(unittest.TestCase):
    def test_causal_smoothing_does_not_use_future_scores(self) -> None:
        original = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        changed = original.copy()
        changed[4:] = 1.0
        first = causal_moving_average(original, 5)
        second = causal_moving_average(changed, 5)
        np.testing.assert_allclose(first[:4], second[:4], rtol=0, atol=0)

    def test_sigmoid_and_smoothing_are_finite_for_large_logits(self) -> None:
        output = temporal_logits_to_smoothed_probabilities(
            np.asarray([-1_000.0, 0.0, 1_000.0], dtype=np.float32), PostprocessConfig()
        )
        self.assertTrue(np.all(np.isfinite(output)))
        self.assertTrue(np.all((0.0 <= output) & (output <= 1.0)))

    def test_refractory_state_is_per_utterance(self) -> None:
        first = record("negative:a", 0, [0.9] + [0.0] * 9, duration=1_800.0)
        second = record("negative:b", 0, [0.9] + [0.0] * 9, duration=1_800.0)
        metrics = event_metrics([record("positive", 1, [0.9]), first, second], 0.8, PostprocessConfig())
        self.assertEqual(metrics["false_activations"], 2)
        self.assertEqual(metrics["fa_per_hour"], 2.0)
        self.assertEqual(event_indices(np.asarray([0.9, 0.9, 0.9]), 0.8, 50), [0])

    def test_validation_threshold_has_zero_observed_negative_events(self) -> None:
        records = [
            record("positive", 1, [0.1, 0.95]),
            record("negative:a", 0, [0.1, 0.7]),
            record("negative:b", 0, [0.2, 0.6]),
        ]
        threshold = select_zero_validation_fa_threshold(records)
        self.assertGreater(threshold, float(np.float32(0.7)))
        metrics = event_metrics(records, threshold, PostprocessConfig())
        self.assertEqual(metrics["false_activations"], 0)
        self.assertEqual(metrics["false_rejects"], 0)

    def test_wilson_and_exact_poisson_reference_values(self) -> None:
        lower, upper = wilson_interval(0, 19)
        self.assertAlmostEqual(lower, 0.0, places=12)
        self.assertAlmostEqual(upper, 0.168176, places=5)
        poisson_lower, poisson_upper = poisson_exact_rate_interval(0, 1.0)
        self.assertEqual(poisson_lower, 0.0)
        self.assertAlmostEqual(poisson_upper, -math.log(0.025), places=10)
        one_lower, one_upper = poisson_exact_rate_interval(1, 1.0)
        self.assertAlmostEqual(one_lower, 0.0253178, places=6)
        self.assertAlmostEqual(one_upper, 5.57164, places=5)

    def test_clip_ranking_metrics(self) -> None:
        labels = [0, 0, 1, 1]
        perfect = [0.1, 0.2, 0.8, 0.9]
        self.assertEqual(binary_roc_auc(labels, perfect), 1.0)
        self.assertEqual(binary_average_precision(labels, perfect), 1.0)


if __name__ == "__main__":
    unittest.main()
