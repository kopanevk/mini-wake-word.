from __future__ import annotations

import numpy as np
import torch
import unittest

from miniwakeword.checkpoint_diagnostic import (
    CheckpointSelectionConfig,
    clip_max_frame_metrics,
    diagnostic_verdict,
    metric_improved,
    should_stop,
    validation_operating_points,
)
from miniwakeword.evaluation import InferenceRecord, PostprocessConfig


class IdentityTemporalModel(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[:, :1, :]

    @staticmethod
    def output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


class CheckpointDiagnosticTests(unittest.TestCase):
    def test_common_checkpoint_auc_uses_only_valid_temporal_logits(self) -> None:
        batch = {
            "inputs": torch.tensor(
                [
                    [[1.0, 2.0, 100.0], *([[0.0, 0.0, 0.0]] * 39)],
                    [[0.0, 0.5, 1.0], *([[0.0, 0.0, 0.0]] * 39)],
                ],
                dtype=torch.float32,
            ),
            "input_lengths": torch.tensor([2, 3], dtype=torch.long),
            "labels": torch.tensor([1.0, 0.0]),
            "utterance_ids": ["positive", "negative"],
        }
        metrics = clip_max_frame_metrics(
            IdentityTemporalModel(), [batch], torch.device("cpu")
        )
        self.assertEqual(metrics["max_valid_temporal_logits"], [2.0, 1.0])
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_auc_selection_direction_delta_and_patience_are_frozen(self) -> None:
        config = CheckpointSelectionConfig()
        self.assertEqual(config.direction, "maximize")
        self.assertTrue(metric_improved(0.8002, 0.8000, config.min_delta))
        self.assertFalse(metric_improved(0.8001, 0.8000, config.min_delta))
        self.assertFalse(should_stop(5, config.patience))
        self.assertTrue(should_stop(6, config.patience))

    def test_validation_operating_points_respect_observed_fa_budget(self) -> None:
        records = [
            InferenceRecord(
                utterance_id="positive",
                label=1,
                duration_seconds=1.0,
                pooled_logit=0.0,
                temporal_logits=np.asarray([0.0, 0.0], dtype=np.float32),
                smoothed_probabilities=np.asarray([0.85, 0.0], dtype=np.float32),
            ),
            InferenceRecord(
                utterance_id="negative",
                label=0,
                duration_seconds=3_600.0,
                pooled_logit=0.0,
                temporal_logits=np.asarray([0.0, 0.0], dtype=np.float32),
                smoothed_probabilities=np.asarray([0.90, 0.10], dtype=np.float32),
            ),
        ]
        points, _ = validation_operating_points(
            records, PostprocessConfig(), (0.0, 1.0)
        )
        self.assertEqual(points["0"]["false_activations"], 0)
        self.assertEqual(points["0"]["frr"], 1.0)
        self.assertLessEqual(points["1"]["false_activations"], 1)
        self.assertEqual(points["1"]["frr"], 0.0)

    def test_predeclared_verdict_boundary(self) -> None:
        self.assertEqual(
            diagnostic_verdict(0.60, 0.50)[0], "CHECKPOINT_SELECTION_ARTIFACT"
        )
        self.assertEqual(
            diagnostic_verdict(0.60, 0.51)[0], "STOP_NEGATIVE_RESULT"
        )


if __name__ == "__main__":
    unittest.main()
