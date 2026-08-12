from __future__ import annotations

import unittest

import numpy as np
import torch

from miniwakeword.evaluation import masked_length_normalized_smooth_max
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline, compute_receptive_field
from miniwakeword.training import (
    ALLOWED_MANIFEST_FILENAMES,
    ControlledClassBatchSampler,
    TrainingConfig,
    build_checkpoint_payload,
    phase1c_manifest_paths,
)


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)
        self.model = CausalKWSBaseline().eval()

    def test_architecture_shape_lengths_and_size(self) -> None:
        inputs = torch.randn(3, 40, 101)
        output = self.model(inputs)
        self.assertEqual(output.shape, (3, 1, 51))
        lengths = self.model.output_lengths(torch.tensor([101, 100, 1]))
        torch.testing.assert_close(lengths, torch.tensor([51, 50, 1]))
        self.assertEqual(self.model.parameter_count(), 40_561)
        self.assertEqual(self.model.raw_fp32_parameter_bytes(), 162_244)
        self.assertEqual(self.model.macs_per_second(), 2_018_400)

    def test_receptive_field_is_programmatic_and_expected(self) -> None:
        self.assertEqual(compute_receptive_field(), {"input_frames": 59, "output_stride_frames": 2})
        values = self.model.receptive_field()
        self.assertEqual(values["input_frames"], 59)
        self.assertEqual(values["waveform_span_ms"], 605.0)
        self.assertEqual(values["output_scores_per_second"], 50.0)

    def test_masked_pool_ignores_padding_and_normalizes_length(self) -> None:
        standalone = torch.tensor([[[1.0, 2.0, 3.0]]])
        padded = torch.tensor([[[1.0, 2.0, 3.0, 100.0, 100.0]]])
        first = masked_length_normalized_smooth_max(standalone, torch.tensor([3]), tau=0.5)
        second = masked_length_normalized_smooth_max(padded, torch.tensor([3]), tau=0.5)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        constant_short = masked_length_normalized_smooth_max(
            torch.ones(1, 1, 5), torch.tensor([5]), tau=0.5
        )
        constant_long = masked_length_normalized_smooth_max(
            torch.ones(1, 1, 10), torch.tensor([10]), tau=0.5
        )
        torch.testing.assert_close(constant_short, constant_long, rtol=0, atol=1e-7)

    def test_individual_and_padded_batch_valid_outputs_match(self) -> None:
        first = torch.randn(1, 40, 61)
        second = torch.randn(1, 40, 93)
        standalone = self.model(first)
        padded_first = torch.nn.functional.pad(first, (0, 32))
        batched = self.model(torch.cat([padded_first, second], dim=0))
        valid = int(self.model.output_lengths(torch.tensor([61]))[0])
        torch.testing.assert_close(standalone[0], batched[0, :, :valid], rtol=1e-6, atol=1e-6)

    def test_future_changes_do_not_change_previous_scores(self) -> None:
        original = torch.randn(1, 40, 100)
        changed = original.clone()
        changed[:, :, 41:] = torch.randn_like(changed[:, :, 41:]) * 20.0
        original_scores = self.model(original)
        changed_scores = self.model(changed)
        torch.testing.assert_close(
            original_scores[:, :, :21], changed_scores[:, :, :21], rtol=1e-6, atol=1e-6
        )

    def test_no_nan_or_inf(self) -> None:
        output = self.model(torch.zeros(2, 40, 400))
        self.assertTrue(torch.isfinite(output).all())

    def test_controlled_sampler_is_deterministic_and_has_one_compensation(self) -> None:
        labels = [1] * 5 + [0] * 100
        config = TrainingConfig()
        first = list(ControlledClassBatchSampler(labels, config, seed=17))
        second = list(ControlledClassBatchSampler(labels, config, seed=17))
        self.assertEqual(first, second)
        for batch in first:
            batch_labels = [labels[index] for index in batch]
            self.assertEqual(sum(batch_labels), 32)
            self.assertEqual(len(batch_labels) - sum(batch_labels), 32)
        self.assertFalse(hasattr(config, "pos_weight"))

    def test_checkpoint_contains_reproducibility_configuration(self) -> None:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        payload = build_checkpoint_payload(
            model=self.model,
            optimizer=optimizer,
            model_config=BaselineConfig(),
            training_config=TrainingConfig(),
            seed=17,
            epoch=2,
            validation_metrics={"loss": 0.5, "labels": [0, 1], "pooled_logits": [0.0, 1.0]},
            frozen_hashes={"train": "abc", "validation": "def"},
        )
        self.assertEqual(payload["format_version"], "phase1c-standard-conv-v1")
        self.assertEqual(payload["seed"], 17)
        self.assertEqual(payload["model_config"], BaselineConfig().as_dict())
        self.assertEqual(payload["training_config"], TrainingConfig().as_dict())
        self.assertNotIn("labels", payload["validation_metrics"])
        self.assertIn("model_state_dict", payload)

    def test_phase1c_code_exposes_only_train_and_validation_manifests(self) -> None:
        self.assertEqual(ALLOWED_MANIFEST_FILENAMES, ("train_ids.txt", "val_ids.txt"))
        paths = phase1c_manifest_paths("/tmp/example")
        self.assertEqual(tuple(path.name for path in paths), ALLOWED_MANIFEST_FILENAMES)


if __name__ == "__main__":
    unittest.main()
