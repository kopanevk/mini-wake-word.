from __future__ import annotations

import json
from pathlib import Path
import unittest
import wave

import numpy as np
import torch

from miniwakeword.frame_supervised import (
    TemporalAlignmentConfig,
    balanced_frame_bce,
    build_frame_supervised_examples,
    endpoint_target,
    frontend_frame_to_model_output_index,
    load_human_annotations,
    model_output_length,
    model_output_score_sample,
    timestamp_to_frontend_frame_index,
    timestamp_to_model_output_index,
)
from miniwakeword.models.baseline import BaselineConfig, CausalKWSBaseline
from miniwakeword.training import FeatureExample


ROOT = Path(__file__).resolve().parents[1]


class FrameSupervisedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.alignment = TemporalAlignmentConfig()

    def test_timestamp_to_frontend_frame_mapping_uses_right_edge(self) -> None:
        self.assertEqual(timestamp_to_frontend_frame_index(0.025, 100, self.alignment), 0)
        self.assertEqual(timestamp_to_frontend_frame_index(0.025001, 100, self.alignment), 1)
        self.assertEqual(timestamp_to_frontend_frame_index(0.185, 100, self.alignment), 16)

    def test_frontend_frame_to_model_output_mapping_uses_stride_two(self) -> None:
        expected = {0: 0, 1: 1, 2: 1, 3: 2, 16: 8, 17: 9}
        for frontend_index, output_index in expected.items():
            with self.subTest(frontend_index=frontend_index):
                self.assertEqual(
                    frontend_frame_to_model_output_index(frontend_index, 100, self.alignment),
                    output_index,
                )
        self.assertEqual(model_output_score_sample(10, self.alignment), 3_600)

    def test_endpoint_target_is_fixed_plus_minus_100ms(self) -> None:
        target = endpoint_target(0.225, 30, self.alignment)
        positive_indices = np.flatnonzero(target).tolist()
        self.assertEqual(positive_indices, list(range(5, 16)))
        self.assertEqual(int(target.sum()), 11)

    def test_full_model_is_causal_at_declared_output_alignment(self) -> None:
        model = CausalKWSBaseline(BaselineConfig()).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.01)
            original = torch.ones((1, 40, 80), dtype=torch.float32)
            changed = original.clone()
            changed[:, :, 41:] = 9.0
            first = model(original)
            second = model(changed)
        torch.testing.assert_close(first[:, :, :21], second[:, :, :21], rtol=0, atol=0)
        self.assertFalse(torch.equal(first[:, :, 21:], second[:, :, 21:]))

    def test_padding_is_excluded_from_frame_loss(self) -> None:
        logits = torch.tensor([[[0.2, -0.3, 1.1]]], dtype=torch.float32)
        targets = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        base, _ = balanced_frame_bce(logits, targets, torch.tensor([3]))
        padded_logits = torch.tensor([[[0.2, -0.3, 1.1, 999.0, -999.0]]], dtype=torch.float32)
        padded_targets = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0]], dtype=torch.float32)
        padded, _ = balanced_frame_bce(padded_logits, padded_targets, torch.tensor([3]))
        torch.testing.assert_close(base, padded, rtol=0, atol=0)

    def test_negative_utterance_target_is_all_zero(self) -> None:
        feature = FeatureExample(
            utterance_id="synthetic:negative",
            features=np.zeros((20, 40), dtype=np.float32),
            label=0,
            duration_seconds=0.215,
        )
        example = build_frame_supervised_examples(
            [feature], {}, "TRAIN", self.alignment
        )[0]
        np.testing.assert_array_equal(
            example.frame_targets, np.zeros(model_output_length(20), dtype=np.float32)
        )

    def test_training_loader_sources_do_not_name_final_manifests_or_metadata(self) -> None:
        sources = [
            ROOT / "src" / "miniwakeword" / "frame_supervised.py",
            ROOT / "scripts" / "train_frame_supervised.py",
        ]
        forbidden = (
            "test_positive_ids.txt",
            "fa_negative_ids.txt",
            "confusable_ids.txt",
            "farfield_test.jsonl",
        )
        for source in sources:
            text = source.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"{source} must not read {token}")

    def test_all_human_endpoints_and_targets_fit_valid_outputs(self) -> None:
        annotations = load_human_annotations(
            ROOT / "reports" / "alisa_temporal_annotations.csv"
        )
        manifest = json.loads(
            (ROOT / "artifacts" / "temporal_annotation" / "annotation_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["utterance_id"]: row for row in manifest}
        for annotation in annotations.values():
            # Use the canonical annotation manifest rather than reconstructing source paths.
            audio_path = (
                ROOT
                / "artifacts"
                / "temporal_annotation"
                / by_id[annotation.utterance_id]["audio_filename"]
            )
            with wave.open(str(audio_path), "rb") as handle:
                sample_count = handle.getnframes()
                sample_rate = handle.getframerate()
            self.assertEqual(sample_rate, 16_000)
            frontend_count = 1 + (sample_count - 400) // 160
            output_count = model_output_length(frontend_count)
            index = timestamp_to_model_output_index(
                annotation.keyword_end_sec, frontend_count, self.alignment
            )
            target = endpoint_target(annotation.keyword_end_sec, output_count, self.alignment)
            self.assertLess(index, output_count)
            self.assertEqual(target.shape, (output_count,))
            self.assertGreater(int(target.sum()), 0)


if __name__ == "__main__":
    unittest.main()
