from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from miniwakeword.frontend import FrontendConfig, FrontendStats, LogMelFrontend
from miniwakeword.stats import ChannelStatsAccumulator, compute_stats_for_ids


def sine(sample_rate: int, seconds: float = 1.0, frequency: float = 440.0) -> np.ndarray:
    time = np.arange(int(round(sample_rate * seconds)), dtype=np.float64) / sample_rate
    return np.asarray(0.2 * np.sin(2.0 * np.pi * frequency * time), dtype=np.float32)


class SpyFrontend(LogMelFrontend):
    def __init__(self) -> None:
        super().__init__()
        self.resample_calls = 0

    def _resample_mono(self, waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        self.resample_calls += 1
        return super()._resample_mono(waveform, source_rate, target_rate)


class FrontendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FrontendConfig()
        self.frontend = LogMelFrontend(self.config)

    def test_16khz_input_is_not_resampled(self) -> None:
        frontend = SpyFrontend()
        output = frontend(sine(16_000), 16_000)
        self.assertEqual(frontend.resample_calls, 0)
        self.assertEqual(output.shape, (98, 40))

    def test_other_sample_rate_is_resampled_to_16khz(self) -> None:
        frontend = SpyFrontend()
        output = frontend(sine(8_000), 8_000)
        self.assertEqual(frontend.resample_calls, 1)
        self.assertEqual(output.shape, (98, 40))

    def test_stereo_is_averaged_to_mono(self) -> None:
        first = sine(16_000, 0.2, 330.0)
        second = sine(16_000, 0.2, 660.0)
        stereo = np.stack([first, second])
        expected_mono = (first + second) / 2.0
        np.testing.assert_allclose(self.frontend.to_mono(stereo), expected_mono, rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            self.frontend(stereo, 16_000),
            self.frontend(expected_mono, 16_000),
            rtol=0,
            atol=1e-6,
        )

    def test_output_shape_dtype_and_finite_values(self) -> None:
        output = self.frontend(sine(16_000, 0.75), 16_000)
        self.assertEqual(output.ndim, 2)
        self.assertEqual(output.shape[1], 40)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(output)))
        self.assertEqual(self.frontend.to_conv1d_batch(output).shape, (1, 40, output.shape[0]))

    def test_known_frame_lengths_with_center_false(self) -> None:
        for sample_count, expected_frames in [(1, 1), (399, 1), (400, 1), (559, 1), (560, 2), (16_000, 98)]:
            with self.subTest(sample_count=sample_count):
                output = self.frontend(np.zeros(sample_count, dtype=np.float32), 16_000)
                self.assertEqual(output.shape, (expected_frames, 40))

    def test_train_statistics_normalize_aggregate_channels(self) -> None:
        generator = np.random.default_rng(17)
        raw_features = []
        for sample_count, scale in [(6_560, 0.05), (9_120, 0.12), (11_680, 0.25)]:
            waveform = generator.normal(0.0, scale, sample_count).astype(np.float32)
            raw_features.append(self.frontend(waveform, 16_000))
        accumulator = ChannelStatsAccumulator(40)
        for features in raw_features:
            accumulator.update(features)
        stats = accumulator.finalize(self.config, "synthetic-train")
        normalized = np.concatenate([self.frontend.apply_normalization(features, stats) for features in raw_features])
        np.testing.assert_allclose(normalized.mean(axis=0), 0.0, rtol=0, atol=2e-5)
        np.testing.assert_allclose(normalized.std(axis=0), 1.0, rtol=0, atol=2e-5)

    def test_statistics_iterate_train_ids_only(self) -> None:
        features = {
            "train:a": np.ones((3, 40), dtype=np.float32),
            "train:b": np.full((2, 40), 3.0, dtype=np.float32),
            "validation:a": np.full((100, 40), 1_000.0, dtype=np.float32),
            "test:a": np.full((100, 40), -1_000.0, dtype=np.float32),
        }
        calls: list[str] = []

        def loader(utterance_id: str) -> np.ndarray:
            calls.append(utterance_id)
            return features[utterance_id]

        stats = compute_stats_for_ids(["train:a", "train:b"], loader, self.config, "train-only")
        self.assertEqual(calls, ["train:a", "train:b"])
        np.testing.assert_allclose(stats.mean, np.full(40, 1.8), rtol=0, atol=1e-6)

    def test_same_input_is_deterministic(self) -> None:
        waveform = sine(16_000, 0.8, 523.25)
        first = self.frontend(waveform, 16_000)
        second = self.frontend(waveform.copy(), 16_000)
        np.testing.assert_array_equal(first, second)

    def test_silence_has_no_nan_or_inf(self) -> None:
        output = self.frontend(np.zeros(16_000, dtype=np.float32), 16_000)
        self.assertTrue(np.all(np.isfinite(output)))
        np.testing.assert_allclose(output, np.log(self.config.log_epsilon), rtol=0, atol=1e-6)

    def test_audio_shorter_than_one_window_is_right_padded(self) -> None:
        output = self.frontend(sine(16_000, 0.005), 16_000)
        self.assertEqual(output.shape, (1, 40))
        self.assertTrue(np.all(np.isfinite(output)))

    def test_stats_artifact_roundtrip_and_shape(self) -> None:
        stats = FrontendStats(
            mean=np.zeros(40, dtype=np.float32),
            std=np.ones(40, dtype=np.float32),
            frame_count=123,
            config_sha256=self.config.sha256(),
            train_manifest_sha256="abc",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.npz"
            stats.save(path, train_utterance_count=2)
            loaded = FrontendStats.load(path, self.config)
        self.assertEqual(loaded.mean.shape, (40,))
        self.assertEqual(loaded.std.shape, (40,))
        self.assertEqual(loaded.frame_count, 123)


if __name__ == "__main__":
    unittest.main()
