from __future__ import annotations

import unittest

import torch

from miniwakeword.pooling import (
    PHASE1D_POOLING_CONFIGS,
    pool_temporal_logits,
    pooling_config_by_key,
)


class PoolingAblationTests(unittest.TestCase):
    def test_protocol_contains_exactly_four_predeclared_variants(self) -> None:
        self.assertEqual(
            [config.key for config in PHASE1D_POOLING_CONFIGS],
            ["current_lse_tau_0_5", "sharper_lse_tau_0_1", "topk_k3", "max"],
        )
        self.assertEqual(pooling_config_by_key("sharper_lse_tau_0_1").tau, 0.1)
        self.assertEqual(pooling_config_by_key("topk_k3").top_k, 3)

    def test_max_pooling_excludes_masked_padding(self) -> None:
        logits = torch.tensor([[[1.0, 4.0, 2.0, 100.0, 200.0]]])
        pooled = pool_temporal_logits(logits, torch.tensor([3]), pooling_config_by_key("max"))
        torch.testing.assert_close(pooled, torch.tensor([4.0]), rtol=0, atol=0)

    def test_topk_pooling_excludes_masked_padding(self) -> None:
        logits = torch.tensor(
            [
                [[1.0, 4.0, 2.0, 100.0]],
                [[7.0, 3.0, 100.0, 200.0]],
            ]
        )
        pooled = pool_temporal_logits(
            logits,
            torch.tensor([3, 2]),
            pooling_config_by_key("topk_k3"),
        )
        torch.testing.assert_close(pooled, torch.tensor([7.0 / 3.0, 5.0]), rtol=0, atol=1e-7)

    def test_both_lse_variants_exclude_masked_padding(self) -> None:
        valid = torch.tensor([[[1.0, 2.0, 3.0]]])
        padded = torch.tensor([[[1.0, 2.0, 3.0, 100.0, 200.0]]])
        for key in ("current_lse_tau_0_5", "sharper_lse_tau_0_1"):
            config = pooling_config_by_key(key)
            expected = pool_temporal_logits(valid, torch.tensor([3]), config)
            observed = pool_temporal_logits(padded, torch.tensor([3]), config)
            torch.testing.assert_close(expected, observed, rtol=0, atol=0)

    def test_padding_invariance_for_every_variant(self) -> None:
        generator = torch.Generator().manual_seed(101)
        valid = torch.randn((2, 1, 7), generator=generator)
        padding = torch.randn((2, 1, 5), generator=generator) * 1_000.0
        padded = torch.cat([valid, padding], dim=-1)
        lengths = torch.tensor([7, 5])
        valid[1, :, 5:] = 500.0
        padded[1, :, :7] = valid[1]
        for config in PHASE1D_POOLING_CONFIGS:
            expected = pool_temporal_logits(valid, lengths, config)
            observed = pool_temporal_logits(padded, lengths, config)
            torch.testing.assert_close(expected, observed, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(observed).all())


if __name__ == "__main__":
    unittest.main()
