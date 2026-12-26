"""SWE Job 5. Check the full rotary dimension, train/score parity and legacy values."""

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from d2_layout import CSCF, restore_layout, rope_bases
from models import HybridBlock, rotate
from r3_recipe import ablation


class RopeTest(unittest.TestCase):
    @patch.dict(os.environ, SWE_D2_ROPE="C")
    def test_rotation_and_gradient(self):
        # Test all 32 pairs, including those a partial-RoPE variant would leave unchanged.
        pos = torch.tensor([0, 1, 255, 256, 1024, 8191, 16383, 32767])
        rng = torch.Generator().manual_seed(3668)
        for kind, base in (("s", 10_000), ("f", 1_000_000)):
            layer = HybridBlock(kind)
            self.assertEqual(layer.rope_log_base, math.log(base))
            for heads in (8, 2):
                x = torch.randn(len(pos), heads, 64, generator=rng, requires_grad=True)
                y = rotate(x, pos, layer.rope_log_base)
                # Independent complex arithmetic from the definition in float64.
                freq = base ** (-torch.arange(32, dtype=torch.float64) / 32)
                phase = pos[:, None, None] * freq
                rotation = torch.polar(torch.ones_like(phase), phase)

                def apply(t, r):
                    z = torch.complex(*t.double().chunk(2, dim=-1)) * r
                    return torch.cat([z.real, z.imag], dim=-1).float()

                grad = torch.randn(x.shape, generator=rng)
                dx, = torch.autograd.grad(y, x, grad)
                for a, b in [(y, apply(x, rotation)), (dx, apply(grad, rotation.conj()))]:
                    self.assertLess((a - b).square().mean().sqrt().item(), 3e-4)
                    torch.testing.assert_close(a, b, rtol=0, atol=0.006)

    @patch.dict(os.environ, SWE_D2_PATTERN=CSCF, SWE_R3="1", SWE_TIE="0", SWE_MTP="0",
                SWE_D2_ROPE="C", SWE_EMBED_NO_WD="1", SWE_ARM="d2", SWE_PAIRED_PREFIX="{}",
                SWE_LOSS="swarm", SWE_SR49_FIXED="0")
    def test_score_restores_recipe_and_legacy(self):
        args = SimpleNamespace(optimizer="muon-legacy", weight_decay=.1, lr_decay_style="cosine",
                               untie_embeddings_and_output_weights=True, lr_warmup_fraction=.02,
                               muon_legacy_matched_adamw_rms=.2)
        settings = ablation(args)
        self.assertEqual(settings["rope_bases"], {"s": 10_000, "f": 1_000_000})
        restore_layout({"pattern": CSCF})
        self.assertEqual(ablation(args), {k: v for k, v in settings.items() if k != "rope_bases"})
        for kind in "sf":
            self.assertEqual(HybridBlock(kind).rope_log_base, 11.512925464970229)
        restore_layout(settings)
        self.assertEqual(ablation(args), settings)
        with self.assertRaises(ValueError):
            restore_layout({"pattern": CSCF, "rope_bases": {"s": 10_000}})
        os.environ["SWE_D2_ROPE"] = "invalid"
        with self.assertRaises(ValueError):
            rope_bases()
