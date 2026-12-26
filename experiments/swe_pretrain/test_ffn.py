"""CPU regression checks for the SWE width argument, legacy saves and scoring."""
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

import models
from d2_cloud import VOCAB_PARAMS, parameter_count, projection_parameters
from d2_layout import CSCF
from r3_recipe import share
from swe_arch import FIXED, checkpoint_width, checked_width, reject_rotary_override, validate_architecture


class FFNTest(TestCase):
    def test_fixed_settings_are_not_silently_ignored(self):
        args = SimpleNamespace(**FIXED, ffn_hidden_size=672)
        self.assertEqual(validate_architecture(args), 672)
        for width in (True, 0, -1, 672.0, "672", None):
            with self.assertRaisesRegex(ValueError, "ffn-hidden-size"):
                checked_width(width)
        for key in FIXED:
            with self.subTest(arg=key), patch.object(args, key, None), self.assertRaisesRegex(ValueError, "fixed"):
                validate_architecture(args)
        for flags in (["--rotary-base", "20000"], ["--rotary-percent=0.5"]):
            with self.assertRaisesRegex(ValueError, "rotary-base"):
                reject_rotary_override(flags)

    @patch("models.VOCAB", 32)
    @patch.dict(os.environ, SWE_D2_PATTERN=CSCF, SWE_D2_ROPE="C")
    def test_d2_training_and_scoring(self):
        for width, expected, tied in ((672, 22_651_136, False), (680, 22_798_592, True)):
            model = models.backbone("d2", ffn_hidden_size=width)
            if tied:
                share(model, 0.5)
            self.assertEqual(tuple(model.layers[0].ff.weight.shape), (2 * width, 512))
            self.assertEqual(tuple(model.layers[-1].down.weight.shape), (512, width))
            self.assertEqual(sum(p.numel() for p in model.layers.parameters()) + 512, expected)
            self.assertEqual(parameter_count(width, tied), expected + (1 if tied else 2) * VOCAB_PARAMS)
            self.assertEqual(projection_parameters(width), sum(m.weight.numel() for m in model.layers.modules()
                                                               if isinstance(m, torch.nn.Linear)))
            state = {"model": {"backbone." + k: v for k, v in model.state_dict().items()},
                     "args": SimpleNamespace(ffn_hidden_size=width)}
            recipe = dict(arm="d2", ablation=dict(pattern=CSCF, tied=tied, input_scale=0.5,
                                                  rope_bases={"s": 10000, "f": 1000000}))
            if width == 672:  # The old 680 recipe had no width field.
                recipe["ffn_hidden_size"] = width
            self.assertEqual(checkpoint_width(state, recipe, width), width)
            with self.assertRaisesRegex(ValueError, "Requested FFN"):
                checkpoint_width(state, recipe, width + 1)
            ids = torch.arange(9)
            cu = torch.tensor([0, 4, 9], dtype=torch.int32)
            h = model.hidden(ids, cu, False)
            h.square().mean().backward()
            for layer in model.layers:
                for projection in (layer.ff, layer.down):
                    self.assertTrue(torch.isfinite(projection.weight.grad).all())
                    self.assertGreater(projection.weight.grad.norm(), 0)
            with torch.no_grad(), patch.dict(os.environ, SWE_FFN_HIDDEN_SIZE="736"):
                restored = models.checkpoint_backbone(state, recipe)
                torch.testing.assert_close(h.detach(), restored.hidden(ids, cu, False), rtol=0, atol=0)
            del restored, model, h
            state["model"]["backbone.layers.11.down.weight"] = torch.empty(512, width - 1)
            with self.assertRaisesRegex(ValueError, "layers.11.down"):
                checkpoint_width(state, recipe)

    def test_inkling_shape_contract(self):
        with torch.device("meta"):
            for width in (576, 672):
                state = {}
                for i in range(12):
                    for layer in ("gate_proj", "up_proj", "down_proj"):
                        shape = (512, width) if layer == "down_proj" else (width, 512)
                        state[f"backbone.layers.{i}.{layer}.weight"] = torch.empty(shape)
                ckpt = dict(model=state, args=SimpleNamespace(ffn_hidden_size=width))
                recipe = dict(arm="inkling")
                if width != 576:
                    recipe["ffn_hidden_size"] = width
                self.assertEqual(checkpoint_width(ckpt, recipe), width)
                with self.assertRaisesRegex(ValueError, "differs from recipe"):
                    checkpoint_width(ckpt, dict(recipe, ffn_hidden_size=width+1))
