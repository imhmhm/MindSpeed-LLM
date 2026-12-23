"""Verify D2 Job 3 decay routing, including both identically shaped AdamW tables."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from d2_cloud import check_untied_decay, cloud_recipe
from d2_layout import CSCF
from r3_recipe import ablation, skip_decay_with_input_embedding


class UntiedDecayTest(unittest.TestCase):
    def test_default_exclusions_and_input_only(self):
        weight = torch.zeros(3, 2)
        for prefix in ("", "module.", "module.module."):
            self.assertTrue(skip_decay_with_input_embedding(prefix + "backbone.embed.weight", weight))
            for path in ("lm_head.weight", "layers.0.ff.weight", "layers.0.taps", "other.embed.weight"):
                self.assertFalse(skip_decay_with_input_embedding(prefix + "backbone." + path, weight))
        self.assertTrue(skip_decay_with_input_embedding("backbone.norm", weight[0]))
        self.assertTrue(skip_decay_with_input_embedding("layer.bias", weight))

    @patch.dict(os.environ, SWE_R3="1", SWE_ARM="d2", SWE_LOSS="swarm", SWE_PAIRED_PREFIX="{}",
                SWE_TIE="0", SWE_MTP="0", SWE_EMBED_NO_WD="1", SWE_D2_PATTERN=CSCF, SWE_SR49_FIXED="0")
    def test_recipe_and_incompatible_sharing(self):
        args = SimpleNamespace(optimizer="muon-legacy", weight_decay=.1, lr_decay_style="cosine",
                               untie_embeddings_and_output_weights=True, lr_warmup_fraction=.02,
                               muon_legacy_matched_adamw_rms=.2)
        self.assertEqual(cloud_recipe(), (CSCF, "muon-legacy"))
        recipe = ablation(args)
        self.assertEqual((recipe["embedding_wd"], recipe["lm_head_wd"], recipe["input_scale"]), (0., .1, 1.))
        os.environ["SWE_TIE"] = "1"
        args.untie_embeddings_and_output_weights = False
        with self.assertRaises(ValueError):
            cloud_recipe()
        with self.assertRaises(ValueError):
            ablation(args)
        os.environ.pop("SWE_EMBED_NO_WD")
        self.assertNotIn("embedding_wd", ablation(args))

    @patch("d2_cloud.VOCAB_SHAPE", (3, 2))
    def test_reject_swapped_tables_and_wrong_decay(self):
        embed, head = torch.zeros(3, 2), torch.ones(3, 2)
        model = {"backbone.embed.weight": embed.bfloat16(), "backbone.lm_head.weight": head.bfloat16()}
        groups = [dict(params=[i], wd_mult=float(i), weight_decay=.1*i, lr_mult=1.) for i in range(2)]
        opt = {"optimizer": {"param_groups": groups}, "fp32_from_fp16_params": [[embed], [head]]}
        check_untied_decay(opt, model)
        opt["fp32_from_fp16_params"].reverse()
        with self.assertRaisesRegex(ValueError, "Wrong decay group"):
            check_untied_decay(opt, model)
        opt["fp32_from_fp16_params"].reverse()
        groups[1].update(weight_decay=0.0, wd_mult=0.0)
        with self.assertRaises(ValueError):
            check_untied_decay(opt, model)
