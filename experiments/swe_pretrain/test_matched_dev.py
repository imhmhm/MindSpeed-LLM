"""No NPU, training data, or historical cross-template score required."""

import json
from pathlib import Path
import tempfile
import unittest

from matched_dev import PUBLISHED, check_checkpoint, check_dev, training_view
from r3_plan import score


class MatchedDev(unittest.TestCase):
    def setUp(self):
        self.train = dict(kind="ailab", template_sha256="template", tokenizer_sha256="tok", bos=1, eos=2)
        self.dev = dict(self.train, view="local", calls=16386, docs=495, args_bytes=6968299, rejected=0)

    def test_matching(self):
        for kind, view in (("copy", "original"), ("ailab", "local")):
            self.assertEqual(training_view(kind), view)
            recipe = dict(arm="d2", train=dict(self.train, kind=kind))
            check_checkpoint(recipe, "d2", kind, dict(self.dev, kind=kind, view=view))
        check_checkpoint(None, "published", "copy", dict(self.dev, **PUBLISHED, view="original"))
        with self.assertRaises(ValueError):
            check_checkpoint(None, "published", "copy", self.dev)

    def test_mismatch(self):
        for key, bad in dict(kind="copy", view="original", template_sha256="other", tokenizer_sha256="other",
                             bos=2, eos=1, calls=0, docs=0, args_bytes=0, rejected=1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_dev(self.train, dict(self.dev, **{key: bad}))

    def test_selection_only_uses_training_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "run"
            job = dict(kind="ailab", trial=dict(name="run"), limit={}, steps=123, seed=3668, arm="d2")
            plan = dict(job, paired_prefix={}, evaluation_view="local", **{
                k: self.train[k] for k in ("tokenizer_sha256", "template_sha256")
            })
            summary = dict(arm="d2", evaluation_view="local", tokenizer_sha256="tok", template_sha256="template",
                           N=495, context=32768, argument_bytes=6968299, agentic_bpb=0.25,
                           checkpoint="/run/iter_0000123/mp_rank_00/model_optim_rng.pt")
            (path / "local").mkdir(parents=True)
            (path / "plan.json").write_text(json.dumps(plan))
            (path / "timings.json").write_text(json.dumps(dict(completed_step=123, valid=True)))
            result = path / "local/summary.json"
            result.write_text(json.dumps(summary))
            self.assertEqual(score(folder, job), 0.25)
            for bad in (dict(evaluation_view="original"), dict(template_sha256="wrong")):
                result.write_text(json.dumps(dict(summary, **bad)))
                with self.assertRaises(ValueError):
                    score(folder, job)
            (path / "original").mkdir()
            result.rename(path / "original/summary.json")
            self.assertIsNone(score(folder, job))


if __name__ == "__main__":
    unittest.main()
