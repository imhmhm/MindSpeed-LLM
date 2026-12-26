"""Verify DP8 x 4 matches the global objective even with uneven role masses and padding."""

from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from objective import valid_categories, role_weights
from swe_batch import UpdateRows, accumulation_steps, micro_loss
from r3_batch_lr import job
from timings import summarize


def compare(device="cpu"):
    generator = torch.Generator().manual_seed(3668)
    logits = torch.randn(32, 27, 10, generator=generator).to(device)
    parameter = torch.randn(10, generator=generator).to(device).requires_grad_()
    ids = torch.randint(0, 10, (32, 27), generator=generator).to(device)
    target = ids.roll(-1, dims=1)
    cats = torch.zeros_like(ids)
    cats[:8] = 6
    cats[8:16] = 1
    cats[16:22] = 4
    cats[22:] = 9
    cats[21, 9:] = 9
    rows = [(i[None], t[None], c[None]) for i, t, c in zip(ids, target, cats)]
    frac = 0.88
    table = torch.tensor(role_weights(frac), device=device)
    weights = torch.stack([table[valid_categories(i, t, c)] for i, t, c in zip(ids, target, cats)])

    def ce(x, y):
        return torch.nn.functional.cross_entropy(x + parameter, y, reduction="none")

    reference = sum((ce(x, t) * w).sum() for x, t, w in zip(logits, target, weights)) / weights.sum()
    reference.backward()
    expected = parameter.grad.clone()
    parameter.grad = None
    total = torch.zeros((), device=device)

    def reduce(tensor, group):
        tensor.copy_(weights.sum().reshape_as(tensor))

    with patch("torch.distributed.all_reduce", side_effect=reduce) as reduce_mock:
        for rank in range(8):
            it = iter(rows[rank::8])
            window = UpdateRows()
            for idx in range(rank, 32, 8):
                row, w, denom = window.take(it, lambda x: x, 4, frac, 1, 2, None)
                torch.testing.assert_close(w, weights[idx])
                numerator = (ce(logits[idx], row[1][0]) * w).sum()
                # Schedule averaging over four microbatches, DDP averaging over eight ranks.
                value = micro_loss(numerator, denom, 32) / 4 / 8
                value.backward()
                total += value.detach()
            assert not window.pending and next(it, None) is None
        assert reduce_mock.call_count == 8
    torch.testing.assert_close(total, reference, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(parameter.grad, expected, atol=1e-6, rtol=1e-5)
    return dict(
        ce_abs=float((total - reference.detach()).abs()),
        grad_max_abs=float((parameter.grad - expected).abs().max()),
    )


class BatchTest(TestCase):
    def test_exact(self):
        compare()

    def test_shape(self):
        for n in [8, 16, 32]:
            self.assertEqual(accumulation_steps(32, n, 1), 32 // n)
        self.assertEqual(accumulation_steps(8, 8, 1, mtp=True), 1)
        for args in [(31, 8, 1), (32, 8, 2), (4, 8, 1), (32, 0, 1)]:
            with self.assertRaises(ValueError):
                accumulation_steps(*args)
        with self.assertRaises(ValueError):
            accumulation_steps(32, 8, 1, mtp=True)
        with self.assertRaises(ValueError):
            accumulation_steps(32, 8, 1, rampup=[8, 8, 900])
        self.assertEqual(micro_loss(torch.tensor(0.0), torch.tensor(0.0), 32).item(), 0)

    def test_steps(self):
        for tier, n, expected in [
            ("400m", 498657125, 476),
            ("2b", 2493003544, 2378),
            ("10b", 12468650126, 11892),
        ]:
            b = dict(
                seq_length=32768,
                unit="complete_sessions",
                tiers={tier: dict(docs=1, ailab=dict(tokens=n), session_order_sha256="test")},
            )
            j = job(b, tier, 60, 3668)
            self.assertEqual(j["steps"], expected)
            self.assertEqual(j["limit"]["tokens"], n)
            self.assertEqual(j["global_batch"], 32)

    def test_throughput(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "train.log"
            log.write_text(
                "  seq_length .... 32768\n"
                + "".join(
                    f"iteration {i}/ 476 | elapsed time per iteration (ms): 4000.0 | global batch size: 32 | "
                    "number of skipped iterations: 0 | number of nan iterations: 0 |\n"
                    for i in range(1, 121)
                )
            )
            with self.assertRaises(ValueError):
                summarize(log, False)
            actual = summarize(log, False, 32)
            for key in ("all_steps_tokens_s_npu", "tokens_s_npu"):
                self.assertEqual(actual[key], 32768.0)
