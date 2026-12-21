"""CPU regression checks for multi-host SWE probes. No checkpoint or cluster needed."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d2_cloud import probe_logs, probe_stats


def metrics(first):
    return "".join(
        f"iteration {i:8d}/   74767 | elapsed time per iteration (ms): 625.0 | "
        "global batch size: 32 | lm loss: 1.1 | number of skipped iterations: 0 | "
        "number of nan iterations: 0 |\n"
        for i in range(first, first + 120)
    )


class ProbeTest(unittest.TestCase):
    @patch.dict(os.environ, MA_NUM_GPUS="8")
    def test_global_last_rank(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "probe.log").write_text("old worker 0 log")
            for end, order in [(120, [0, 1, 2, 3]), (240, [0, 3, 2, 1])]:
                folder = root / "probe_logs" / f"step_{end:07d}"
                folder.mkdir(parents=True)
                for worker, group in enumerate(order):
                    log = "".join(f"SWE gradient probe rank {i}: {{}}\n" for i in range(group*8, group*8+8))
                    if group == 3:
                        log += metrics(end - 119)
                    (folder / f"worker-{worker}.log").write_text(log)
                result = probe_stats(probe_logs(root, end, 32), 32, 74767, end)
                self.assertEqual(result["steady_window"], [end - 99, end])
                self.assertEqual(result["tokens_s_npu"], 32768 / 0.625)
                self.assertAlmostEqual(result["estimated_remaining_train_hours"], (74767 - end)*0.625/3600)
                (folder / "worker-0.log").write_text("")
                with self.assertRaises(ValueError):
                    probe_logs(root, end, 32)

    def test_bad_measurements_are_rejected(self):
        log = metrics(121)
        for bad in (
            "", metrics(1), log.split("\n", 1)[1], log + log,
            log.replace("iterations: 0", "iterations: 1", 1),
            log.replace("lm loss: 1.1", "lm loss: nan", 1),
            log + "mtp2 loss: 1.0",
        ):
            with self.assertRaises(ValueError):
                probe_stats(bad, 32, 74767, 240)


if __name__ == "__main__":
    unittest.main()
