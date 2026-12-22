"""CPU regression checks for multi-host SWE probes. No checkpoint or cluster needed."""

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d2_cloud import probe_logs, probe_stats
from full_plan import check_task_storage, prepare_tokenizer


class TokenizerMountTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = self.home / "hf_model/ailab_swe_r2"
        self.source.mkdir(parents=True)
        self.dest = self.home / "verified"
        self.files = {"tokenizer.model": b"sentencepiece", "chat_template.jinja": b"template",
                      "tokenizer_config.json": b"{}"}
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in self.files.items()}
        self.meta = dict(tokenizer_sha256=hashes["tokenizer.model"], template_sha256=hashes["chat_template.jinja"])
        self.enterContext(patch.object(Path, "read_text", return_value=json.dumps(hashes)))
        for name, data in self.files.items():
            (self.source / name).write_bytes(data)

    def test_delayed_mount_and_independent_local_snapshot(self):
        model = self.source / "tokenizer.model"
        model.unlink()
        with patch("full_plan.time.sleep", side_effect=lambda _: model.write_bytes(self.files[model.name])) as wait:
            prepare_tokenizer(self.home, self.meta, 60, self.dest)
        wait.assert_called_once()
        model.unlink()
        self.assertEqual({p.name: p.read_bytes() for p in self.dest.iterdir()}, self.files)

    @patch.dict(os.environ, VC_TASK_INDEX="0")
    def test_missing_file_reports_the_task_mount(self):
        (self.source / "tokenizer.model").unlink()
        with self.assertRaisesRegex(RuntimeError, "node=0 .*MTP_DATASET_HOME=.*hf_model/ailab_swe_r2/tokenizer.model"):
            prepare_tokenizer(self.home, self.meta, 0, self.dest)
        self.assertFalse(self.dest.exists())

    @patch("full_plan.time.sleep")
    def test_permanently_missing_hf_model_uses_complete_mirror(self, sleep):
        mirror = self.home / "mirror"
        mirror.mkdir()
        (self.home / "hf_model").rename(mirror / "hf_model")
        prepare_tokenizer(self.home, self.meta, 60, self.dest, mirror)
        sleep.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.dest.iterdir()}, self.files)

    def test_partial_releases_are_not_spliced_together(self):
        mirror = self.home / "mirror"
        folder = mirror / "hf_model/ailab_swe_r2"
        shutil.copytree(self.source, folder)
        (self.source / "tokenizer_config.json").unlink()
        (folder / "tokenizer.model").unlink()
        with self.assertRaisesRegex(RuntimeError, "No complete"):
            prepare_tokenizer(self.home, self.meta, 0, self.dest, mirror)
        self.assertFalse(self.dest.exists())

    def test_wrong_policy_cannot_fall_back_to_another_root(self):
        mirror = self.home / "mirror"
        shutil.copytree(self.source, mirror / "hf_model/ailab_swe_r2")
        (self.source / "tokenizer_config.json").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare_tokenizer(self.home, self.meta, 0, self.dest, mirror)
        self.assertFalse(self.dest.exists())

    def test_task_storage_must_be_visible_even_with_a_tokenizer(self):
        with self.assertRaisesRegex(RuntimeError, "ckpt/mcore"):
            check_task_storage(self.home)
        self.assertFalse((self.home / "ckpt").exists())
        for folder in ("ckpt/mcore", "outputs/flags", "megatron_data_cache"):
            (self.home / folder).mkdir(parents=True)
        check_task_storage(self.home)
        self.assertEqual(list(self.home.rglob(".swe-check-*")), [])

    @patch("full_plan.time.sleep")
    def test_permission_and_checksum_errors_fail_immediately(self, wait):
        with patch.object(Path, "read_bytes", side_effect=PermissionError(errno.EACCES, "Denied")):
            with self.assertRaisesRegex(RuntimeError, "Denied"):
                prepare_tokenizer(self.home, self.meta, 60, self.dest)
        (self.source / "tokenizer_config.json").write_bytes(b"wrong policy")
        with self.assertRaisesRegex(ValueError, "checksum mismatch: .*tokenizer_config.json"):
            prepare_tokenizer(self.home, self.meta, 60, self.dest)
        wait.assert_not_called()
        self.assertFalse(self.dest.exists())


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
