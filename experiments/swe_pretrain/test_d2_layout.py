"""D2 layer codes, weight permutations and isolated WiseMLOps job routing."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from d2_layout import CFCS, CSCF, DEFAULT, LFM12, init_order, init_source, model_code


class LayoutTest(unittest.TestCase):
    def test_global_layers(self):
        for pattern, code, full, window in [
            (LFM12, "D2-LFM3-12", [3, 7, 11], [5, 9]),
            (DEFAULT, "D2-CCFS-CFCSx2", [3, 6, 10], [4, 8, 12]),
            (CFCS, "D2-CFCSx3", [2, 6, 10], [4, 8, 12]),
            (CSCF, "D2-CSCFx3", [4, 8, 12], [2, 6, 10]),
        ]:
            self.assertEqual(model_code("d2", pattern), code)
            order = init_order(pattern)
            self.assertEqual(sorted(order), list(range(12)))
            self.assertEqual("".join(init_source(pattern)[i] for i in order), pattern)
            self.assertEqual([i for i, k in enumerate(pattern, 1) if k == "f"], full)
            self.assertEqual([i for i, k in enumerate(pattern, 1) if k == "s"], window)
        self.assertEqual(init_order(DEFAULT), list(range(12)))
        self.assertEqual(init_order(CFCS), [0, 2, 1, *range(3, 12)])
        with self.assertRaises(ValueError):
            init_order("cfcs")

    def test_initial_weights_by_layer_kind(self):
        from unittest.mock import patch
        import torch
        from models import Hybrid, initialize

        def make(pattern):
            with patch.dict(os.environ, SWE_D2_PATTERN=pattern), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(3668)
                net = Hybrid()
                initialize(net, 3668)
                return net

        reference = make(DEFAULT)
        for pattern in (CSCF, CFCS, LFM12):
            model = make(pattern)
            self.assertEqual("".join(layer.kind for layer in model.layers), pattern)
            for idx, original in enumerate(model.init_order):
                if pattern == LFM12 and original == 11:
                    continue
                actual = model.layers[idx].state_dict()
                for key, tensor in reference.layers[original].state_dict().items():
                    self.assertTrue(torch.equal(tensor, actual[key]), (pattern, idx, key))
            delta = sum(p.numel() for p in model.layers.parameters()) - sum(
                p.numel() for p in reference.layers.parameters())
            self.assertEqual(delta, 395648 if pattern == LFM12 else 0)

    def test_region_storage(self):
        # REGION_NAME is diagnostic until it has been verified on training workers.
        script = Path(__file__).resolve().with_name("cloud_job.sh")

        def resolve(**overrides):
            return subprocess.run(
                ["bash", "-ec", 'source "$1"; swe_storage; echo "$USE_OBS" "${swe_storage_args[@]}"',
                 "bash", str(script)],
                env=dict(PATH=os.environ["PATH"], REGION_NAME="cn-southwest-2", USE_OBS="1", **overrides),
                capture_output=True, text=True)

        for region, site, release in [
            ("cn-north-9", "wulan", "6da8818c3f45481ea72d2a5e8d3f339f"),
            ("cn-southwest-2", "guiyang", "3517b7511fcd4035b7da2c18791fe1c2"),
        ]:
            result = resolve(JOB_REGION=region)
            self.assertEqual(result.returncode, 0, result.stderr)
            mode, *args = result.stdout.split()
            cfg = dict(arg.split("=", 1) for arg in args)
            task = f"/opt/huawei/dataset/huashan_zhh_{site}_turbo/swe_cloud"
            warmup = f"/opt/huawei/dataset/warmup_huashan_zhh_{site}_pfs/ml_data"
            self.assertEqual((mode, cfg["copy_data_to_cache"]), ("0", "false"))
            self.assertEqual(cfg["mount_dataset_mtp_task"], task)
            self.assertEqual(cfg["mount_dataset_ml_data"], warmup)
            self.assertEqual(cfg["data-cache-path"], task + "/megatron_data_cache")
            self.assertTrue(cfg["huashan_obs_mtp_task"].endswith("/" + release))
            self.assertEqual(cfg["huashan_obs_ml_data"], cfg["huashan_obs_mtp_task"] + "/ml_data")
        self.assertEqual(resolve().stdout, resolve(JOB_REGION="cn-north-9").stdout)
        self.assertEqual(resolve(JOB_REGION="unknown").returncode, 2)
        for key in ("MTP_DATASET_HOME", "WARMUP_MTP_DATASET_HOME", "SWE_TOKENIZER_MIRROR_HOME"):
            bad = resolve(JOB_REGION="cn-southwest-2", **{key: "/opt/huawei/dataset/huashan_zhh_wulan_pfs"})
            self.assertEqual(bad.returncode, 2)
            self.assertIn(key, bad.stderr)

    def test_full_job_and_legacy_packed(self):
        # Exercise both phases and the score command without training or touching a real mount.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            jobs = src / "wisemlops/jobs"
            jobs.mkdir(parents=True)
            (jobs.parent / "launch.py").touch()
            here = Path(__file__).resolve().parent
            for p in (here.parents[1] / "wisemlops/jobs").glob("*swe*.sh"):
                script = "\n".join(line for line in p.read_text().splitlines()
                                   if not line.startswith("source /usr/local/Ascend/"))
                (jobs / p.name).write_text(script.replace("local temp_root=/cache", "local temp_root=$TMPDIR") + "\n")
            common = src / "experiments/swe_pretrain"
            common.mkdir(parents=True)
            shutil.copy(here / "cloud_job.sh", common)
            stub = root / "python"
            stub.write_text("""#!/bin/bash
if [[ "$1" == */full_plan.py ]]; then
    [[ $USE_OBS == 0 && "$*" == *"--warmup-home $WARMUP_MTP_DATASET_HOME"* && "$*" != *"--stage"* ]] || exit 2
    if [[ $SWE_TOKENIZER == copy ]]; then
        [[ "$*" == *"--kind copy"* && "$*" == *"--indexed"* && $SWE_UPSTREAM == "$MTP_DATASET_HOME/swe_reference" ]] || exit 2
        echo '59972 1908 62884999458 372fb8b28cb6 {"kind":"copy"}'
    else
        echo '74767 1908 78398042433 998d4f0b69d7 {"kind":"ailab"}'
    fi
    exit
fi
if [[ "$JOB_INDEX" == 5 ]]; then
    [[ "$SWE_D2_ROPE" == C ]] || exit 3
else
    [[ -z "$SWE_D2_ROPE" ]] || exit 3
fi
echo "$SWE_SAVE|$SWE_D2_PATTERN|$SWE_TIE|$SWE_MTP|$SWE_DATA_FORMAT|$SWE_EMBED_NO_WD|$*" >> "$TRACE"
""")
            stub.chmod(0o700)
            (root / "torchrun").symlink_to(stub)
            env = dict(os.environ, PATH=tmp+":"+os.environ["PATH"], TMPDIR=tmp, MTP_SOURCE=str(src),
                       MTP_CODE_DIR=str(root / "run"), MTP_DATASET_HOME=tmp, SWE_SEED="3668", SWE_FFN_HIDDEN_SIZE="680",
                       JOB_REGION="cn-north-9", SWE_TOKENIZER_MIRROR_HOME=tmp, WARMUP_MTP_DATASET_HOME=tmp,
                       MA_NUM_HOSTS="4", MA_NUM_GPUS="8", VC_TASK_INDEX="0",
                       MA_TASK_NAME="test", MA_VJ_NAME="test", SWE_D2_PATTERN=CFCS, SWE_EMBED_NO_WD="1", SWE_EVAL="1",
                       SWE_D2_ROPE="stale", SWE_MODE="full", SWE_DATA_FORMAT="packed", SWE_RUN_ID="", TRACE=str(root / "trace"))

            def recipe(line):
                return [arg for arg in line.split() if not arg.startswith(
                    ("huashan_obs_", "preloaded_tokenizer_dir="))]

            paths = set()
            job1_flags = {}
            for index, pattern, opt, reader in [
                ("1", "", "adam", "indexed"), ("2", CSCF, "muon-legacy", "indexed"),
                ("3", CSCF, "muon-legacy", "indexed"), ("4", CSCF, "muon-legacy", "indexed"),
                ("5", CSCF, "muon-legacy", "indexed"), ("old", "", "adam", "packed")
            ]:
                file = "mtp_pretrain_ailab_swe_22m_d2_tied_nomtp.sh" if index == "old" else "job_launcher_swe.sh"
                Path(env["TRACE"]).write_text("")
                subprocess.run(["bash", str(jobs / file)], cwd=root, env=dict(env, JOB_INDEX=index),
                               capture_output=True, check=True)
                lines = Path(env["TRACE"]).read_text().splitlines()
                self.assertEqual(len(lines), 5)
                first, collect, final, verify, score = lines
                path = first.split("|")[0]
                tie, no_wd = ("0", "1") if index in ("3", "4", "5") else ("1", "")
                self.assertTrue(all(line.startswith(f"{path}|{pattern}|{tie}|0|{reader}|{no_wd}|") for line in lines))
                paths.add(path)
                for stage, phase in enumerate((first, final)):
                    # Jobs 1-3 all use the AILab epoch. Job 4 keeps Job 3's optimizer and switches the stream.
                    if index in ("4", "5"):
                        for arg in ("model_name=copytiktok_swe_r2", "tokenizer_tag=copytiktok_swe_r2",
                                    "tokenizer-type=NullTokenizer", "vocab-size=32767", "train-iters=59972",
                                    "eval-interval=59972", "untie-embeddings-and-output-weights=true",
                                    "copy_data_to_cache=false"):
                            self.assertIn(arg, phase.split())
                        suffix = "_ropec" if index == "5" else ""
                        self.assertIn(f"_copy{suffix}_372fb8b28cb6_dp32_s3668", path)
                        self.assertNotIn("ailab_swe_r2", phase)
                    if index in ("1", "2", "3"):
                        cmd = phase.split("|", 6)[-1].split()
                        self.assertIn("untie-embeddings-and-output-weights=" + ("true" if index == "3" else "false"), cmd)
                        shared = [x for x in cmd if not x.startswith(
                            ("optimizer=", "muon-legacy-", "lr=", "min-lr=", "preloaded_tokenizer_dir=", "untie-embeddings-and-output-weights="))]
                        if index == "1":
                            job1_flags[stage] = shared
                        else:
                            self.assertEqual(job1_flags[stage], shared)
                    self.assertIn(f"optimizer={opt} ", phase)
                    self.assertIn("lr=0.005 min-lr=0.0005" if pattern else "lr=0.0012 min-lr=0.00012", phase)
                    if reader == "indexed":
                        self.assertIn("dataset_name=swe_pretrain_21mix_indexed ", phase)
                        self.assertIn("data_prefixes_and_weights=[part-000_text_document] ", phase)
                        self.assertNotIn("part-000.ids.u16", phase)
                    else:
                        self.assertIn("dataset_name=swe_pretrain_21mix ", phase)
                        self.assertIn("data_prefixes_and_weights=[part-000.ids.u16] ", phase)
                    if pattern:
                        self.assertIn("muon-legacy-ns-steps=5", phase)
                        layout = "untied_embwd0" if index in ("3", "4", "5") else "tied"
                        self.assertIn(f"swe22_r3_indexed_d2_cscfx3_{layout}_nomtp_muon50_", path)
                self.assertIn("exit-interval=120", first)
                steps, view = (59972, "original") if index in ("4", "5") else (74767, "local")
                self.assertIn(f"collect 120 32 {steps} 3668", collect)
                self.assertNotIn("exit-interval", final)
                self.assertIn(f"verify {steps} 32 {steps} 3668", verify)
                self.assertIn(f"swe_dev_{view}", score)
                if index in ("4", "5"):
                    self.assertIn("score_original --copy-distances ", score)
                    self.assertTrue(score.endswith("/copytiktok_swe_r2/tokenizer.json"))
                else:
                    self.assertNotIn("--copy-distances", score)
                    self.assertTrue(score.endswith("score_local"))
                if index != "old":
                    Path(env["TRACE"]).write_text("")
                    south = dict(env, JOB_INDEX=index, JOB_REGION="cn-southwest-2", REGION_NAME="cn-north-9",
                                 REGION_SECRET="do-not-log", EXTRA_REGION="do-not-log")
                    output = subprocess.run(["bash", str(jobs / file)], cwd=root, env=south,
                                            capture_output=True, text=True, check=True).stdout
                    self.assertIn("SWE ENV REGION_NAME=cn-north-9", output)
                    self.assertIn("SWE ENV EXTRA_REGION=<set>", output)
                    self.assertNotIn("REGION_SECRET", output)
                    self.assertNotIn("do-not-log", output)
                    self.assertIn("JOB_REGION=cn-southwest-2 USE_OBS=0", output)
                    south_lines = Path(env["TRACE"]).read_text().splitlines()
                    self.assertEqual(len(south_lines), 5)
                    for pos in (0, 2):
                        self.assertIn("3517b7511fcd4035b7da2c18791fe1c2/ml_data", south_lines[pos])
                        self.assertIn("copy_data_to_cache=false", south_lines[pos])
                        self.assertEqual(recipe(lines[pos]), recipe(south_lines[pos]))
            self.assertEqual(len(paths), 6)
            # Point the old width at a completed job. A new width must still run its own probe.
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "latest_checkpointed_iteration.txt").write_text("74767")
            Path(env["TRACE"]).write_text("")
            subprocess.run(["bash", str(jobs / file)], cwd=root,
                           env=dict(env, JOB_INDEX="old", SWE_FFN_HIDDEN_SIZE="672"),
                           capture_output=True, check=True)
            other = Path(env["TRACE"]).read_text().splitlines()
            self.assertEqual(len(other), 5)
            self.assertTrue(all(line.startswith(path + "_ffn672|") for line in other))
            self.assertIn("ffn-hidden-size=672", other[0])
            self.assertIn("exit-interval=120", other[0])
