"""Exercise the priority sweep without using accelerators or an active queue."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d2_layout import CSCF, LFM12, CFCS
from r3_lr_extension import extension, request, run_priority


def originals():
    return [dict(steps=1903, limit=dict(docs=11368), trial=dict(
        name="ailab_d2_400m_s3668_" + k + "12", optimizer=opt, mtp=True, tied=False, lr=.0012))
        for k, opt in (("adam", "adam"), ("muon", "muon-legacy"))]


class ExtensionTest(unittest.TestCase):
    def test_sweep(self):
        short = originals()
        rows, pairs = extension(short)
        self.assertEqual(short, originals())
        tr = [j["trial"] for j in rows]
        self.assertEqual(len(set(t["name"] for t in tr)), 13)
        self.assertTrue(all(t["pattern"] == CSCF and t["tied"] and not t["mtp"] for t in tr[:9]))
        self.assertEqual([t["lr"] for t in tr[:5]], [.0012, .0018, .0024, .0036, .0048])
        self.assertEqual(tr[5]["muon_rms"] * tr[5]["lr"], .2 * tr[2]["lr"])
        self.assertEqual([t["lr"] for t in tr[6:9]], [.0012, .0018, .0024])
        self.assertEqual([t["pattern"] for t in tr[9:11]], [LFM12, CFCS])
        self.assertTrue(all(a["limit"] == b["limit"] for a, b in pairs))

    def test_queue_handoff(self):
        short = originals()
        rows, pairs = extension(short)
        started = dict(trial=dict(name="in_flight"))
        calls = []

        def parity(command, **kwargs):
            out = Path(command[2])
            out.write_text(json.dumps(dict(d2=dict(model_code=out.name.split("_")[0]))))
            calls.append("gate:" + kwargs["env"]["SWE_D2_PATTERN"])

        with TemporaryDirectory() as tmp, patch("r3_lr_extension.subprocess.run", side_effect=parity), \
                patch("r3_lr_extension.score", return_value=None), patch("r3_lr_extension.compare", return_value=[]):
            folder = Path(tmp) / "lr_extension"
            folder.mkdir()
            (folder / "plan.json").write_text(json.dumps(request(rows, pairs)))
            (folder / "priority.json").write_text(json.dumps(dict(finish_first="in_flight")))
            run_priority(Path(tmp), short, [started], lambda jobs: calls.append(jobs[0]["trial"]["name"]),
                         lambda *a, **kw: None, lambda stage: None, lambda: None, lambda: "now")
            self.assertEqual(calls[:3], ["in_flight", "gate:" + CSCF, rows[0]["trial"]["name"]])
            self.assertEqual([a[5:] for a in calls if a.startswith("gate:")], [CSCF, LFM12, CFCS])
            self.assertEqual(json.loads((folder / "status.json").read_text())["phase"], "complete")
