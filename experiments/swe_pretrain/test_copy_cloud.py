"""CopyTikTok cloud guards. No Ascend, training data or cloud mounts required."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from full_plan import prepare_tokenizer, prepare
from matched_dev import PUBLISHED


class CopyCloudTest(TestCase):
    def test_copy_requires_indexed(self):
        with self.assertRaisesRegex(ValueError, "IndexedDataset"):
            prepare(Path("/unused"), 32, kind="copy")

    def test_copy_tokenizer_and_conjugates(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / "hf_model/copytiktok_swe_r2"
            root.mkdir(parents=True)
            files = {"tokenizer.json": b"tokenizer", "conjugates.npy": b"pairs"}
            hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
            for name, data in files.items():
                (root / name).write_bytes(data)
            with patch.dict(PUBLISHED, tokenizer_sha256=hashes["tokenizer.json"]), \
                    patch.object(Path, "read_text", return_value=json.dumps(hashes)):
                prepare_tokenizer(home, PUBLISHED, 0, home / "snapshot")
                self.assertEqual((home / "snapshot/conjugates.npy").read_bytes(), b"pairs")
                with self.assertRaisesRegex(ValueError, "Wrong CopyTikTok"):
                    prepare_tokenizer(home, dict(PUBLISHED, bos=1), 0)
                (root / "conjugates.npy").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    prepare_tokenizer(home, PUBLISHED, 0)


class DistanceTest(TestCase):
    def test_distance_bands(self):
        import numpy as np
        from copy_distances import distance_bands

        for gap, band in [(256, 1), (257, 2), (1024, 2), (1025, 3)]:
            ids = np.arange(gap + 2)
            canon = ids.copy()
            canon[-2:] = (0, 1)
            full = [(0, len(ids), 0, False)]
            groups = distance_bands(ids, canon, full)
            self.assertTrue(np.all(groups[:-1] == 0))
            self.assertEqual(groups[-1], band)
            windows = [(0, gap + 1, 0, False), (1, gap + 2, gap + 1, False)]
            self.assertEqual(distance_bands(ids, canon, windows)[-1], 4)

    def test_nearest_and_conservation(self):
        import numpy as np
        from copy_distances import aggregate, distance_bands, totals

        ids = np.array([10, 11, 10, 11, 10, 11])
        windows = [(0, 5, 0, False), (2, 6, 5, False)]
        groups = distance_bands(ids, np.arange(12), windows)
        self.assertEqual(groups.tolist(), [0, 0, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            totals([1, 2, 0, 0, 0], [1, 2, 0, 0, 0], 3, 4.)
        t = totals([1, 2, 0, 0, 0], [1, 2, 0, 0, 0], 3, 3.)
        report = aggregate([dict(tokens=3, bits=3., distance=t)], 10)
        self.assertAlmostEqual(sum(g["bpb_contribution"] for g in report.values()), 0.3)
        self.assertIsNone(report["outside_context"]["bits_per_token"])
