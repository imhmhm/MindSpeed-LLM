"""Verify the complete pinned evaluation bundle before writing to the shared dataset mount."""

from pathlib import Path
import argparse
import json
from publish_mix import publish
from full_plan import digest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("upstream", "combined", "pfs"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    hashes = json.loads(Path(__file__).with_name("reference_sha256.json").read_text())
    files = {name: a.upstream / name for name in hashes}
    files["manifest.json"] = a.combined / "manifest.json"
    files["LICENSE.OpenMDW-1.1"] = a.upstream / "LICENSES/OpenMDW-1.1.txt"
    dest = a.pfs / "ml_data/ml_data__ailab_swe_r2/swe_reference"
    for name, path in files.items():
        if digest(path) != hashes[name]:
            raise ValueError(f"Unexpected source: {path}")
        if (dest / name).exists() and digest(dest / name) != hashes[name]:
            raise ValueError(f"Existing reference differs: {name}")
    for name, path in files.items():
        publish(path, dest / name, hashes[name])
    print("Verified", len(files), "reference files in", dest)
