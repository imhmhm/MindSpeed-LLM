"""Estimate d2 training time from the current AILab 20+100 probe, excluding non-training time."""

import argparse
import csv
import json
from pathlib import Path


def forecast(root, output):
    folder = root / "ailab_d2_400m_s3668"
    probe = json.loads((folder / "probe.json").read_text())
    trial = json.loads((folder / "plan.json").read_text())
    release = json.loads((root / "release.json").read_text())
    plans = json.loads((root / "preflight.json").read_text())
    assert trial["arm"] == "d2" and trial["tokenizer"] == release["kind"] == "ailab"
    assert all(trial[key] == release[key] for key in ("template_sha256", "tokenizer_sha256"))
    assert probe["valid"] and sorted(probe["gradient_probe_ranks"]) == list(range(8))
    assert probe["seq"] == 32768 and probe["GBS"] == probe["npu"] == 8
    assert probe["steady_window"] == [21, 120]
    speed = probe["tokens_s_npu"]
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "tokens",
                "DP_GBS",
                "updates",
                "padding",
                "baseline_tokens_s_npu",
                "assumed_efficiency",
                "training_hours",
                "npu_hours",
            ]
        )
        for tier, tokens in (
            ("0.4B", 400_000_000),
            ("2B", 2_000_000_000),
            ("20B", 20_000_000_000),
            ("SWE-one-pass", release["tokens"]),
            ("100B-budget", 100_000_000_000),
        ):
            for world, eta in ((8, 1.00), (16, 0.95), (32, 0.90), (64, 0.85), (128, 0.80)):
                batch = world * probe["seq"]
                steps = (tokens + batch - 1) // batch
                # Only the one-pass run pads instead of rounding a nominal budget up to full batches.
                padding = 0
                if tier == "SWE-one-pass":
                    plan = plans[str(world)]
                    padding = steps * batch - tokens
                    assert plan["manifest_sha256"] == release["ready_sha256"]
                    assert plan["steps"] == steps and plan["tail_masked"] == padding
                hours = steps * probe["seq"] / (speed * eta * 3600)
                writer.writerow(
                    [
                        tier,
                        tokens,
                        world,
                        steps,
                        padding,
                        round(speed, 3),
                        eta,
                        round(hours, 4),
                        round(world * hours, 3),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    forecast(a.results, a.output)
