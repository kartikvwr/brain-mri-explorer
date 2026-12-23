"""Check published aggregates without loading any original MRI images."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def read_csv(name):
    with (REPORTS / name).open() as fp:
        return list(csv.DictReader(fp))


class PublishedResults(unittest.TestCase):
    def test_reference_checkpoint_and_scores(self):
        audit = json.loads((REPORTS / "robustness.json").read_text())
        original = json.loads((ROOT / "artifacts/metrics.json").read_text())
        weights = (ROOT / "artifacts/model.pt").read_bytes()
        self.assertEqual(audit["checkpoint_sha256"], hashlib.sha256(weights).hexdigest())
        self.assertEqual(audit["classes"], original["classes"])
        clean = audit["conditions"]["clean"]
        self.assertEqual(clean["confusion_matrix"], original["confusion_matrix"])
        self.assertAlmostEqual(clean["positive_slice_dice"], original["positive_slice_dice"])
        for condition in audit["conditions"].values():
            counts = np.array(condition["confusion_matrix"])
            self.assertEqual(counts.sum(), original["test"])
            self.assertEqual(counts.trace(), condition["correct"])
            f1 = 2 * counts.diagonal() / (counts.sum(0) + counts.sum(1))
            self.assertAlmostEqual(f1.mean(), condition["macro_f1"])
            self.assertEqual(condition["positive_slices"], original["positive_slices"])

    def test_selection_and_paired_comparisons(self):
        rows = read_csv("validation.csv")
        chosen = {}
        for name in {r["variant"] for r in rows}:
            curve = [r for r in rows if r["variant"] == name]
            self.assertEqual([r["epoch"] for r in curve], ["1", "2"])
            pick = [r for r in curve if r["selected"] == "True"]
            self.assertEqual(len(pick), 1)
            best = max(curve, key=lambda r: float(r["macro_f1"]) + float(r["positive_slice_dice"]))
            self.assertEqual(pick[0], best)
            chosen[name] = best
        for name in (
            "baseline",
            "cbam",
            "focal",
            "bce",
            "dice",
            "resnet18",
            "resnet50",
            "efficientnet_b0",
            "efficientnet_b0_cbam",
            "tune_clean",
            "tune_noise",
        ):
            self.assertIn(name, chosen)
        split = json.loads((REPORTS / "split_summary.json").read_text())
        stress = read_csv("noise_validation.csv")
        for variant in ("tune_clean", "tune_noise"):
            results = {r["condition"]: r for r in stress if r["variant"] == variant}
            self.assertEqual(len(results), 4)
            self.assertTrue(
                all(int(r["slices"]) == split["validation"]["count"] for r in results.values())
            )
            for metric in ("macro_f1", "positive_slice_dice"):
                self.assertAlmostEqual(float(results["clean"][metric]), float(chosen[variant][metric]))
