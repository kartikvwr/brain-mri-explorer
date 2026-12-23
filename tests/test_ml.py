"""Offline tests. No dataset or pretrained-weight downloads."""

import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from audit import CONDITIONS, audit, gradcam, load_model, perturb, summarize
from study import build_model, compare, split_metadata, subset
from train import (
    CLASSES,
    SIZE,
    BrainNet,
    add_training_noise,
    load_brisc,
    multitask_loss,
)


def setUpModule():
    torch.set_num_threads(2)


class Models(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.images = torch.rand(2, 1, SIZE, SIZE)

    def test_demo_checkpoint(self):
        net = load_model(Path(__file__).resolve().parents[1] / "artifacts", "cpu")
        with torch.no_grad():
            a, b = net(self.images)
        self.assertEqual(tuple(a.shape), (2, len(CLASSES)))
        self.assertEqual(b.shape, self.images.shape)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())

    def test_cbam_gradients(self):
        model = build_model(attention=True)
        a, b = model(self.images)
        loss = multitask_loss(a, b, torch.tensor([0, 2]), torch.zeros_like(b), "focal")
        loss.backward()
        attention = model.enc4[-1]
        for p in (
            attention.spatial.weight,
            attention.mlp[0].weight,
            model.mask.weight,
            model.classifier[-1].weight,
        ):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)

    @unittest.skipUnless(importlib.util.find_spec("torchvision"), "optional torchvision")
    def test_encoder_shapes_without_downloads(self):
        for name in ("resnet18", "resnet50", "efficientnet_b0"):
            with self.subTest(encoder=name), torch.no_grad():
                model = build_model(name, attention=True).eval()
                logits, mask = model(self.images)
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertEqual(mask.shape, self.images.shape)
                self.assertTrue(torch.isfinite(mask).all())
                del model

    def test_gradcam_uses_requested_class(self):
        model = BrainNet().eval()
        with torch.no_grad():
            model.classifier[-1].weight[0].fill_(1)
            model.classifier[-1].weight[1].fill_(-1)
        maps = gradcam(model, self.images, torch.tensor([0, 1]))
        self.assertEqual(maps.shape, self.images.shape)
        self.assertTrue(torch.isfinite(maps).all())
        self.assertAlmostEqual(float(maps[0].max()), 1)
        self.assertEqual(float(maps[1].max()), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_loss_matches_original_and_single_changes(self):
        z = torch.randn(2, 4)
        y = torch.tensor([0, 1])
        s = torch.randn(2, 1, 8, 8)
        m = torch.zeros_like(s)
        m[0, :, :4] = 1
        p = s.sigmoid().flatten(1)
        t = m.flatten(1)
        dice = 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean()
        ce = F.cross_entropy(z, y)
        bce = F.binary_cross_entropy_with_logits(s, m)
        torch.testing.assert_close(multitask_loss(z, s, y, m), ce + bce + dice)
        torch.testing.assert_close(multitask_loss(z, s, y, m, "ce", "dice"), ce + dice)
        torch.testing.assert_close(multitask_loss(z, s, y, m, "ce", "bce"), ce + bce)
        prob = z.softmax(1)[range(2), y]
        expected = (-(1 - prob).square() * prob.log()).mean()
        torch.testing.assert_close(multitask_loss(z, s, y, m, "focal"), expected + bce + dice)
        with self.assertRaises(ValueError):
            multitask_loss(z, s, y, m, "invalid")

    def test_perturbations_are_repeatable(self):
        original = self.images.clone()
        for name in CONDITIONS:
            out = perturb(self.images, name, torch.Generator().manual_seed(42))
            again = perturb(self.images, name, torch.Generator().manual_seed(42))
            torch.testing.assert_close(out, again)
            self.assertEqual(out.shape, self.images.shape)
            self.assertTrue(out.min() >= 0 and out.max() <= 1)
            self.assertEqual(torch.equal(out, original), name == "clean")
        torch.testing.assert_close(self.images, original)
        with self.assertRaises(ValueError):
            perturb(self.images, "typo", None)

    def test_training_noise_is_seeded_and_mixed(self):
        batch = torch.full((32, 1, 16, 16), 0.5)
        noisy = add_training_noise(batch, torch.Generator().manual_seed(43))
        again = add_training_noise(batch, torch.Generator().manual_seed(43))
        torch.testing.assert_close(noisy, again)
        changed = (noisy != batch).flatten(1).any(1)
        self.assertTrue(changed.any() and not changed.all())
        self.assertTrue((batch == 0.5).all())

    def test_cbam_retains_baseline_initialization(self):
        torch.manual_seed(42)
        baseline = build_model()
        torch.manual_seed(42)
        attention = build_model(attention=True)
        for name, param in baseline.state_dict().items():
            actual = attention.state_dict()[name.replace("enc4.", "enc4.0.")]
            torch.testing.assert_close(actual, param, rtol=0, atol=0)

    def test_mask_denominators_and_class_order(self):
        report, dice = summarize([0, 1, 2, 3], [0, 2, 2, 3], [4, 4, 0, 2], [4, 0, 10, 2], [4, 0, 0, 1])
        self.assertAlmostEqual(report["positive_slice_dice"], 0.5)
        self.assertAlmostEqual(report["positive_slice_iou"], (1 + 1 / 3) / 3)
        self.assertEqual(report["missed_masks"], 1)
        self.assertEqual(report["nonempty_on_empty"], 1)
        self.assertTrue(np.isnan(dice[2]))
        self.assertEqual(report["confusion_matrix"][1][2], 1)
        self.assertEqual(report["correct"], 3)


class SmallRun(unittest.TestCase):
    def test_split_train_reload_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, size in (("test", 1), ("train", 9)):
                for c, name in enumerate(CLASSES):
                    images = root / "classification_task" / split / name
                    masks = root / "segmentation_task" / split / "masks"
                    images.mkdir(parents=True)
                    masks.mkdir(parents=True, exist_ok=True)
                    for j in range(size):
                        # The first image in each class is duplicated across splits.
                        stem = f"{name}-{j}"
                        Image.new("L", (20, 20), c * 50 + j * 4).save(images / (stem + ".jpg"))
                        if name != "no_tumor":
                            Image.new("L", (20, 20), 255).save(masks / (stem + ".png"))
            data = load_brisc(root, root, torch.device("cpu"))
            with (root / "splits.csv").open() as fp:
                hashes = [r["input_sha256"] for r in csv.DictReader(fp)]
            self.assertEqual(len(hashes), len(set(hashes)))
            self.assertEqual(len(hashes), 36)
            self.assertEqual(len(data.test), 4)
            partial = subset(data, 16)
            self.assertTrue(set(partial.train) <= set(data.train))
            self.assertEqual(split_metadata(data)["validation"], split_metadata(partial)["validation"])
            self.assertEqual(split_metadata(partial), split_metadata(subset(data, 16)))
            with redirect_stdout(io.StringIO()):
                rows = compare(partial, root, ["cbam"], epochs=1, batch=4)
                run = root / "cbam"
                self.assertFalse((run / "test_predictions.csv").exists())
                self.assertNotIn("test", json.loads((run / "validation.json").read_text()))
                result = audit(data, run, root, "validation", batch=4, cams=1)
            self.assertEqual(rows[0]["epoch"], 1)
            self.assertAlmostEqual(rows[0]["macro_f1"], result["conditions"]["clean"]["macro_f1"])
            self.assertEqual(set(result["conditions"]), set(CONDITIONS))
            with self.assertRaises(FileExistsError), redirect_stdout(io.StringIO()):
                compare(partial, root, ["cbam"], 1, 4)


if __name__ == "__main__":
    unittest.main()
