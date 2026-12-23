"""Evaluate a frozen checkpoint under repeatable image perturbations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.nn import functional as F

from study import build_model, split_metadata
from train import CLASSES, load_brisc

CONDITIONS = ("clean", "noise_sd_0.05", "blur_sigma_1.5", "half_resolution")


def perturb(x, condition, generator):
    if condition == "clean":
        return x
    if condition == "noise_sd_0.05":
        noise = torch.randn(x.shape, generator=generator, device="cpu")
        return (x + 0.05 * noise.to(x.device)).clamp(0, 1)
    if condition == "blur_sigma_1.5":
        axis = torch.arange(-4, 5, device=x.device, dtype=x.dtype)
        k = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0)
        return F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), torch.outer(k, k)[None, None])
    if condition == "half_resolution":
        small = F.interpolate(x, scale_factor=0.5, mode="area")
        return F.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)
    raise ValueError(condition)


def gradcam(model, images, targets=None):
    """Explain a class logit on the final shared feature map. No parameter gradients."""
    model.eval()
    with torch.no_grad():
        features = model.encode(images)[-1]
    with torch.enable_grad():
        features = features.detach().requires_grad_(True)
        logits = model.classifier(features)
        if targets is None:
            targets = logits.argmax(1)
        scores = logits.gather(1, targets[:, None]).sum()
        (gradients,) = torch.autograd.grad(scores, features)
        weights = gradients.mean((2, 3), keepdim=True)
        cam = (features * weights).sum(1, keepdim=True).relu().detach()
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
    return cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)


def summarize(truth, pred, pixels, predicted, intersection):
    truth, pred, pixels, predicted, intersection = map(
        np.asarray, (truth, pred, pixels, predicted, intersection)
    )
    labels = list(range(len(CLASSES)))
    report = classification_report(
        truth, pred, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0
    )
    positive = pixels > 0
    if not positive.any():
        raise ValueError("Cannot score Dice without a nonempty reference mask")
    dice = np.full(len(truth), np.nan)
    dice[positive] = 2 * intersection[positive] / (pixels + predicted)[positive]
    iou = intersection[positive] / (pixels + predicted - intersection)[positive]
    cm = confusion_matrix(truth, pred, labels=labels)
    return {
        "slices": len(truth),
        "correct": int(cm.trace()),
        "accuracy": float(np.mean(truth == pred)),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in CLASSES},
        "confusion_matrix": cm.tolist(),
        "positive_slices": int(positive.sum()),
        "positive_slice_dice": float(dice[positive].mean()),
        "positive_slice_iou": float(iou.mean()),
        "missed_masks": int(np.sum(positive & (predicted == 0))),
        "nonempty_on_empty": int(np.sum(~positive & (predicted > 0))),
        "dice_by_true_class": {
            c: float(dice[positive & (truth == i)].mean())
            for i, c in enumerate(CLASSES)
            if np.any(positive & (truth == i))
        },
    }, dice


@torch.inference_mode()
def evaluate(model, data, indices, condition, batch, seed):
    model.eval()
    _, labels, x, _, masks, *_ = data
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for start in range(0, len(indices), batch):
        ii = indices[start : start + batch]
        images = x[ii].float() / 255
        logits, seg = model(
            perturb(images, condition, rng).contiguous(memory_format=torch.channels_last)
        )
        confidence, pred = logits.softmax(1).max(1)
        ref, guess = masks[ii].bool(), seg > 0
        areas = [a.flatten(1).sum(1) for a in (ref, guess, ref & guess)]
        rows.append(torch.stack([pred, confidence, *areas], 1).cpu())
    table = torch.cat(rows).numpy()
    pred, reference, predicted, intersection = table[:, [0, 2, 3, 4]].astype(np.int64).T
    summary, dice = summarize(labels[indices], pred, reference, predicted, intersection)
    return summary, pred, table[:, 1], dice


def load_model(folder, device):
    config_path = folder / "validation.json"
    config = json.loads(config_path.read_text())["config"] if config_path.exists() else {}
    model = build_model(config.get("encoder", "brainnet"), config.get("attention", False))
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device, memory_format=torch.channels_last).eval()


def audit(data, model_dir, out, split, batch=32, seed=42, cams=8):
    paths, labels, x, _, _, _, val, test = data
    if split not in ("validation", "test"):
        raise ValueError("Choose validation or test")
    indices = val if split == "validation" else test
    model = load_model(model_dir, x.device)
    result = {
        "split": split,
        **split_metadata(data)[split],
        "classes": CLASSES,
        "seed": seed,
        "batch": batch,
        "device": str(x.device),
        "torch_version": str(torch.__version__),
        "checkpoint_sha256": hashlib.sha256((model_dir / "model.pt").read_bytes()).hexdigest(),
        "conditions": {},
    }
    with (out / "errors.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["condition", "file", "truth", "prediction", "score", "dice", "gradcam"])
        for condition in CONDITIONS:
            summary, pred, scores, dice = evaluate(model, data, indices, condition, batch, seed)
            if condition == "clean":
                clean_pred = pred
            summary["class_changes_from_clean"] = int((pred != clean_pred).sum())
            result["conditions"][condition] = summary
            print(
                condition,
                summary["correct"],
                summary["macro_f1"],
                summary["positive_slice_dice"],
                flush=True,
            )
            errors = np.flatnonzero(pred != labels[indices])
            errors = sorted(errors, key=lambda j: -scores[j])
            for rank, j in enumerate(errors):
                i = indices[j]
                name = ""
                if condition == "clean" and rank < cams:
                    name = f"cam_{rank + 1:02d}.png"
                    cam = gradcam(
                        model, x[i : i + 1].float() / 255, torch.tensor([pred[j]], device=x.device)
                    )
                    Image.fromarray((cam[0, 0].cpu().numpy() * 255).round().astype("uint8")).save(
                        out / name
                    )
                writer.writerow(
                    [
                        condition,
                        paths[i].name,
                        CLASSES[labels[i]],
                        CLASSES[pred[j]],
                        float(scores[j]),
                        "" if np.isnan(dice[j]) else dice[j],
                        name,
                    ]
                )
            if condition == "clean":
                with (out / "mask_errors.csv").open("w", newline="") as mf:
                    w = csv.writer(mf)
                    w.writerow(["file", "truth", "positive_slice_dice"])
                    for j in np.argsort(dice):
                        if np.isfinite(dice[j]):
                            w.writerow([paths[indices[j]].name, CLASSES[labels[indices[j]]], dice[j]])
    (out / "robustness.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--model", type=Path, default=Path("artifacts"), help="artifacts or one variant's directory"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cams", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = ap.parse_args()
    if args.batch < 1 or args.threads < 1 or args.cams < 0:
        ap.error("Use positive batch and thread counts, and nonnegative cams")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    data = load_brisc(args.root, args.out, torch.device(args.device))
    audit(data, args.model, args.out, args.split, args.batch, args.seed, args.cams)


if __name__ == "__main__":
    main()
