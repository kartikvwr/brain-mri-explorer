"""Controlled, validation-only experiments for Brain MRI Explorer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn

from train import CLASSES, BrainNet, BRISCData, fit, load_brisc


class CBAM(nn.Module):
    """Channel attention followed by spatial attention at the shared bottleneck."""

    def __init__(self, channels=128, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        channel = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * channel.sigmoid()
        summary = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * self.spatial(summary).sigmoid()


VARIANTS = {
    "baseline": {},
    "cbam": {"attention": True},
    "focal": {"classification": "focal"},
    "bce": {"segmentation": "bce"},
    "dice": {"segmentation": "dice"},
    "resnet18": {"encoder": "resnet18"},
    "resnet50": {"encoder": "resnet50"},
    "efficientnet_b0": {"encoder": "efficientnet_b0"},
    "tune_clean": {"warm_start": True},
    "tune_noise": {"warm_start": True, "augment_noise": True},
}
for backbone in ("resnet18", "resnet50", "efficientnet_b0"):
    VARIANTS[backbone + "_cbam"] = {"encoder": backbone, "attention": True}


def build_model(encoder="brainnet", attention=False, pretrained=False):
    if encoder == "brainnet":
        if pretrained:
            raise ValueError("No ImageNet weights for BrainNet")
        model = BrainNet()
        if attention:
            model.enc4 = nn.Sequential(model.enc4, CBAM())
        return model
    from backbones import TransferBrainNet

    model = TransferBrainNet(encoder, pretrained)
    if attention:
        model.attention = CBAM()
    return model


def subset(data: BRISCData, limit):
    train = data.train
    if limit is not None and limit != len(train):
        if not 0 < limit < len(train):
            raise ValueError("Training limit exceeds split or is non-positive")
        train, _ = train_test_split(
            train, train_size=limit, random_state=42, stratify=data.labels[train]
        )
    return data._replace(train=train)


def compare(data, out, names, epochs, batch, seed=42, pretrained=False):
    rows = []
    for name in names:
        config = {
            "encoder": "brainnet",
            "attention": False,
            "classification": "ce",
            "segmentation": "bce_dice",
        }
        config.update(VARIANTS[name])
        config["pretrained"] = pretrained and config["encoder"] != "brainnet"
        print(name, config, flush=True)
        run = out / name
        run.mkdir(exist_ok=False)
        torch.manual_seed(seed)
        model = build_model(config["encoder"], config["attention"], config["pretrained"])
        if config.get("warm_start"):
            checkpoint = Path(__file__).resolve().parent / "artifacts" / "model.pt"
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            config["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            config["learning_rate"] = 0.0001
        torch.manual_seed(seed)  # Align dropout streams even after adding attention.
        result = fit(
            model,
            data,
            run,
            epochs,
            batch,
            classification=config["classification"],
            segmentation=config["segmentation"],
            seed=seed,
            learning_rate=config.get("learning_rate", 0.001),
            augment_noise=config.get("augment_noise", False),
        )
        result.update(
            config=config,
            classes=CLASSES,
            seed=seed,
            batch=batch,
            device=str(data.images.device),
            torch_version=str(torch.__version__),
            parameters=sum(p.numel() for p in model.parameters()),
        )
        if config["encoder"] != "brainnet":
            import torchvision

            result["torchvision_version"] = str(torchvision.__version__)
        (run / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        macro = result["classification"]["macro avg"]["f1-score"]
        dice = result["positive_slice_dice"]
        rows.append(
            dict(
                variant=name,
                epoch=result["selected_epoch"],
                parameters=result["parameters"],
                macro_f1=macro,
                dice=dice,
                score=macro + dice,
            )
        )
        with (out / "comparison.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        del model
    return rows


def split_metadata(data):
    paths, _, _, _, _, train, val, test = data
    info = {}
    for name, indices in (("train", train), ("validation", val), ("test", test)):
        ordered_names = "\n".join("/".join(paths[i].parts[-3:]) for i in indices)
        info[name] = {
            "count": len(indices),
            "ordered_names_sha256": hashlib.sha256(ordered_names.encode()).hexdigest(),
        }
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root", type=Path, required=True, help="BRISC directory containing classification_task"
    )
    ap.add_argument("--out", type=Path, required=True, help="New directory for this comparison")
    ap.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=["baseline", "cbam", "focal", "bce", "dice"]
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pretrained", action="store_true", help="Use ImageNet weights for torchvision encoders"
    )
    ap.add_argument(
        "--train-limit", type=int, help="Stratified pilot size. Validation is always complete."
    )
    args = ap.parse_args()
    if len(set(args.variants)) != len(args.variants):
        ap.error("Choose each variant once")
    if min(args.epochs, args.batch, args.threads) < 1:
        ap.error("Epochs, batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    data = subset(load_brisc(args.root, args.out, torch.device(args.device)), args.train_limit)
    (args.out / "split_summary.json").write_text(json.dumps(split_metadata(data), indent=2) + "\n")
    (args.out / "train_files.txt").write_text("".join(data.paths[i].name + "\n" for i in data.train))
    compare(data, args.out, args.variants, args.epochs, args.batch, args.seed, args.pretrained)


if __name__ == "__main__":
    main()
