"""Train and evaluate a two-head MRI model on the BRISC 2025 directory layout."""
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
SIZE = 128


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b),
                         nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class BrainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(1, 16, 2)
        self.enc2 = block(16, 32, 2)
        self.enc3 = block(32, 64, 2)
        self.enc4 = block(64, 128, 2)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(.2), nn.Linear(512, 4))
        self.dec3 = block(128 + 64, 48)
        self.dec2 = block(48 + 32, 24)
        self.dec1 = block(24 + 16, 16)
        self.mask = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.enc4(c)
        v = d
        for skip, decoder in [(c, self.dec3), (b, self.dec2), (a, self.dec1)]:
            v = decoder(torch.cat((F.interpolate(v, scale_factor=2, mode="nearest"), skip), 1))
        return self.classifier(d), F.interpolate(self.mask(v), scale_factor=2, mode="bilinear", align_corners=False)


def pixels(im):
    return np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def main(root, out, epochs, batch):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, r2_score

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((root / "classification_task").glob("*/*/*.jpg"))
    if not paths:
        raise ValueError(f"No classification images at {root}")

    def load(path):
        split, label = path.parts[-3:-1]
        with Image.open(path) as im:
            arr = pixels(im)
        mask = np.zeros_like(arr)
        if label != "no_tumor":
            maskpath = root / "segmentation_task" / split / "masks" / (path.stem + ".png")
            with Image.open(maskpath) as im:
                mask = (np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0).astype("uint8")
        return arr, mask, CLASSES.index(label), hashlib.sha256(arr.tobytes()).hexdigest()

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(load, paths))
    labels = np.array([r[2] for r in rows])
    # Keep the official test side first when identical model inputs span splits.
    seen, kept = set(), {"train": [], "test": []}
    for i, p in enumerate(paths):
        key = rows[i][3]
        if key not in seen:
            kept[p.parts[-3]].append(i)
            seen.add(key)
    train, val = train_test_split(kept["train"], test_size=.15, random_state=42, stratify=labels[kept["train"]])
    test = kept["test"]
    with (out / "splits.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split","file","input_sha256"])
        for name, indices in [("train",train),("validation",val),("test",test)]:
            writer.writerows((name,paths[i].name,rows[i][3]) for i in indices)
    x = torch.from_numpy(np.stack([r[0] for r in rows])[:,None]).to(device)
    y = torch.from_numpy(labels).to(device)
    masks = torch.from_numpy(np.stack([r[1] for r in rows])[:,None]).to(device)
    del rows
    model = BrainNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type=="cuda")

    def inputs(ii):
        return x[ii].float().contiguous(memory_format=torch.channels_last)/255

    @torch.inference_mode()
    def evaluate(indices):
        model.eval()
        pred, inter, total, union, truth_area, pred_area = [], [], [], [], [], []
        for ii in np.array_split(indices, (len(indices)+batch-1)//batch):
            logits, seg = model(inputs(ii))
            p, t = seg > 0, masks[ii].bool()
            pred.extend(logits.argmax(1).cpu().tolist())
            for dest, v in [(inter,p&t),(union,p|t),(truth_area,t),(pred_area,p)]:
                dest.extend(v.flatten(1).sum(1).cpu().tolist())
        t, p, hits = map(np.asarray, (truth_area, pred_area, inter))
        positives = t > 0
        dice = 2*hits[positives]/(p+t)[positives]
        iou = hits[positives]/np.array(union)[positives]
        report = classification_report(labels[indices],pred,target_names=CLASSES,output_dict=True,zero_division=0)
        return dict(classification=report, confusion_matrix=confusion_matrix(labels[indices],pred).tolist(),
                    positive_slice_dice=float(dice.mean()),positive_slice_iou=float(iou.mean()),positive_slices=int(positives.sum()),
                    area_fraction_rmse=float(np.sqrt(np.mean(((p-t)/SIZE**2)**2))),area_fraction_r2=r2_score(t,p)), list(zip(pred,t,p,hits))

    best, history = -1, []
    for epoch in range(1,epochs+1):
        start = time.monotonic()
        model.train()
        order = rng.permutation(train)
        for ii in np.array_split(order, (len(order)+batch-1)//batch):
            image, mask = inputs(ii), masks[ii].float()
            if rng.random()<.5:
                image, mask = image.flip([-1]), mask.flip([-1])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",enabled=device.type=="cuda"):
                logits, seg = model(image)
                prob = seg.float().sigmoid()
                dims = (1,2,3)
                dice_loss = 1-((2*(prob*mask).sum(dims)+1)/(prob.sum(dims)+mask.sum(dims)+1)).mean()
                loss = F.cross_entropy(logits,y[ii])+F.binary_cross_entropy_with_logits(seg,mask)+dice_loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        scheduler.step()
        metrics,_ = evaluate(val)
        f1 = metrics["classification"]["macro avg"]["f1-score"]
        dice = metrics["positive_slice_dice"]
        history.append(dict(epoch=epoch,macro_f1=f1,dice=dice,seconds=time.monotonic()-start))
        print(history[-1],flush=True)
        if f1+dice > best:
            best, selected = f1+dice, epoch
            torch.save(model.state_dict(),out/"model.pt")
    model.load_state_dict(torch.load(out/"model.pt",map_location=device,weights_only=True))
    final, predictions = evaluate(test)
    with (out/"test_predictions.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(["filename","truth","prediction","truth_pixels","predicted_pixels","intersection"])
        w.writerows((paths[i].name,CLASSES[labels[i]],CLASSES[p],t,a,h) for i,(p,t,a,h) in zip(test,predictions))
    final.update(classes=CLASSES, selected_epoch=selected, history=history, train=len(train), validation=len(val),
                 test=len(test), duplicates_removed=len(paths)-len(seen),device=str(device),
                 hardware=torch.cuda.get_device_name(0) if device.type=="cuda" else str(device),torch_version=str(torch.__version__))
    (out/"metrics.json").write_text(json.dumps(final,indent=2))
    print("Finished",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path)
    ap.add_argument("--out",type=Path,default=Path("artifacts"))
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--batch",type=int,default=64)
    args=ap.parse_args()
    root=args.root or next(Path("/kaggle/input").rglob("classification_task")).parent
    main(root,args.out,args.epochs,args.batch)
