"""
train_models.py - Train and evaluate CNN, DANN and CNCL-IR, then save checkpoints and REAL
evaluation files used by the web application.  Run this separately from the web app.

Usage (Windows PowerShell / cmd or Linux):
    python train_models.py --data-root "C:\\Users\\vaishnavi\\OneDrive\\Desktop\\project\\fer_1000" --epochs 20
    python train_models.py --models cnn dann --epochs 10
    python train_models.py --evaluate-only                  # re-evaluate existing checkpoints
    python train_models.py --raf-root D:\\datasets\\RAF-DB   # DANN target domain + independent target evaluation

Dataset layout (ImageFolder):  <data-root>/train/<emotion>/*.jpg   and   <data-root>/test/<emotion>/*.jpg
The data root can also come from the FER_DATASET_DIR environment variable (see .env.example).

Outputs
  saved_models/CNN_model.pth, DANN_model.pth, CNCL_IR_model.pth
  results/metrics/<KEY>_metrics.json   (metrics, confusion matrix, per-class report, history)
  results/metrics/algorithm_comparison.csv / .xlsx, dataset_info.json
  results/confusion_matrices/*.png, results/graphs/*_training_history.png (if matplotlib is installed)

Architectures, preprocessing (48x48 grayscale, mean/std 0.5) and training recipe are identical to
notebooks/FER_Deep_Learning_Project.ipynb.
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from config import ALGORITHMS, Config
from deep_learning.cncl_ir_model import CNCLIR
from deep_learning.cnn_model import CNN
from deep_learning.dann_model import DANN
from deep_learning.prediction import read_checkpoint

ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED = 42
IMAGE_SIZE = 48
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = list(Config.EMOTION_CLASSES)

EVAL_TF = transforms.Compose([transforms.Grayscale(1), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                              transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
TRAIN_TF = transforms.Compose([transforms.Grayscale(1), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                               transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(10),
                               transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SafeImageFolder(datasets.ImageFolder):
    """ImageFolder that tolerates unreadable files (logged, zero-image fallback) like the notebook."""
    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            return self.transform(self.loader(path)), target
        except Exception as exc:
            print(f"Unreadable image skipped with zero fallback: {path} ({exc})")
            return torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE), target


class DomainView(Dataset):
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, list(indices), transform
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        x, _ = self.base[self.indices[i]]
        return self.transform(x)


class StrongDomainTransform:
    """Synthetic target domain (contrast/brightness/blur shift) used when no RAF-DB is supplied."""
    def __call__(self, x):
        x = x * random.uniform(0.65, 1.25) + random.uniform(-0.25, 0.25)
        if random.random() < 0.5:
            x = F.avg_pool2d(x.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        return x.clamp(-1, 1)


# ------------------------------------------------------------------ forward helpers
def logits_of(model, x):
    if isinstance(model, DANN):
        return model(x, alpha=0.0, return_features=True)[0]
    if isinstance(model, CNCLIR):
        return model(x, return_features=True)[0]
    return model(x)


@torch.no_grad()
def run_eval(model, loader, criterion=None):
    model.eval()
    loss_sum = correct = n = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = logits_of(model, x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item(); n += len(y)
    return loss_sum / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def predict_loader(model, loader):
    model.eval()
    ys, preds = [], []
    start = time.perf_counter()
    for x, y in loader:
        preds.extend(logits_of(model, x.to(DEVICE)).argmax(1).cpu().numpy().tolist())
        ys.extend(y.numpy().tolist())
    return np.array(ys), np.array(preds), time.perf_counter() - start


# ------------------------------------------------------------------ trainers
def save_ckpt(path, model, history, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "class_names": CLASS_NAMES, "history": history, **extra}, path)


def load_best(model, path):
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    return model


def train_cnn(model, train_dl, val_dl, epochs, lr, wd, path):
    model.to(DEVICE)
    ce, opt = nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, start = float("inf"), time.perf_counter()
    for ep in range(epochs):
        model.train(); tl = tc = tn = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            out = model(x); loss = ce(out, y); loss.backward(); opt.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
        vl, va = run_eval(model, val_dl, ce)
        for k, v in zip(hist, [tl / tn, vl, tc / tn, va]): hist[k].append(float(v))
        print(f"[CNN] epoch {ep+1}/{epochs} train loss {tl/tn:.4f} acc {tc/tn:.4f} | val loss {vl:.4f} acc {va:.4f}")
        if vl < best:
            best = vl; save_ckpt(path, model, hist, best_epoch=ep + 1, best_val_loss=float(best))
    return load_best(model, path), hist, time.perf_counter() - start


def train_dann(model, source_dl, target_dl, val_dl, epochs, lr, wd, path):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ce = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "domain_loss": []}
    best, start = float("inf"), time.perf_counter()
    for ep in range(epochs):
        model.train()
        s_it, t_it = iter(source_dl), iter(target_dl)
        steps = max(len(source_dl), len(target_dl))
        tc_loss = td_loss = correct = n = 0
        for step in range(steps):
            try: xs, ys = next(s_it)
            except StopIteration: s_it = iter(source_dl); xs, ys = next(s_it)
            try: xt = next(t_it)
            except StopIteration: t_it = iter(target_dl); xt = next(t_it)
            if isinstance(xt, (list, tuple)): xt = xt[0]
            xs, ys, xt = xs.to(DEVICE), ys.to(DEVICE), xt.to(DEVICE)
            bs, bt = xs.size(0), xt.size(0)
            progress = (ep * steps + step) / max(epochs * steps - 1, 1)
            alpha = 2.0 / (1.0 + math.exp(-10 * progress)) - 1.0
            opt.zero_grad(set_to_none=True)
            logits_s, dom_s = model(xs, alpha=alpha)
            _, dom_t = model(xt, alpha=alpha)
            e_loss = ce(logits_s, ys)
            dom_lbl = torch.cat([torch.zeros(bs, dtype=torch.long), torch.ones(bt, dtype=torch.long)]).to(DEVICE)
            d_loss = ce(torch.cat([dom_s, dom_t]), dom_lbl)
            (e_loss + d_loss).backward(); opt.step()
            tc_loss += e_loss.item() * bs; td_loss += d_loss.item() * (bs + bt)
            correct += (logits_s.argmax(1) == ys).sum().item(); n += bs
        vl, va = run_eval(model, val_dl, ce)
        for k, v in zip(hist, [tc_loss / n, vl, correct / n, va, td_loss / n]): hist[k].append(float(v))
        print(f"[DANN] epoch {ep+1}/{epochs} source loss {tc_loss/n:.4f} | val loss {vl:.4f} acc {va:.4f}")
        if vl < best:
            best = vl; save_ckpt(path, model, hist, best_epoch=ep + 1, best_val_loss=float(best))
    return load_best(model, path), hist, time.perf_counter() - start


def _cncl_losses(model, x, y, ce, w_rec, w_cf, w_cycle, detach):
    logits, recon, ze, zn = model(x)
    cls, rec = ce(logits, y), F.l1_loss(recon, x)
    perm = torch.randperm(x.size(0), device=x.device)
    x_cf = model.decode(ze, zn[perm])                       # counterfactual: swap nuisance codes
    logits_cf, _, ze_cf, zn_cf = model(x_cf)
    d = (lambda t: t.detach()) if detach else (lambda t: t)
    cf = F.kl_div(F.log_softmax(logits_cf, 1), F.softmax(d(logits), 1), reduction="batchmean")
    cycle = F.l1_loss(ze_cf, d(ze)) + F.l1_loss(zn_cf, d(zn[perm]))
    total = cls + w_rec * rec + w_cf * cf + w_cycle * cycle
    return total, cls, rec, cf, cycle, logits


def train_cncl(model, train_dl, val_dl, epochs, lr, wd, path, w_rec=1.0, w_cf=0.5, w_cycle=0.25):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ce = nn.CrossEntropyLoss()
    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "cls_loss", "rec_loss", "cf_loss", "cycle_loss"]}
    best, start = float("inf"), time.perf_counter()
    for ep in range(epochs):
        model.train(); sums = np.zeros(5); correct = n = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            total, cls, rec, cf, cyc, logits = _cncl_losses(model, x, y, ce, w_rec, w_cf, w_cycle, True)
            total.backward(); opt.step()
            sums += np.array([total.item(), cls.item(), rec.item(), cf.item(), cyc.item()]) * len(y)
            correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        model.eval(); vs = vc = vn = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                total, *_, logits = _cncl_losses(model, x, y, ce, w_rec, w_cf, w_cycle, False)
                vs += total.item() * len(y); vc += (logits.argmax(1) == y).sum().item(); vn += len(y)
        vl, va = vs / max(vn, 1), vc / max(vn, 1)
        hist["train_loss"].append(float(sums[0] / n)); hist["val_loss"].append(float(vl))
        hist["train_acc"].append(correct / n); hist["val_acc"].append(float(va))
        for k, v in zip(["cls_loss", "rec_loss", "cf_loss", "cycle_loss"], sums[1:] / n): hist[k].append(float(v))
        print(f"[CNCL-IR] epoch {ep+1}/{epochs} train loss {sums[0]/n:.4f} acc {correct/n:.4f} | val loss {vl:.4f} acc {va:.4f}")
        if vl < best:
            best = vl; save_ckpt(path, model, hist, best_epoch=ep + 1, best_val_loss=float(best))
    return load_best(model, path), hist, time.perf_counter() - start


# ------------------------------------------------------------------ evaluation / outputs
def evaluate(model, loader, class_names):
    y, pred, t = predict_loader(model, loader)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    labels = np.arange(len(class_names))
    return {
        "accuracy": float(accuracy_score(y, pred)), "precision": float(p), "recall": float(r), "f1_score": float(f1),
        "testing_time": float(t), "test_samples": int(len(y)), "class_names": class_names,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "classification_report": classification_report(y, pred, labels=labels, target_names=class_names,
                                                       output_dict=True, zero_division=0),
    }


def save_figures(name, key, metrics, hist, results_dir):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cm = np.array(metrics["confusion_matrix"])
    cdir, gdir = results_dir / "confusion_matrices", results_dir / "graphs"
    cdir.mkdir(parents=True, exist_ok=True); gdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right"); ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set(title=f"{name} confusion matrix", xlabel="Predicted", ylabel="True"); fig.tight_layout()
    fig.savefig(cdir / f"{name}_confusion.png", dpi=200); plt.close(fig)
    if hist:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for ax, (a, b, t) in zip(axs, [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy")]):
            ax.plot(hist[a], label="train"); ax.plot(hist[b], label="validation"); ax.set(title=f"{name} {t}", xlabel="Epoch"); ax.legend()
        fig.tight_layout(); fig.savefig(gdir / f"{key}_training_history.png", dpi=200); plt.close(fig)


def write_comparison(metrics_dir):
    import csv
    rows = []
    for slug, info in ALGORITHMS.items():
        p = metrics_dir / f"{info['key']}_metrics.json"
        if p.is_file():
            m = json.loads(p.read_text())
            rows.append({"Algorithm": info["name"], "Accuracy": m["accuracy"], "Macro Precision": m["precision"],
                         "Macro Recall": m["recall"], "Macro F1": m["f1_score"],
                         "Testing Time (s)": m["testing_time"], "Training Time (s)": m["training_time"]})
    if not rows:
        return
    with open(metrics_dir / "algorithm_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    try:
        import pandas as pd
        pd.DataFrame(rows).to_excel(metrics_dir / "algorithm_comparison.xlsx", index=False)
    except Exception as exc:
        print("Excel summary skipped:", exc)


def count_images(split_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return {c: sum(1 for f in (split_dir / c).rglob("*") if f.suffix.lower() in exts) if (split_dir / c).is_dir() else 0
            for c in CLASS_NAMES}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(Config.DATASET_DIR), help="folder containing train/ and test/")
    ap.add_argument("--raf-root", default=Config.RAF_DB_DIR, help="optional RAF-DB root (train/ [test/]) as DANN target domain")
    ap.add_argument("--models", nargs="+", default=["cnn", "dann", "cncl-ir"], choices=list(ALGORITHMS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--evaluate-only", action="store_true", help="skip training; evaluate existing checkpoints")
    args = ap.parse_args()

    set_seed()
    root = Path(args.data_root)
    train_dir, test_dir = root / "train", root / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise SystemExit(f"Dataset not found. Expected '{train_dir}' and '{test_dir}'. "
                         f"Use --data-root or set FER_DATASET_DIR.")
    print(f"Device: {DEVICE} | dataset: {root}")
    models_dir, results = Path(Config.SAVED_MODELS_DIR), Path(Config.RESULTS_DIR)
    metrics_dir = results / "metrics"; metrics_dir.mkdir(parents=True, exist_ok=True)

    raw = SafeImageFolder(str(train_dir), transform=EVAL_TF)
    if raw.classes != CLASS_NAMES:
        raise SystemExit(f"Class folders {raw.classes} differ from the expected {CLASS_NAMES}. All seven emotion folders are required.")
    targets = np.array([t for _, t in raw.samples])
    strat = targets if min(Counter(targets).values()) >= 2 else None
    tr_idx, va_idx = train_test_split(np.arange(len(raw)), test_size=0.20, random_state=SEED, stratify=strat)
    train_aug, train_eval = SafeImageFolder(str(train_dir), transform=TRAIN_TF), SafeImageFolder(str(train_dir), transform=EVAL_TF)
    kw = dict(num_workers=args.workers, pin_memory=DEVICE.type == "cuda")
    train_dl = DataLoader(Subset(train_aug, tr_idx), batch_size=args.batch_size, shuffle=True, **kw)
    val_dl = DataLoader(Subset(train_eval, va_idx), batch_size=args.batch_size, **kw)
    test_ds = SafeImageFolder(str(test_dir), transform=EVAL_TF)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, **kw)
    print(f"train={len(tr_idx)} validation={len(va_idx)} test={len(test_ds)}")

    # DANN target domain: RAF-DB if given, otherwise a synthetic within-dataset shift (as in the notebook)
    raf_test_dl = None
    if args.raf_root:
        raf = Path(args.raf_root)
        raf_train = SafeImageFolder(str(raf / "train"), transform=EVAL_TF)
        target_ds = DomainView(raf_train, range(len(raf_train)), lambda x: x)
        raf_eval_dir = raf / "test" if (raf / "test").is_dir() else raf / "train"
        raf_test_dl = DataLoader(SafeImageFolder(str(raf_eval_dir), transform=EVAL_TF), batch_size=args.batch_size, **kw)
        print(f"DANN target domain: RAF-DB ({len(raf_train)} images); independent evaluation on {raf_eval_dir}")
    else:
        target_ds = DomainView(train_eval, tr_idx, StrongDomainTransform())
        print("DANN target domain: synthetic within-dataset shift (provide --raf-root for a real second dataset)")
    target_dl = DataLoader(target_ds, batch_size=args.batch_size, shuffle=True, **kw)

    ds_info = {"name": root.name, "classes": CLASS_NAMES, "image_size": IMAGE_SIZE,
               "splits": {"train": count_images(train_dir), "test": count_images(test_dir)},
               "validation_split": 0.20, "target_domain": "RAF-DB" if args.raf_root else "synthetic shift"}
    (metrics_dir / "dataset_info.json").write_text(json.dumps(ds_info, indent=2))

    builders = {"cnn": (CNN, train_cnn), "dann": (DANN, train_dann), "cncl-ir": (CNCLIR, train_cncl)}
    for slug in args.models:
        info = ALGORITHMS[slug]; name, key = info["name"], info["key"]
        ckpt = models_dir / info["file"]; mpath = metrics_dir / f"{key}_metrics.json"
        cls, trainer = builders[slug]
        set_seed()
        model = cls().to(DEVICE)
        old = json.loads(mpath.read_text()) if mpath.is_file() else {}
        if args.evaluate_only:
            if not ckpt.is_file():
                print(f"[{name}] checkpoint missing: {ckpt} - skipped"); continue
            c = read_checkpoint(ckpt); model.load_state_dict(c["model_state_dict"]); hist = c.get("history") or old.get("history")
            train_time = old.get("training_time")
        else:
            print(f"\n=== Training {name} ===")
            if slug == "dann":
                model, hist, train_time = trainer(model, train_dl, target_dl, val_dl, args.epochs, args.lr, args.weight_decay, ckpt)
            else:
                model, hist, train_time = trainer(model, train_dl, val_dl, args.epochs, args.lr, args.weight_decay, ckpt)
        m = evaluate(model, test_dl, CLASS_NAMES)
        m.update({"algorithm": name, "training_time": train_time, "history": hist, "epochs": args.epochs,
                  "evaluation_date": datetime.now().isoformat(timespec="seconds"), "dataset": root.name})
        if raf_test_dl is not None:
            t = evaluate(model, raf_test_dl, CLASS_NAMES)
            m["target_domain"] = {"dataset": "RAF-DB", **{k: t[k] for k in ("accuracy", "precision", "recall", "f1_score", "test_samples")}}
        mpath.write_text(json.dumps(m, indent=2))
        save_figures(name, key, m, hist, results)
        print(f"[{name}] accuracy {m['accuracy']:.4f} precision {m['precision']:.4f} recall {m['recall']:.4f} "
              f"F1 {m['f1_score']:.4f} train {train_time if train_time is None else round(train_time, 1)}s test {m['testing_time']:.2f}s")
    write_comparison(metrics_dir)
    print("\nDone. Start the app with:  python app.py")


if __name__ == "__main__":
    main()
