import argparse
import json
import os
import shutil
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from classification.models import build_model, count_params

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
THRESHOLDS = np.round(np.linspace(0, 1, 101), 2)


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_split(proc, sp, device):
    d = np.load(os.path.join(proc, "cls", f"{sp}.npz"), allow_pickle=True)
    X = torch.from_numpy(d["X"]).permute(0, 3, 1, 2).contiguous().to(device)
    y = torch.from_numpy(d["y"]).to(device)
    return X, y


def prep(xb, train, size=None, strong=False):
    x = xb.float() / 255.0
    if train:
        b = x.shape[0]
        m = lambda: (torch.rand(b, 1, 1, 1, device=x.device) < 0.5)
        x = torch.where(m(), x.flip(3), x)
        x = torch.where(m(), x.flip(2), x)
        x = torch.where(m(), x.transpose(2, 3), x)
        if strong:
            ang = (torch.rand(b, device=x.device) - 0.5) * 0.5
            sc = 1 + (torch.rand(b, device=x.device) - 0.5) * 0.4
            tx, ty = ((torch.rand(2, b, device=x.device) - 0.5) * 0.2)
            cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
            theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            blur = F.avg_pool2d(x, 3, 1, 1)
            x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.25, blur, x)
        x = x * (1 + 0.25 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)) + 0.1 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
        x = x * (1 + 0.1 * (torch.rand(b, 3, 1, 1, device=x.device) - 0.5))
        x = x.clamp(0, 1)
    if size and size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


class FocalLoss(nn.Module):
    def __init__(self, weight, gamma=2.0, smoothing=0.05):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, logits, y):
        logp = F.log_softmax(logits, 1)
        ce = F.nll_loss(logp, y, reduction="none") * (1 - self.smoothing) - self.smoothing * logp.mean(1)
        pt = logp.gather(1, y[:, None]).squeeze(1).exp()
        return ((1 - pt) ** self.gamma * ce * self.weight[y]).sum() / self.weight[y].sum()


def macro_prf(y, prob, t, labels):
    conf = prob.max(1)
    pred = np.where(conf >= t, prob.argmax(1), -1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    return p, r, f, pred


def curves(y, prob, labels):
    out = {"t": THRESHOLDS.tolist(), "P": [], "R": [], "F1": []}
    for t in THRESHOLDS:
        p, r, f, _ = macro_prf(y, prob, t, labels)
        out["P"].append(float(p.mean()))
        out["R"].append(float(r.mean()))
        out["F1"].append(float(f.mean()))
    return out


@torch.no_grad()
def predict(model, X, bs=1024, logits=False, size=None):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=X.is_cuda):
            outs.append(model(prep(X[i:i + bs], False, size)).float())
    out = torch.cat(outs)
    return out if logits else out.softmax(1).cpu().numpy()


def summary(y, prob, t, labels, names):
    p, r, f, pred = macro_prf(y, prob, t, labels)
    P, R, F1 = float(p.mean()), float(r.mean()), float(f.mean())
    return {
        "precision_macro": P, "recall_macro": R, "f1_macro": F1,
        "S_cls": 0.2 * P + 0.2 * R + 0.6 * F1,
        "accuracy": float((pred == y).mean()),
        "per_class": {names[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int((y == c).sum())} for i, c in enumerate(labels)},
    }, pred


def plot_all(out_dir, name, hist, cv, ct, tstar, y, pred, labels, names, test_sum):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set(title=f"{name}: loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train")
    ax[1].plot(hist["val_acc"], label="val")
    ax[1].plot(hist["val_f1"], label="val macro-F1")
    ax[1].set(title="accuracy / F1", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_loss_acc.png"), dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, c, title in ((ax[0], cv, "validation"), (ax[1], ct, "test")):
        for k, col in (("P", "#1E88E5"), ("R", "#E53935"), ("F1", "#43A047")):
            a.plot(c["t"], c[k], label=f"{k}(t)", color=col)
        a.axvline(tstar, ls="--", color="k", label=f"t*={tstar:.2f} (val)")
        a.set(title=f"{name}: macro P/R/F1 vs threshold ({title})", xlabel="t", ylim=(0, 1.02))
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_PRF_threshold.png"), dpi=130)
    plt.close(fig)
    lab = labels + [-1]
    cm = confusion_matrix(y, pred, labels=lab).astype(float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm[:-1], cmap="Blues", vmin=0, vmax=1)
    ticks = [names[c] for c in labels] + ["abstain"]
    ax.set_xticks(range(len(lab)), ticks, rotation=90)
    ax.set_yticks(range(len(labels)), ticks[:-1])
    ax.set(title=f"{name}: test confusion matrix (row-normalised)", xlabel="predicted", ylabel="true")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_confusion_matrix.png"), dpi=130)
    plt.close(fig)
    pc = test_sum["per_class"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ks = list(pc)
    ax.bar(np.arange(len(ks)) - 0.27, [pc[k]["precision"] for k in ks], 0.27, label="P")
    ax.bar(np.arange(len(ks)), [pc[k]["recall"] for k in ks], 0.27, label="R")
    ax.bar(np.arange(len(ks)) + 0.27, [pc[k]["f1"] for k in ks], 0.27, label="F1")
    ax.set_xticks(range(len(ks)), ks, rotation=60)
    ax.set(title=f"{name}: per-class test metrics @ t*", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_per_class.png"), dpi=130)
    plt.close(fig)


def update_stats(path, entry):
    stats = []
    if os.path.exists(path):
        with open(path) as f:
            stats = json.load(f)
    stats = [s for s in stats if s["config_name"] != entry["config_name"]] + [entry]
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: subsample each split")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "config.yml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "data_mapping.json")) as f:
        mapping = json.load(f)
    tc = next(t for t in cfg["classification"]["trials"] if t["name"] == a.trial)
    seed = a.seed if a.seed is not None else cfg["seed"]
    epochs = a.epochs or tc["epochs"]
    set_seed(seed)
    names = {c["id"] - 1: c["designator"] for c in mapping["classes"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = os.path.join(ROOT, cfg["data"]["processed_dir"])
    out_dir = os.path.join(ROOT, "results", "classification")
    ck_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    Xtr, ytr = load_split(proc, "train", device)
    Xva, yva = load_split(proc, "val", device)
    Xte, yte = load_split(proc, "test", device)
    if a.limit:
        Xtr, ytr, Xva, yva, Xte, yte = Xtr[:a.limit], ytr[:a.limit], Xva[:a.limit], yva[:a.limit], Xte[:a.limit], yte[:a.limit]
    counts = torch.bincount(ytr, minlength=25).float()
    w = torch.where(counts > 0, (counts.sum() / counts.clamp(min=1)) ** 0.5, torch.zeros_like(counts))
    w = (w / w[counts > 0].mean()).to(device)
    model = build_model(tc["arch"], 25, tc["pretrained"], tc["freeze_backbone"]).to(device)
    total, trainable = count_params(model)
    print(f"{a.trial}: total={total:,} trainable={trainable:,}", flush=True)
    crit = FocalLoss(w) if tc["loss"] == "focal" else nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["lr"], weight_decay=0.02)
    bs = a.batch_size or cfg["classification"]["batch_size"]
    steps = (len(Xtr) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=epochs * steps, pct_start=0.15)
    if tc["sampler"] == "sqrt_balanced":
        sw = (1.0 / counts.clamp(min=1) ** 0.5)[ytr.cpu()]
    else:
        sw = torch.ones(len(ytr))
    size, strong = tc.get("input_size"), tc.get("aug") == "strong"
    labels_val = sorted(set(yva.tolist()))
    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1")}
    best_f1, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = torch.multinomial(sw, len(ytr), replacement=True) if tc["sampler"] != "none" else torch.randperm(len(ytr))
        idx = idx.to(device)
        tl, tc_, n = 0.0, 0, 0
        for i in range(steps):
            b = idx[i * bs:(i + 1) * bs]
            x, y = prep(Xtr[b], True, size, strong), ytr[b]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
            tc_ += (logits.argmax(1) == y).sum().item()
            n += len(b)
        lva = predict(model, Xva, logits=True, size=size)
        vl = float(crit(lva, yva).item())
        pva = lva.softmax(1).cpu().numpy()
        yv = yva.cpu().numpy()
        vf1 = float(macro_prf(yv, pva, 0.0, labels_val)[2].mean())
        hist["train_loss"].append(tl / n)
        hist["val_loss"].append(vl)
        hist["train_acc"].append(tc_ / n)
        hist["val_acc"].append(float((pva.argmax(1) == yv).mean()))
        hist["val_f1"].append(vf1)
        print(f"ep {ep + 1}/{epochs} train_loss={tl / n:.4f} val_loss={vl:.4f} val_acc={hist['val_acc'][-1]:.4f} val_f1={vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1, best_state = vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    runtime = time.time() - t0
    model.load_state_dict(best_state)
    yv, yt = yva.cpu().numpy(), yte.cpu().numpy()
    pva, pte = predict(model, Xva, size=size), predict(model, Xte, size=size)
    cv = curves(yv, pva, labels_val)
    tstar = float(THRESHOLDS[int(np.argmax(cv["F1"]))])
    labels_test = sorted(set(yt.tolist()))
    ct = curves(yt, pte, labels_test)
    val_sum, _ = summary(yv, pva, tstar, labels_val, names)
    test_sum, pred = summary(yt, pte, tstar, labels_test, names)
    run_name = a.trial if a.seed is None else f"{a.trial}_seed{seed}"
    ck_name = f"{run_name}.ckpt"
    torch.save({"arch": tc["arch"], "num_classes": 25, "state_dict": best_state, "threshold": tstar, "crop_size": cfg["classification"]["crop_size"], "crop_pad": cfg["classification"]["crop_pad"], "input_size": size or cfg["classification"]["crop_size"], "config_name": a.trial, "val_S_cls": val_sum["S_cls"]}, os.path.join(ck_dir, ck_name))
    plot_all(out_dir, run_name, hist, cv, ct, tstar, yt, pred, labels_test, names, test_sum)
    entry = {
        "config_name": run_name, "seed": seed, "epochs": epochs,
        "total_params": total, "trainable_params": trainable,
        "train_loss": hist["train_loss"], "val_loss": hist["val_loss"],
        "val_metrics": val_sum, "test_metrics": test_sum,
        "threshold": tstar, "data_ratio": cfg["data"]["data_ratio"],
        "runtime": round(runtime, 1), "checkpoint_name": ck_name,
        "architecture": tc["arch"], "pretrained": tc["pretrained"], "freeze_backbone": tc["freeze_backbone"],
        "loss": tc["loss"], "sampler": tc["sampler"], "lr": tc["lr"],
        "input_size": size or cfg["classification"]["crop_size"], "augmentation": tc.get("aug", "basic"),
        "threshold_curve_val": cv, "threshold_curve_test": ct,
    }
    stats = update_stats(os.path.join(out_dir, "classification_stats.json"), entry)
    best = max(stats, key=lambda s: s["val_metrics"]["S_cls"])
    shutil.copy(os.path.join(ck_dir, best["checkpoint_name"]), os.path.join(ck_dir, "best_classification.ckpt"))
    print(json.dumps({k: entry[k] for k in ("config_name", "trainable_params", "threshold", "runtime")}), flush=True)
    print(f"VAL S_cls={val_sum['S_cls']:.4f}  TEST P={test_sum['precision_macro']:.4f} R={test_sum['recall_macro']:.4f} F1={test_sum['f1_macro']:.4f} S_cls={test_sum['S_cls']:.4f}", flush=True)
    print(f"best-by-val so far: {best['config_name']}", flush=True)


if __name__ == "__main__":
    main()
