import argparse
import json
import os
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def evaluate(model, data, split, imgsz, batch, name):
    r = model.val(data=data, split=split, imgsz=imgsz, batch=batch, conf=0.001, iou=0.6, plots=True,
                  project=os.path.join(ROOT, "runs", "seg_eval"), name=f"{name}_{split}", exist_ok=True, verbose=False)
    seg = r.seg
    present = np.array(seg.ap_class_index, dtype=int)
    return r, seg, present


def f1_vs_conf(seg):
    px = np.asarray(seg.px)
    f1 = np.asarray(seg.f1_curve)
    p = np.asarray(seg.p_curve)
    rc = np.asarray(seg.r_curve)
    return px, f1, p, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--fraction", type=float, default=1.0, help="debug: fraction of train tiles")
    ap.add_argument("--data", default=None, help="override data.yaml")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "config.yml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "data_mapping.json")) as f:
        mapping = json.load(f)
    names = [c["designator"] for c in mapping["classes"]]
    tc = next(t for t in cfg["segmentation"]["trials"] if t["name"] == a.trial)
    seed = a.seed if a.seed is not None else cfg["seed"]
    epochs = a.epochs or tc["epochs"]
    data = a.data or os.path.join(ROOT, cfg["data"]["processed_dir"], "seg", "data.yaml")
    out_dir = os.path.join(ROOT, "results", "segmentation")
    ck_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)

    model = YOLO(tc["weights"])
    t0 = time.time()
    kw = dict(data=data, imgsz=tc["imgsz"], epochs=epochs, batch=tc["batch"], workers=cfg["segmentation"]["workers"],
              seed=seed, deterministic=False, cos_lr=True, close_mosaic=5, patience=100, cache="ram",
              degrees=90.0, flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.0, overlap_mask=True,
              project=os.path.join(ROOT, "runs", "seg"), name=a.trial, exist_ok=True, plots=True, verbose=False)
    if a.hours:
        kw["time"] = a.hours
    if a.fraction < 1.0:
        kw["fraction"] = a.fraction
    model.train(**kw)
    runtime = time.time() - t0
    run_dir = os.path.join(ROOT, "runs", "seg", a.trial)
    best = YOLO(os.path.join(run_dir, "weights", "best.pt"))
    total = sum(p.numel() for p in best.model.parameters())
    trainable = total

    _, vseg, vpresent = evaluate(best, data, "val", tc["imgsz"], tc["batch"], a.trial)
    px, vf1, _, _ = f1_vs_conf(vseg)
    mean_vf1 = vf1.mean(0)
    tidx = int(np.argmax(mean_vf1))
    tstar = float(px[tidx])
    _, tseg, tpresent = evaluate(best, data, "test", tc["imgsz"], tc["batch"], a.trial)
    _, tf1, tp, tr = f1_vs_conf(tseg)

    def block(seg, f1, present, P=None, R=None):
        ap50 = float(seg.map50)
        mapv = float(seg.map)
        f1m = float(f1[:, tidx].mean())
        out = {"AP50": ap50, "mAP50_95": mapv, "mask_F1": f1m, "S_seg": 0.2 * ap50 + 0.5 * mapv + 0.3 * f1m,
               "mask_precision_at_t": float(P[:, tidx].mean()) if P is not None else None,
               "mask_recall_at_t": float(R[:, tidx].mean()) if R is not None else None,
               "per_class": {}}
        for i, c in enumerate(present):
            out["per_class"][names[c]] = {"AP50": float(seg.all_ap[i, 0]), "AP50_95": float(seg.all_ap[i].mean()), "F1": float(f1[i, tidx])}
        return out

    _, _, vp, vr = f1_vs_conf(vseg)
    val_m = block(vseg, vf1, vpresent, vp, vr)
    test_m = block(tseg, tf1, tpresent, tp, tr)

    res = pd.read_csv(os.path.join(run_dir, "results.csv"))
    res.columns = [c.strip() for c in res.columns]
    tl = res[["train/box_loss", "train/seg_loss", "train/cls_loss", "train/dfl_loss"]].sum(1).tolist()
    vl = res[["val/box_loss", "val/seg_loss", "val/cls_loss", "val/dfl_loss"]].sum(1).tolist()

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k in ("box", "seg", "cls", "dfl"):
        ax[0].plot(res[f"train/{k}_loss"], label=f"train {k}")
        ax[0].plot(res[f"val/{k}_loss"], "--", label=f"val {k}")
    ax[0].set(title=f"{a.trial}: loss terms", xlabel="epoch")
    ax[0].legend(fontsize=7)
    ax[1].plot(res["metrics/mAP50(M)"], label="val mask AP50")
    ax[1].plot(res["metrics/mAP50-95(M)"], label="val mask mAP50:95")
    ax[1].plot(res["metrics/mAP50(B)"], ":", label="val box AP50")
    ax[1].set(title="validation AP per epoch", xlabel="epoch")
    ax[1].legend(fontsize=8)
    for lab, f1, col in (("val", mean_vf1, "#1E88E5"), ("test", tf1.mean(0), "#E53935")):
        ax[2].plot(px, f1, label=f"{lab} mean mask F1(t)", color=col)
    ax[2].plot(px, tp.mean(0), ":", color="#8E24AA", label="test P(t)")
    ax[2].plot(px, tr.mean(0), ":", color="#43A047", label="test R(t)")
    ax[2].axvline(tstar, ls="--", color="k", label=f"t*={tstar:.3f} (val)")
    ax[2].set(title="mask P/R/F1 vs confidence", xlabel="t", ylim=(0, 1.02))
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{a.trial}_losses_metrics.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    rx = np.linspace(0, 1, 1000)
    prec = np.asarray(tseg.prec_values)
    for i, c in enumerate(tpresent):
        ax.plot(rx, prec[i], lw=0.8, color=mapping["classes"][c]["color"], label=f"{names[c]} {tseg.all_ap[i, 0]:.2f}")
    ax.plot(rx, prec.mean(0), "k", lw=2.5, label=f"all AP50={tseg.map50:.3f}")
    ax.set(title=f"{a.trial}: test mask PR (IoU 0.5)", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{a.trial}_PR_curve.png"), dpi=130)
    plt.close(fig)

    pc = test_m["per_class"]
    ks = list(pc)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(np.arange(len(ks)) - 0.27, [pc[k]["AP50"] for k in ks], 0.27, label="AP50")
    ax.bar(np.arange(len(ks)), [pc[k]["AP50_95"] for k in ks], 0.27, label="AP50:95")
    ax.bar(np.arange(len(ks)) + 0.27, [pc[k]["F1"] for k in ks], 0.27, label="F1@t*")
    ax.set_xticks(range(len(ks)), ks, rotation=60)
    ax.set(title=f"{a.trial}: class-wise test AP / F1", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{a.trial}_classwise.png"), dpi=130)
    plt.close(fig)

    ck_name = f"{a.trial}.pt"
    shutil.copy(os.path.join(run_dir, "weights", "best.pt"), os.path.join(ck_dir, ck_name))
    entry = {
        "config_name": a.trial, "seed": seed, "epochs": int(len(res)),
        "total_params": int(total), "trainable_params": int(trainable),
        "train_loss": tl, "val_loss": vl,
        "loss_terms": {k: res[k].tolist() for k in res.columns if "loss" in k},
        "val_metrics": val_m, "test_metrics": test_m,
        "threshold": tstar, "data_ratio": cfg["data"]["data_ratio"],
        "runtime": round(runtime, 1), "checkpoint_name": ck_name,
        "weights_init": tc["weights"], "imgsz": tc["imgsz"], "batch": tc["batch"],
        "threshold_curve_val": {"t": px[::10].tolist(), "F1": mean_vf1[::10].tolist()},
        "threshold_curve_test": {"t": px[::10].tolist(), "F1": tf1.mean(0)[::10].tolist(), "P": tp.mean(0)[::10].tolist(), "R": tr.mean(0)[::10].tolist()},
    }
    path = os.path.join(out_dir, "segmentation_stats.json")
    stats = json.load(open(path)) if os.path.exists(path) else []
    stats = [s for s in stats if s["config_name"] != a.trial] + [entry]
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    bestrun = max(stats, key=lambda s: s["val_metrics"]["S_seg"])
    ck = torch.load(os.path.join(ck_dir, bestrun["checkpoint_name"]), map_location="cpu", weights_only=False)
    btc = next(t for t in cfg["segmentation"]["trials"] if t["name"] == bestrun["config_name"])
    ck["csf425"] = {"config_name": bestrun["config_name"], "threshold": bestrun["threshold"], "imgsz": btc["imgsz"],
                    "tile": cfg["segmentation"]["tile"], "overlap": cfg["segmentation"]["overlap"], "scale": cfg["segmentation"]["scale"]}
    torch.save(ck, os.path.join(ck_dir, "best_segment.ckpt"))
    print(f"{a.trial}: params={total:,} t*={tstar:.3f} VAL S_seg={val_m['S_seg']:.4f} TEST AP50={test_m['AP50']:.4f} mAP={test_m['mAP50_95']:.4f} F1={test_m['mask_F1']:.4f} S_seg={test_m['S_seg']:.4f}", flush=True)
    print(f"best-by-val so far: {bestrun['config_name']}", flush=True)


if __name__ == "__main__":
    main()
