import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from criterion import SetCriterion
from dataset import TileTrainSet, collate, load_split, normalize
from evaluate import evaluate_tiles
from model import build_model
from utils import ROOT, count_params, load_cfg, seed_all, trial_cfg, versions


def class_weights(classes):
    freq = np.zeros(25)
    for c in classes:
        for k in c:
            freq[k - 1] += 1
    w = np.where(freq > 0, 1 / np.sqrt(np.maximum(freq, 1)), 0)
    w = w / w[freq > 0].mean()
    w = np.clip(w, 0.25, 4.0)
    w[freq == 0] = 1.0
    return w


def lr_at(it, total, warm):
    if it < warm:
        return (it + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.99 + 0.01


def strip(res):
    out = {k: v for k, v in res.items() if k not in ("semantic", "instance")}
    out["semantic"] = {k: v for k, v in res["semantic"].items() if k != "curve"}
    out["instance"] = {k: v for k, v in res["instance"].items() if k not in ("curve", "ap", "n_gt")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    tc, tr, mc = trial_cfg(cfg, a.trial), cfg["train"], cfg["model"]
    seed = a.seed if a.seed is not None else cfg["seed"]
    seed_all(seed)
    run_id = a.trial if a.seed is None else f"{a.trial}_seed{seed}"
    out_dir = os.path.join(ROOT, cfg["paths"]["runs"], run_id)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiles = os.path.join(ROOT, cfg["paths"]["tiles"])
    iters = a.iters or tr["iters"]

    ds = TileTrainSet(os.path.join(ROOT, tc.get("tiles", cfg["paths"]["tiles"])), tr["crop"], tuple(tr["scale_jitter"]), tr["background_aug_p"], tc["class_balance"], seed=seed)
    dl = DataLoader(ds, batch_size=tr["batch"], num_workers=tr["workers"], collate_fn=collate, persistent_workers=True, prefetch_factor=4)
    _, vimgs, vids, vcls = load_split(tiles, "val", a.val_limit)

    model = build_model(mc, tc["query_mode"], pretrained=True).to(device)
    total, trainable = count_params(model)
    print(f"{run_id}: params total={total:,} trainable={trainable:,}", flush=True)
    lc = tr["loss"]
    cw = class_weights(ds.cls) if tc["class_balance"] else None
    crit = SetCriterion(25, lc["class_weight"], lc["mask_bce_weight"], lc["mask_dice_weight"], lc["no_object_weight"], cw,
                        lc["boundary_weight"] if tc["boundary_loss"] else 0.0).to(device)
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": tr["lr"] * tr["backbone_lr_mult"]}, {"params": rest, "lr": tr["lr"]}], weight_decay=tr["weight_decay"])
    base = [g["lr"] for g in opt.param_groups]

    hist = {"iter": [], "train_loss": [], "train_cls": [], "train_bce": [], "train_dice": [], "lr": []}
    evals = []
    best = {"C1": -1, "C2": -1}
    start_it = 0
    ck_last = os.path.join(out_dir, "last.pt")
    if a.resume and os.path.exists(ck_last):
        st = torch.load(ck_last, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        hist, evals, best, start_it = st["hist"], st["evals"], st["best"], st["iter"]
        print(f"resumed at {start_it}", flush=True)
    t0 = time.time()
    run_time = 0.0
    acc = {"total": [], "cls": [], "bce": [], "dice": []}
    it = start_it
    model.train()
    stop = False
    for x, masks, labels in dl:
        if it >= iters or stop:
            break
        f = lr_at(it, iters, tr["warmup"])
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * f
        x = normalize(x.to(device, non_blocking=True))
        masks = [m.to(device, non_blocking=True) for m in masks]
        labels = [l.to(device, non_blocking=True) for l in labels]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        loss, logs = crit(out, masks, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k in acc:
            acc[k].append(logs[k])
        it += 1
        if a.hours and not a.iters and it == start_it + 200:
            spi = (time.time() - t0) / 200
            budget = a.hours * 3600 * 0.9 - (time.time() - t0)
            iters = max(it + 1000, min(tr["iters"], int(it + budget / (spi * 1.08))))
            print(f"calibrated: {spi:.2f}s/it -> iters={iters}", flush=True)
        if it % 50 == 0:
            hist["iter"].append(it)
            hist["train_loss"].append(float(np.mean(acc["total"])))
            hist["train_cls"].append(float(np.mean(acc["cls"])))
            hist["train_bce"].append(float(np.mean(acc["bce"])))
            hist["train_dice"].append(float(np.mean(acc["dice"])))
            hist["lr"].append(opt.param_groups[1]["lr"])
            el = time.time() - t0
            print(f"it {it}/{iters} loss {hist['train_loss'][-1]:.3f} cls {hist['train_cls'][-1]:.3f} bce {hist['train_bce'][-1]:.3f} "
                  f"dice {hist['train_dice'][-1]:.3f} lr {hist['lr'][-1]:.2e} {el / max(1, it - start_it):.2f}s/it", flush=True)
            acc = {k: [] for k in acc}
        if a.hours and time.time() - t0 > a.hours * 3600:
            stop = True
        if it % tr["eval_every"] == 0 or it == iters or stop:
            res = evaluate_tiles(model, vimgs, vids, vcls, device, crit)
            res["iter"] = it
            evals.append(strip(res))
            s, n = res["semantic"], res["instance"]
            print(f"EVAL it {it}: val_loss {res['val_loss']:.3f} | sem F1 {s['f1_macro']:.4f} mIoU {s['miou']:.4f} tau {s['tau']} C1 {s['C1']:.4f} | "
                  f"inst F1 {n['f1']:.4f} AP50 {n['AP50']:.4f} mAP {n['mAP50_95']:.4f} tau {n['tau']} C2 {n['C2']:.4f} ({res['eval_seconds']:.0f}s)", flush=True)
            meta = {"trial": a.trial, "run_id": run_id, "iter": it, "model_cfg": mc, "query_mode": tc["query_mode"], "seed": seed}
            for key, task in (("C1", "semantic"), ("C2", "instance")):
                if res[task][key] > best[key]:
                    best[key] = res[task][key]
                    torch.save({"model": model.state_dict(), "meta": meta, "threshold": res[task]["tau"], "val": strip(res)[task]},
                               os.path.join(out_dir, f"best_{task}.pt"))
                    with open(os.path.join(out_dir, f"best_{task}_eval.json"), "w") as fh:
                        json.dump(res, fh)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist, "evals": evals, "best": best, "iter": it},
                       ck_last)
            model.train()
    run_time = time.time() - t0
    stats = {"run_id": run_id, "trial": a.trial, "seed": seed, "iters": it, "params_total": total, "params_trainable": trainable,
             "query_mode": tc["query_mode"], "boundary_loss": tc["boundary_loss"], "class_balance": tc["class_balance"],
             "runtime_s": run_time, "history": hist, "evals": evals, "best": best, "versions": versions(), "train_cfg": tr, "model_cfg": mc}
    with open(os.path.join(out_dir, "train_stats.json"), "w") as f:
        json.dump(stats, f)
    print("DONE", run_id, best, flush=True)


if __name__ == "__main__":
    main()
