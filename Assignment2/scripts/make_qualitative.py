import argparse
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from dataset import load_split
from engine import predict_tiles, semantic_probs
from evaluate import semantic_gt
from model import build_model
from utils import ROOT, class_names, load_cfg, palette_rgb


def pick_tiles(names, ids, cls):
    best = {}
    for k, n in enumerate(names):
        ds = n.split("__")[0]
        u = [int(v) for v in np.unique(ids[k]) if v > 0]
        score = len(set(int(cls[k][v - 1]) for v in u)) * 1000 + len(u)
        if ds not in best or score > best[ds][0]:
            best[ds] = (score, k)
    return [best[d][1] for d in sorted(best)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "best_semantic.ckpt"))
    ap.add_argument("--boards", default="pcb1_rec1,pcb85_rec1")
    ap.add_argument("--sem-dir", default=os.path.join(ROOT, "results", "semantic"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "plots", "source_target_qualitative.png"))
    a = ap.parse_args()
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["model_cfg"], ck["query_mode"]).to(device).eval()
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    thr = ck["threshold"]
    pal = palette_rgb()
    names, imgs, ids, cls = load_split(os.path.join(ROOT, cfg["paths"]["tiles"]), "val")
    rows = []
    for k in pick_tiles(names, ids, cls):
        h, w = ids[k].shape
        arr = np.zeros((1, 1024, 1024, 3), np.uint8)
        arr[0, :h, :w] = imgs[k][:, :, ::-1]
        logits, masks = predict_tiles(model, torch.from_numpy(arr).permute(0, 3, 1, 2), device)
        sp = F.interpolate(semantic_probs(logits, masks), size=(1024, 1024), mode="bilinear", align_corners=False)[0]
        conf, c = sp.max(0)
        lab = (c + 1).cpu().numpy().astype(np.uint8)
        lab[conf.cpu().numpy() < thr] = 0
        gt = semantic_gt(ids[k], cls[k])
        rows.append((f"source val: {names[k].split('__')[0]} {names[k].split('__')[1]}", imgs[k][:, :, ::-1], pal[gt], pal[lab[:h, :w]]))
    for bid in a.boards.split(","):
        rgb = cv2.imread(os.path.join(a.sem_dir, f"{bid}_rgb.png"))[:, :, ::-1]
        lab = cv2.imread(os.path.join(a.sem_dir, f"{bid}_semantic.png"), cv2.IMREAD_UNCHANGED)
        lab = cv2.resize(lab, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        rows.append((f"target DSLR (zero-shot): {bid}", rgb, None, pal[lab]))
    fig, ax = plt.subplots(len(rows), 3, figsize=(15, 4.6 * len(rows)))
    for r, (title, im, gt, pr) in enumerate(rows):
        ax[r, 0].imshow(im)
        ax[r, 0].set_title(title, fontsize=10)
        if gt is not None:
            ax[r, 1].imshow(gt)
            ax[r, 1].set_title("human source label", fontsize=10)
        else:
            ax[r, 1].text(0.5, 0.5, "no human component labels\nexist for DSLR", ha="center", va="center", fontsize=11)
            ax[r, 1].set_facecolor("black")
            ax[r, 1].texts[-1].set_color("white")
        ax[r, 2].imshow(pr)
        ax[r, 2].set_title(f"prediction (frozen {ck['run_id']}, t*={thr:.2f})", fontsize=10)
        for c in range(3):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
    names25 = class_names()
    fig.legend(handles=[Patch(color=pal[i + 1] / 255, label=n) for i, n in enumerate(names25)], loc="lower center", ncol=13, fontsize=8, frameon=False)
    fig.suptitle("Source (Graph-W / Graph-F validation) vs. target (PCB DSLR) semantic predictions of the same frozen model", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()
