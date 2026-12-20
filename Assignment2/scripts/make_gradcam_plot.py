import glob
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from utils import ROOT


def main():
    res = os.path.join(ROOT, "results")
    inst = []
    for f in sorted(glob.glob(os.path.join(res, "instance", "*_instances.json"))):
        d = json.load(open(f))
        inst += [(d["board_id"], g["class"], g["cam_mass_inside_mask"]) for g in d["gradcam"]]
    sem = {}
    for f in sorted(glob.glob(os.path.join(res, "semantic", "*_stats.json"))):
        d = json.load(open(f))
        for g in d.get("gradcam", []):
            if g.get("mean_cam_board"):
                sem.setdefault(g["class"], []).append(g["mean_cam_inside_region"] / g["mean_cam_board"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    v = np.array([x[2] for x in inst])
    ax[0].hist(v, bins=np.linspace(0, 1, 21), color="#2a78b8", edgecolor="white")
    ax[0].axvline(v.mean(), color="k", ls="--", lw=1)
    ax[0].set_title(f"Q2 mask-conditioned Grad-CAM ({len(v)} instances, {len(set(x[0] for x in inst))} boards)\n"
                    f"share of CAM mass inside the instance mask, mean {v.mean():.2f}", fontsize=10)
    ax[0].set_xlabel("CAM mass inside own mask / total CAM in the local window")
    ax[0].set_ylabel("instances")
    cls = sorted(sem)
    ax[1].boxplot([sem[c] for c in cls], tick_labels=cls)
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set_title("Q1 semantic Grad-CAM (backbone.stages_2) per class over boards\n"
                    "mean CAM inside predicted class region / mean CAM over board", fontsize=10)
    ax[1].set_ylabel("concentration ratio (1 = no focus)")
    fig.tight_layout()
    out = os.path.join(res, "plots", "gradcam_summary.png")
    fig.savefig(out, dpi=130)
    print(out, len(v), {c: round(float(np.mean(sem[c])), 2) for c in cls})


if __name__ == "__main__":
    main()
