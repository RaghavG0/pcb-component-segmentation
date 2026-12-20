import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from utils import ROOT, load_cfg, load_mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", choices=["semantic", "instance"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg, mapping = load_cfg(), load_mapping()
    st = torch.load(os.path.join(ROOT, cfg["paths"]["runs"], a.run, f"best_{a.task}.pt"), map_location="cpu", weights_only=False)
    meta = st["meta"]
    ck = {"model": {k: v.half() if v.is_floating_point() else v for k, v in st["model"].items()}, "model_cfg": meta["model_cfg"],
          "query_mode": meta["query_mode"], "run_id": meta["run_id"], "trial": meta["trial"], "iter": meta["iter"], "seed": meta["seed"],
          "task": a.task, "threshold": float(st["threshold"]), "scale": cfg["dslr"]["inference_scale"], "tile": cfg["dslr"]["tile"],
          "overlap": cfg["dslr"]["overlap"], "classes": [c["designator"] for c in mapping["classes"]], "val_metrics": st["val"],
          "data_source": "Graph-W + Graph-F source training split only", "teacher_version": "none (zero-shot, no teacher labels used)"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ck, a.out)
    print(a.out, os.path.getsize(a.out) / 2 ** 20, "MB, threshold", ck["threshold"], "iter", ck["iter"])


if __name__ == "__main__":
    main()
