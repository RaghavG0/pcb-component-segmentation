import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from dataset import load_split
from evaluate import evaluate_tiles
from model import build_model
from utils import ROOT, class_names, load_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(os.path.join(ROOT, cfg["paths"]["runs"], a.run, "best_semantic.pt"), map_location="cpu", weights_only=False)
    model = build_model(st["meta"]["model_cfg"], st["meta"]["query_mode"]).to(device)
    model.load_state_dict(st["model"])
    _, imgs, ids, cls = load_split(os.path.join(ROOT, cfg["paths"]["tiles"]), "val", a.val_limit)
    s = evaluate_tiles(model, imgs, ids, cls, device)["semantic"]
    c = s["curve"]
    t = c["tau"].index(s["tau"])
    per_class = {n: {"precision": c["per_class_p"][t][k], "recall": c["per_class_r"][t][k], "f1": c["per_class_f1"][t][k], "iou": c["per_class_iou"][t][k]}
                 for k, n in enumerate(class_names()) if c["supported"][k]}
    out = {"run_id": a.run, "task": "semantic", "iter": st["meta"]["iter"], "tau": s["tau"], "f1_macro": s["f1_macro"], "miou": s["miou"],
           "precision_macro": s["precision_macro"], "recall_macro": s["recall_macro"], "C1": s["C1"], "per_class": per_class}
    print(json.dumps(out, indent=1))
    path = a.out or os.path.join(ROOT, cfg["paths"]["runs"], a.run, "semantic_source_val.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
