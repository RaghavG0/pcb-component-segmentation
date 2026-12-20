import argparse
import json
import os

import numpy as np
import torch
from ultralytics import SAM

from prepare_tiles import graph_w_boxes, graph_w_parser
from utils import ROOT, load_cfg, load_mapping


def refine(model, img, boxes, chunk=64):
    out = []
    for i in range(0, len(boxes), chunk):
        b = boxes[i:i + chunk]
        r = model(img, bboxes=[list(x) for x in b], verbose=False)[0]
        m = r.masks.data.cpu().numpy() > 0.5
        out.extend(m[k] for k in range(len(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", default="sam2.1_b.pt")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "graphw_sam"))
    ap.add_argument("--min-fill", type=float, default=0.35)
    ap.add_argument("--max-outside", type=float, default=0.2)
    a = ap.parse_args()
    cfg, mapping = load_cfg(), load_mapping()
    raw = os.path.join(ROOT, cfg["paths"]["graphpcb_raw"])
    with open(os.path.join(ROOT, cfg["paths"]["a1_splits"])) as f:
        splits = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    model = SAM(a.sam)
    parse = graph_w_parser(mapping)
    report = {}
    for sp in ("train", "val"):
        for name in splits["Graph-W"][sp]:
            img, inst = graph_w_boxes(raw, name, parse)
            boxes = [b for _, b in inst]
            with torch.no_grad():
                full = refine(model, img, boxes) if boxes else []
            masks, ok = [], []
            for (x1, y1, x2, y2), m in zip(boxes, full):
                inside = m[y1:y2, x1:x2]
                area = m.sum()
                fill = inside.sum() / max(1, (x2 - x1) * (y2 - y1))
                outside = 1 - inside.sum() / max(1, area)
                good = bool(fill >= a.min_fill and outside <= a.max_outside)
                masks.append(inside if good else np.ones_like(inside))
                ok.append(good)
            np.savez_compressed(os.path.join(a.out, name + ".npz"), masks=np.array(masks, dtype=object), ok=np.array(ok, bool))
            report[name] = {"split": sp, "boxes": len(boxes), "sam_accepted": int(sum(ok))}
            print(name, report[name], flush=True)
    tot = sum(v["boxes"] for v in report.values())
    acc = sum(v["sam_accepted"] for v in report.values())
    report["_summary"] = {"boxes": tot, "accepted": acc, "rate": acc / max(1, tot), "sam": a.sam, "min_fill": a.min_fill, "max_outside": a.max_outside}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(report["_summary"])


if __name__ == "__main__":
    main()
