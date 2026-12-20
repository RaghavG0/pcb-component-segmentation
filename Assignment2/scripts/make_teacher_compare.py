import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from subset import public_subset
from utils import ROOT, load_cfg, palette_rgb


def label(img, text):
    head = np.zeros((34, img.shape[1], 3), np.uint8)
    cv2.putText(head, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def main():
    cfg = load_cfg()
    pal = palette_rgb()[:, ::-1]
    ref = os.path.join(ROOT, "data", "teacher_ref")
    out = os.path.join(ROOT, "results", "pseudo_reference")
    os.makedirs(out, exist_ok=True)
    for bid, path in public_subset(os.path.join(ROOT, cfg["paths"]["dslr"])):
        img = cv2.imread(path)
        H, W = img.shape[:2]
        s = 1100 / W
        size = (int(W * s), int(H * s))
        ids = cv2.imread(os.path.join(ref, f"{bid}_ref_inst.png"), cv2.IMREAD_UNCHANGED)
        ign = cv2.imread(os.path.join(ref, f"{bid}_ref_ignore.png"), cv2.IMREAD_GRAYSCALE) > 0
        recs = json.load(open(os.path.join(ref, f"{bid}_ref.json")))["instances"]
        lut = np.zeros(int(ids.max()) + 1, np.uint8)
        for r in recs:
            lut[r["instance_id"]] = r["class_id"]
        t = pal[lut[ids]]
        t[ign] = (128, 128, 128)
        st = cv2.imread(os.path.join(ROOT, "results", "semantic", f"{bid}_semantic.png"), cv2.IMREAD_UNCHANGED)
        sp = pal[cv2.resize(st, (W, H), interpolation=cv2.INTER_NEAREST)]
        si = cv2.imread(os.path.join(ROOT, "results", "instance", f"{bid}_inst_ids.png"), cv2.IMREAD_UNCHANGED)
        rj = json.load(open(os.path.join(ROOT, "results", "instance", f"{bid}_instances.json")))
        lut2 = np.zeros(int(si.max()) + 1, np.uint8)
        for r in rj["instances"]:
            lut2[r["instance_id"]] = r["class_id"]
        sm = pal[lut2[si]]
        b = np.zeros((H, W), np.uint8)
        b[1:] |= (si[1:] != si[:-1]).astype(np.uint8)
        b[:, 1:] |= (si[:, 1:] != si[:, :-1]).astype(np.uint8)
        sm[(b > 0) & (si > 0)] = 0
        panels = [label(cv2.resize(img, size, interpolation=cv2.INTER_AREA), f"{bid} RGB"),
                  label(cv2.resize(t, size, interpolation=cv2.INTER_NEAREST), "self-built teacher (YOLO26-L + SAM 2.1), grey = ignore 255"),
                  label(cv2.resize(sp, size, interpolation=cv2.INTER_NEAREST), "student semantic map"),
                  label(cv2.resize(sm, size, interpolation=cv2.INTER_NEAREST), f"student instances ({rj['num_instances']})")]
        grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        cv2.imwrite(os.path.join(out, f"{bid}_teacher_vs_student.png"), grid)
        print(bid, len(recs), rj["num_instances"], flush=True)


if __name__ == "__main__":
    main()
