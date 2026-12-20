import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from subset import public_subset
from utils import ROOT, class_names, load_cfg

U, IC = 3, 11


def ic_boxes(path, shape):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, w, h, ang = map(float, p[:5])
            m = np.zeros(shape, np.uint8)
            pts = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
            if m.any():
                out.append(m.astype(bool))
    return out


def load_pred(kind, d, bid, tau):
    if kind == "teacher":
        ids = cv2.imread(os.path.join(d, f"{bid}_ref_inst.png"), cv2.IMREAD_UNCHANGED)
        with open(os.path.join(d, f"{bid}_ref.json")) as f:
            recs = json.load(f)["instances"]
        lut = np.zeros(int(ids.max()) + 1, np.uint8)
        for r in recs:
            lut[r["instance_id"]] = r["class_id"]
        return ids, lut[ids], lut
    ids = cv2.imread(os.path.join(d, f"{bid}_inst_ids.png"), cv2.IMREAD_UNCHANGED)
    with open(os.path.join(d, f"{bid}_instances.json")) as f:
        recs = json.load(f)["instances"]
    lut = np.zeros(int(ids.max()) + 1, np.uint8)
    for r in recs:
        if r["score"] >= tau:
            lut[r["instance_id"]] = r["class_id"]
    sem_p = os.path.join(d.replace("dslr_inst", "dslr_sem"), f"{bid}_semantic.png")
    sem = cv2.imread(sem_p, cv2.IMREAD_UNCHANGED) if os.path.exists(sem_p) else lut[ids]
    return ids, sem, lut


def check(ids, sem, lut, board, ics):
    comp = sem > 0
    off = comp & ~board
    ids_k = np.where(lut[ids] > 0, ids, 0)
    n_inst, n_off = 0, 0
    for i in np.unique(ids_k):
        if i == 0:
            continue
        ys, xs = np.nonzero(ids_k == i)
        n_inst += 1
        if not board[int(ys.mean()), int(xs.mean())]:
            n_off += 1
    sem_hit, inst_hit = 0, 0
    for m in ics:
        cov = np.isin(sem[m], (U, IC)).mean()
        sem_hit += cov >= 0.5
        cand = np.unique(ids_k[m])
        best = 0.0
        for i in cand:
            if i == 0 or lut[i] not in (U, IC):
                continue
            pm = ids_k == i
            inter = (pm & m).sum()
            best = max(best, inter / max(1, (pm | m).sum()))
        inst_hit += best >= 0.5
    return {"component_px": int(comp.sum()), "offboard_px": int(off.sum()), "instances": n_inst, "offboard_instances": n_off,
            "ic_boxes": len(ics), "ic_sem_covered": int(sem_hit), "ic_inst_iou50": int(inst_hit)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "dslr_proxy_checks.json"))
    ap.add_argument("--runs", default=None)
    ap.add_argument("--no-teacher", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    runs = os.path.join(ROOT, a.runs or cfg["paths"]["runs"])
    dslr = os.path.join(ROOT, cfg["paths"]["dslr"])
    models = {"a1_yolo11n": ("pred", os.path.join(runs, "a1_yolo11n", "dslr"), 0.0)}
    for t in cfg["trials"]:
        p = os.path.join(runs, t["name"], "best_instance_eval.json")
        if os.path.exists(p) and os.path.isdir(os.path.join(runs, t["name"], "dslr_inst")):
            models[t["name"]] = ("pred", os.path.join(runs, t["name"], "dslr_inst"), json.load(open(p))["instance"]["tau"])
    if not a.no_teacher:
        models["teacher (teacher-repro-1.0)"] = ("teacher", os.path.join(ROOT, "data", "teacher_ref"), 0.0)
    models = {k: v for k, v in models.items() if os.path.isdir(v[1])}
    res = {"definition": {"offboard": "predicted component pixels / instance centroids outside the official whole-board mask rec<M>-mask.png",
                          "ic_sem_covered": "official IC box (rotated rect) with >= 50 % of its pixels predicted as U or IC",
                          "ic_inst_iou50": "official IC box matched by a U or IC instance with mask-vs-box IoU >= 0.5",
                          "note": "human annotations used only as a proxy check after all decisions were frozen; IC boxes do not cover every chip and are boxes, not masks"},
           "boards": [b for b, _ in public_subset(dslr)], "models": {}}
    for name, (kind, d, tau) in models.items():
        tot = {}
        per = {}
        for bid, path in public_subset(dslr):
            board = cv2.imread(path.replace(".jpg", "-mask.png"), cv2.IMREAD_GRAYSCALE) > 0
            ics = ic_boxes(path.replace(".jpg", "-annot.txt"), board.shape)
            ids, sem, lut = load_pred(kind, d, bid, tau)
            if sem.shape != board.shape:
                sem = cv2.resize(sem, (board.shape[1], board.shape[0]), interpolation=cv2.INTER_NEAREST)
                ids = cv2.resize(ids, (board.shape[1], board.shape[0]), interpolation=cv2.INTER_NEAREST)
            r = check(ids, sem, lut, board, ics)
            per[bid] = r
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
        tot["offboard_px_share"] = round(tot["offboard_px"] / max(1, tot["component_px"]), 4)
        tot["offboard_instance_share"] = round(tot["offboard_instances"] / max(1, tot["instances"]), 4)
        tot["ic_sem_recall"] = round(tot["ic_sem_covered"] / max(1, tot["ic_boxes"]), 4)
        tot["ic_inst_recall_iou50"] = round(tot["ic_inst_iou50"] / max(1, tot["ic_boxes"]), 4)
        res["models"][name] = {"total": tot, "per_board": per}
        print(name, {k: tot[k] for k in ("offboard_px_share", "offboard_instance_share", "ic_boxes", "ic_sem_recall", "ic_inst_recall_iou50")}, flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
