import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from evaluate import gt_instances
from metrics import TAUS, InstanceEval, SemanticEval
from subset import public_subset
from utils import ROOT, load_cfg


def load_ref(ref_dir, bid):
    ids = cv2.imread(os.path.join(ref_dir, f"{bid}_ref_inst.png"), cv2.IMREAD_UNCHANGED)
    ign = cv2.imread(os.path.join(ref_dir, f"{bid}_ref_ignore.png"), cv2.IMREAD_GRAYSCALE) > 0
    with open(os.path.join(ref_dir, f"{bid}_ref.json")) as f:
        recs = json.load(f)["instances"]
    cls = np.zeros(len(recs) + 1, np.int64)
    for r in recs:
        cls[r["instance_id"]] = r["class_id"]
    return ids, ign, cls


def pred_instances(pred_dir, bid):
    ids = cv2.imread(os.path.join(pred_dir, f"{bid}_inst_ids.png"), cv2.IMREAD_UNCHANGED)
    with open(os.path.join(pred_dir, f"{bid}_instances.json")) as f:
        recs = json.load(f)["instances"]
    cls = np.zeros(len(recs) + 1, np.int64)
    sc = np.zeros(len(recs) + 1)
    for r in recs:
        cls[r["instance_id"]] = r["class_id"]
        sc[r["instance_id"]] = r["score"]
    inst = gt_instances(ids, cls[1:])
    order = [int(i) for i in np.unique(ids) if i > 0]
    return [(c, float(sc[i]), m) for (c, _, m), i in zip(inst, order)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-sem", default=None)
    ap.add_argument("--pred-inst", default=None)
    ap.add_argument("--ref", default=os.path.join(ROOT, "data", "teacher_ref"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--tau-sem", type=float, default=None)
    ap.add_argument("--tau-inst", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_cfg()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    se, ie = SemanticEval(dev), InstanceEval()
    boards = [b for b, _ in public_subset(os.path.join(ROOT, cfg["paths"]["dslr"])) if os.path.exists(os.path.join(a.ref, f"{b}_ref.json"))]
    for bid in boards:
        rid, ign, rcls = load_ref(a.ref, bid)
        rsem = rcls[rid].astype(np.uint8)
        if a.pred_sem:
            lab = cv2.imread(os.path.join(a.pred_sem, f"{bid}_semantic.png"), cv2.IMREAD_GRAYSCALE)
            cp = os.path.join(a.pred_sem, f"{bid}_conf.png")
            conf = cv2.imread(cp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 if os.path.exists(cp) else (lab > 0).astype(np.float32)
            g = torch.from_numpy(rsem).to(dev)
            se.add(torch.from_numpy(conf).to(dev), torch.from_numpy(lab).to(dev).long(), g, torch.from_numpy(ign).to(dev))
        if a.pred_inst:
            p = pred_instances(a.pred_inst, bid)
            r = gt_instances(rid, rcls[1:]) if rid.max() else []
            ie.add(p, r, ign)
    out = {"name": a.name, "boards": boards, "teacher_version": "teacher-repro-1.0",
           "note": "pseudo-reference agreement with a self-built YOLO26-L + SAM reproduction on the public visualisation subset; not human ground truth, not used for any selection"}
    if a.pred_sem:
        s = se.summary()
        t = int(np.argmin(np.abs(np.array(TAUS) - a.tau_sem))) if a.tau_sem is not None else int(np.argmax(s["f1_macro"]))
        out["semantic"] = {"tau": s["tau"][t], "f1_macro_ps": s["f1_macro"][t], "miou_ps": s["miou"][t], "precision_macro_ps": s["precision_macro"][t],
                           "recall_macro_ps": s["recall_macro"][t], "C1_ps": 0.75 * s["f1_macro"][t] + 0.25 * s["miou"][t], "curve": s}
    if a.pred_inst:
        c, ap_ = ie.f1_curve(), ie.ap()
        t = int(np.argmin(np.abs(np.array(TAUS) - a.tau_inst))) if a.tau_inst is not None else int(np.argmax(c["f1"]))
        out["instance"] = {"tau": c["tau"][t], "f1_ps": c["f1"][t], "precision_ps": c["precision"][t], "recall_ps": c["recall"][t], "AP50_ps": ap_["AP50"],
                           "mAP50_95_ps": ap_["mAP50_95"], "matched_iou": c["matched_iou"][t], "matched_dice": c["matched_dice"][t],
                           "C2_ps": 0.75 * c["f1"][t] + 0.25 * ap_["AP50"], "curve": c, "ap": ap_, "n_ref": ie.n_gt.tolist()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(a.name, {k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in out.items() if k in ("semantic", "instance")})


if __name__ == "__main__":
    main()
