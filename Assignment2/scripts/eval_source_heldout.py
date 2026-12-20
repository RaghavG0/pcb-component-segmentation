import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from engine import crop_mask, mask_nms, paint_non_overlap, predict_tiles, semantic_probs, tile_instances
from evaluate import gt_instances, semantic_gt
from metrics import TAUS, InstanceEval, SemanticEval, sparse_iou
from model import build_model
from utils import ROOT, class_names, load_cfg

SIZES = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, 10 ** 12))


def board_key(ds, name):
    if ds == "Graph-W":
        return re.sub(r"_(Top|Bottom)\d*$", "", name)
    return re.sub(r"^(pcb_\d+)[fb]_.*$", r"\1", name)


def clean_images(splits):
    out = {"val_clean": [], "test_clean": []}
    for ds in splits:
        tr = {board_key(ds, n) for n in splits[ds]["train"]}
        va = {board_key(ds, n) for n in splits[ds]["val"]}
        out["val_clean"] += [(ds, n) for n in splits[ds]["val"] if board_key(ds, n) not in tr]
        out["test_clean"] += [(ds, n) for n in splits[ds]["test"] if board_key(ds, n) not in tr | va]
    return out


def load_tiles(tiles, split, images, limit=None):
    with open(os.path.join(tiles, "meta.json")) as f:
        meta = json.load(f)[split]
    pre = tuple(f"{ds}__{n}_" for ds, n in images)
    names = sorted(k for k in meta if k.startswith(pre))
    if limit:
        names = names[:limit]
    imgs = [cv2.imread(os.path.join(tiles, "images", split, n + ".jpg")) for n in names]
    ids = [cv2.imread(os.path.join(tiles, "inst", split, n + ".png"), cv2.IMREAD_UNCHANGED) for n in names]
    return names, imgs, ids, [np.array(meta[n], np.int64) for n in names]


def boundary(m):
    m = m.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def bf_score(a, b, d=2):
    pa, pb = boundary(a), boundary(b)
    if not pa.any() or not pb.any():
        return 0.0
    da = cv2.distanceTransform((~pa).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~pb).astype(np.uint8), cv2.DIST_L2, 3)
    p = (db[pa] <= d).mean()
    r = (da[pb] <= d).mean()
    return float(2 * p * r / max(1e-9, p + r))


def common(a, b):
    (x1, y1, m1), (x2, y2, m2) = a, b
    X1, Y1 = min(x1, x2), min(y1, y2)
    X2, Y2 = max(x1 + m1.shape[1], x2 + m2.shape[1]), max(y1 + m1.shape[0], y2 + m2.shape[0])
    A = np.zeros((Y2 - Y1 + 4, X2 - X1 + 4), bool)
    B = A.copy()
    A[y1 - Y1 + 2:y1 - Y1 + 2 + m1.shape[0], x1 - X1 + 2:x1 - X1 + 2 + m1.shape[1]] = m1
    B[y2 - Y1 + 2:y2 - Y1 + 2 + m2.shape[0], x2 - X1 + 2:x2 - X1 + 2 + m2.shape[1]] = m2
    return A, B


class Extra:
    def __init__(self, tau):
        self.tau = tau
        self.gt = {k: 0 for k, _, _ in SIZES}
        self.hit = {k: 0 for k, _, _ in SIZES}
        self.pred = {k: 0 for k, _, _ in SIZES}
        self.tp_pred = {k: 0 for k, _, _ in SIZES}
        self.bf, self.iou = [], []
        self.fp_bg, self.fp_cls, self.fp_loc = 0, 0, 0

    @staticmethod
    def size(m):
        a = m.sum()
        return next(k for k, lo, hi in SIZES if lo <= a < hi)

    def add(self, pred, gt):
        pred = [(c, s, (x, y, np.asarray(m.cpu() if torch.is_tensor(m) else m))) for c, s, (x, y, m) in pred if s >= self.tau]
        gtl = [(c, (x, y, m)) for c, _, (x, y, m) in gt]
        for _, (_, _, m) in gtl:
            self.gt[self.size(m)] += 1
        for _, _, (_, _, m) in pred:
            self.pred[self.size(m)] += 1
        all_iou = sparse_iou([p[2] for p in pred], [g[1] for g in gtl])
        used = set()
        order = np.argsort([-p[1] for p in pred])
        for i in order:
            c = pred[i][0]
            best, bj = 0.5, -1
            for j, g in enumerate(gtl):
                if j in used or g[0] != c:
                    continue
                if all_iou[i, j] >= best:
                    best, bj = all_iou[i, j], j
            if bj >= 0:
                used.add(bj)
                self.hit[self.size(gtl[bj][1][2])] += 1
                self.tp_pred[self.size(pred[i][2][2])] += 1
                A, B = common(pred[i][2], gtl[bj][1])
                self.bf.append(bf_score(A, B))
                self.iou.append(best)
            else:
                row = all_iou[i] if len(gtl) else np.zeros(0)
                if len(row) == 0 or row.max() < 0.1:
                    self.fp_bg += 1
                elif max((row[j] for j, g in enumerate(gtl) if g[0] == c), default=0) >= 0.1:
                    self.fp_loc += 1
                else:
                    self.fp_cls += 1

    def summary(self):
        return {"recall_by_size": {k: round(self.hit[k] / max(1, self.gt[k]), 4) for k in self.gt},
                "precision_by_size": {k: round(self.tp_pred[k] / max(1, self.pred[k]), 4) for k in self.pred},
                "gt_by_size": self.gt, "pred_by_size": self.pred,
                "matched_boundary_f1_d2": round(float(np.mean(self.bf)) if self.bf else 0.0, 4),
                "matched_mask_iou": round(float(np.mean(self.iou)) if self.iou else 0.0, 4),
                "fp_on_background": self.fp_bg, "fp_wrong_class": self.fp_cls, "fp_bad_localisation_or_duplicate": self.fp_loc}


def m2f_predict(ck_path, imgs, device, batch=4, tta=False):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = build_model(ck["model_cfg"], ck["query_mode"]).to(device).eval()
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    out = []
    for i in range(0, len(imgs), batch):
        arr = np.zeros((len(imgs[i:i + batch]), 1024, 1024, 3), np.uint8)
        for j, im in enumerate(imgs[i:i + batch]):
            arr[j, :im.shape[0], :im.shape[1]] = im[:, :, ::-1]
        x = torch.from_numpy(arr).permute(0, 3, 1, 2)
        passes = [(False, predict_tiles(model, x, device))]
        if tta:
            passes.append((True, predict_tiles(model, x.flip(-1), device)))
        sp = 0
        for flip, (logits, masks) in passes:
            p = semantic_probs(logits, masks)
            sp = sp + (p.flip(-1) if flip else p)
        sp = torch.nn.functional.interpolate(sp / len(passes), size=(1024, 1024), mode="bilinear", align_corners=False)
        conf, cls = sp.max(1)
        for j, im in enumerate(imgs[i:i + batch]):
            h, w = im.shape[:2]
            inst = []
            for flip, (logits, masks) in passes:
                for c, s, m in tile_instances(logits[j], masks[j], (1024, 1024), 0.05):
                    m = (m.flip(-1) if flip else m)[:h, :w]
                    if m.any():
                        inst.append((c, s, crop_mask(m)))
            if tta:
                inst = mask_nms(inst)
            out.append((conf[j, :h, :w].cpu(), (cls[j, :h, :w] + 1).cpu(), paint_non_overlap(inst, (h, w), device)))
    return out


def a1_predict(path, imgs, device):
    from ultralytics import YOLO
    tmp = os.path.join(tempfile.mkdtemp(), "a1.pt")
    shutil.copy(path, tmp)
    model = YOLO(tmp)
    out = []
    for im in imgs:
        h, w = im.shape[:2]
        r = model.predict([im], imgsz=1024, conf=0.05, iou=0.6, retina_masks=True, max_det=1000, verbose=False)[0]
        inst = []
        if r.masks is not None and len(r.boxes):
            md = r.masks.data > 0.5
            for k in range(len(r.boxes)):
                m = md[k][:h, :w]
                if m.any():
                    inst.append((int(r.boxes.cls[k]), float(r.boxes.conf[k]), crop_mask(m)))
        inst = paint_non_overlap(inst, (h, w), device)
        lab = torch.zeros((h, w), dtype=torch.long)
        conf = torch.zeros((h, w))
        for c, s, (x1, y1, m) in sorted(inst, key=lambda r: r[1]):
            mm = m.cpu()
            lab[y1:y1 + mm.shape[0], x1:x1 + mm.shape[1]][mm] = c + 1
            conf[y1:y1 + mm.shape[0], x1:x1 + mm.shape[1]][mm] = s
        out.append((conf, lab, inst))
    return out


def at(curve, key, tau):
    return curve[key][list(TAUS).index(round(tau, 2))]


def score(preds_sem, preds_inst, ids, cls, tau_s, tau_i, device):
    se, ie, ex = SemanticEval(device), InstanceEval(), Extra(tau_i)
    for k in range(len(ids)):
        gt = torch.from_numpy(semantic_gt(ids[k], cls[k])).to(device)
        se.add(preds_sem[k][0].to(device), preds_sem[k][1].to(device), gt)
        g = gt_instances(ids[k], cls[k])
        ie.add(preds_inst[k][2], g)
        ex.add(preds_inst[k][2], g)
    s, c, ap = se.summary(), ie.f1_curve(), ie.ap()
    ts, ti = int(np.argmax(s["f1_macro"])), int(np.argmax(c["f1"]))
    sem = {"tau_frozen": tau_s, "f1_macro": at(s, "f1_macro", tau_s), "miou": at(s, "miou", tau_s)}
    sem["C1"] = 0.75 * sem["f1_macro"] + 0.25 * sem["miou"]
    sem["tau_best_here"], sem["C1_at_best_tau_here"] = float(TAUS[ts]), 0.75 * s["f1_macro"][ts] + 0.25 * s["miou"][ts]
    inst = {"tau_frozen": tau_i, "f1": at(c, "f1", tau_i), "precision": at(c, "precision", tau_i), "recall": at(c, "recall", tau_i),
            "f1_macro": at(c, "f1_macro", tau_i), "AP50": ap["AP50"], "mAP50_95": ap["mAP50_95"], "matched_dice": at(c, "matched_dice", tau_i)}
    inst["C2"] = 0.75 * inst["f1"] + 0.25 * inst["AP50"]
    inst["tau_best_here"], inst["C2_at_best_tau_here"] = float(TAUS[ti]), 0.75 * c["f1"][ti] + 0.25 * ap["AP50"]
    inst.update(ex.summary())
    per_class = {n: {"n_gt": int(ie.n_gt[j]), "inst_f1": round(c["per_class_f1"][list(TAUS).index(round(tau_i, 2))][j], 4)}
                 for j, n in enumerate(class_names()) if ie.n_gt[j] > 0}
    return {"semantic": sem, "instance": inst, "per_class": per_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "source_heldout_eval.json"))
    ap.add_argument("--models", default="a1_yolo11n,m2f_vanilla,m2f_qsel,m2f_pcb")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--sets", default="val_clean,test_clean")
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = os.path.join(ROOT, a.runs or cfg["paths"]["runs"])
    with open(os.path.join(ROOT, cfg["paths"]["a1_splits"])) as f:
        splits = json.load(f)
    sets = clean_images(splits)
    res = {"definition": "board-disjoint source subsets: val_clean = validation images whose physical board has no image in train; "
                         "test_clean = official GraphPCB test images whose board has no image in train or val. Never used for any decision.",
           "images": {k: [f"{d}/{n}" for d, n in v] for k, v in sets.items()}, "size_bins_px": {k: [lo, hi] for k, lo, hi in SIZES},
           "boundary_f1": "BF score, tolerance 2 px, on one-to-one class-aware IoU>=0.5 matches", "results": {}}
    data = {}
    for name, split in (("val_clean", "val"), ("test_clean", "test")):
        if name not in a.sets.split(","):
            continue
        data[name] = load_tiles(os.path.join(ROOT, cfg["paths"]["tiles"]), split, sets[name], a.limit)
        res.setdefault("tiles", {})[name] = {"tiles": len(data[name][0]), "instances": int(sum(len(c) for c in data[name][3]))}
        print(name, res["tiles"][name], flush=True)
    for mname in a.models.split(","):
        t0 = time.time()
        res["results"][mname] = {}
        for name in data:
            _, imgs, ids, cls = data[name]
            if mname == "a1_yolo11n":
                ev = json.load(open(os.path.join(runs, "a1_yolo11n", "val_eval.json")))
                p = a1_predict(os.path.join(ROOT, cfg["paths"]["a1_segment_ckpt"]), imgs, device)
                ps, pi, ts, ti = p, p, ev["semantic"]["tau"], ev["instance"]["tau"]
            else:
                cs = os.path.join(runs, mname, "export", "best_semantic.ckpt")
                ci = os.path.join(runs, mname, "export", "best_instance.ckpt")
                ks = torch.load(cs, map_location="cpu", weights_only=False)
                ki = torch.load(ci, map_location="cpu", weights_only=False)
                ps = m2f_predict(cs, imgs, device, tta=a.tta)
                pi = ps if ks["iter"] == ki["iter"] else m2f_predict(ci, imgs, device, tta=a.tta)
                ts, ti = ks["threshold"], ki["threshold"]
            res["results"][mname][name] = score(ps, pi, ids, cls, ts, ti, device)
            r = res["results"][mname][name]
            print(mname, name, "C1 %.4f C2 %.4f instF1 %.4f AP50 %.4f" % (r["semantic"]["C1"], r["instance"]["C2"], r["instance"]["f1"], r["instance"]["AP50"]),
                  r["instance"]["recall_by_size"], "BF", r["instance"]["matched_boundary_f1_d2"], f"{time.time() - t0:.0f}s", flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
