import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from dataset import load_split
from engine import crop_mask, paint_non_overlap
from evaluate import gt_instances, semantic_gt
from metrics import InstanceEval, SemanticEval
from prepare_tiles import tiles_for
from subset import public_subset
from utils import ROOT, class_names, load_cfg


def load_a1(path):
    tmp = os.path.join(tempfile.mkdtemp(), "a1.pt")
    shutil.copy(path, tmp)
    return YOLO(tmp)


def yolo_tiles(model, crops, conf=0.05):
    res = model.predict(crops, imgsz=1024, conf=conf, iou=0.6, retina_masks=True, max_det=1000, verbose=False)
    out = []
    for r in res:
        inst = []
        if r.masks is not None and len(r.boxes):
            md = r.masks.data > 0.5
            for k in range(len(r.boxes)):
                if md[k].any():
                    inst.append((int(r.boxes.cls[k]), float(r.boxes.conf[k]), md[k]))
        out.append(inst)
    return out


def semantic_from_instances(inst, shape, device):
    lab = torch.zeros(shape, dtype=torch.uint8, device=device)
    conf = torch.zeros(shape, dtype=torch.float32, device=device)
    for c, s, (x1, y1, m) in sorted(inst, key=lambda r: r[1]):
        h, w = m.shape
        lab[y1:y1 + h, x1:x1 + w][m] = c + 1
        conf[y1:y1 + h, x1:x1 + w][m] = s
    return lab, conf


def eval_val(model, device, a, cfg):
    _, imgs, ids, cls = load_split(os.path.join(ROOT, cfg["paths"]["tiles"]), "val", a.val_limit)
    se, ie = SemanticEval(device), InstanceEval()
    times = []
    for k in range(len(imgs)):
        t = time.time()
        raw = yolo_tiles(model, [imgs[k]])[0]
        times.append(time.time() - t)
        h, w = ids[k].shape
        pred = [(c, s, crop_mask(m[:h, :w])) for c, s, m in raw if m[:h, :w].any()]
        pred = paint_non_overlap(pred, (h, w), device)
        ie.add(pred, gt_instances(ids[k], cls[k]))
        lab, conf = semantic_from_instances(pred, (h, w), device)
        se.add(conf, lab.long(), torch.from_numpy(semantic_gt(ids[k], cls[k])).to(device))
    sem, curve, ap = se.summary(), ie.f1_curve(), ie.ap()
    ti, ts = int(np.argmax(curve["f1"])), int(np.argmax(sem["f1_macro"]))
    return {"semantic": {"tau": sem["tau"][ts], "f1_macro": sem["f1_macro"][ts], "miou": sem["miou"][ts], "precision_macro": sem["precision_macro"][ts],
                         "recall_macro": sem["recall_macro"][ts], "C1": 0.75 * sem["f1_macro"][ts] + 0.25 * sem["miou"][ts], "curve": sem},
            "instance": {"tau": curve["tau"][ti], "f1": curve["f1"][ti], "precision": curve["precision"][ti], "recall": curve["recall"][ti],
                         "f1_macro": curve["f1_macro"][ti], "AP50": ap["AP50"], "mAP50_95": ap["mAP50_95"], "matched_iou": curve["matched_iou"][ti],
                         "matched_dice": curve["matched_dice"][ti], "C2": 0.75 * curve["f1"][ti] + 0.25 * ap["AP50"], "curve": curve, "ap": ap,
                         "n_gt": ie.n_gt.tolist()},
            "sec_per_tile": float(np.mean(times[2:])) if len(times) > 2 else None}


def run_dslr(model, device, a, cfg, thr_sem, thr_inst):
    dc = cfg["dslr"]
    out = os.path.join(ROOT, cfg["paths"]["runs"], "a1_yolo11n", "dslr")
    os.makedirs(out, exist_ok=True)
    names = class_names()
    for bid, path in public_subset(os.path.join(ROOT, cfg["paths"]["dslr"])):
        img0 = cv2.imread(path)
        H, W = img0.shape[:2]
        s = dc["inference_scale"]
        img = cv2.resize(img0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        tl = tiles_for(h, w, dc["tile"], dc["overlap"])
        inst = []
        for i in range(0, len(tl), 8):
            chunk = tl[i:i + 8]
            for (x1, y1, x2, y2), raw in zip(chunk, yolo_tiles(model, [img[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk])):
                for c, sc, m in raw:
                    m = m[:y2 - y1, :x2 - x1]
                    if m.any():
                        bx, by, cm = crop_mask(m)
                        inst.append((c, sc, (x1 + bx, y1 + by, cm)))
        if inst:
            boxes = torch.tensor([[x, y, x + m.shape[1], y + m.shape[0]] for _, _, (x, y, m) in inst], dtype=torch.float32)
            keep = torchvision.ops.batched_nms(boxes, torch.tensor([r[1] for r in inst]), torch.tensor([r[0] for r in inst]), 0.5).tolist()
            inst = [inst[k] for k in keep]
        inst = paint_non_overlap(inst, (h, w), device)
        ids = np.zeros((H, W), np.uint16)
        recs = []
        for c, sc, (x1, y1, m) in sorted(inst, key=lambda r: -r[1]):
            if sc < thr_inst:
                continue
            X1, Y1 = int(round(x1 / s)), int(round(y1 / s))
            Wm, Hm = min(max(1, int(round(m.shape[1] / s))), W - X1), min(max(1, int(round(m.shape[0] / s))), H - Y1)
            mm = cv2.resize(m.cpu().numpy().astype(np.uint8), (Wm, Hm), interpolation=cv2.INTER_LINEAR) > 0
            free = mm & (ids[Y1:Y1 + Hm, X1:X1 + Wm] == 0)
            if free.sum() == 0:
                continue
            ids[Y1:Y1 + Hm, X1:X1 + Wm][free] = len(recs) + 1
            recs.append({"instance_id": len(recs) + 1, "class_id": c + 1, "class_name": names[c], "score": round(sc, 4)})
        lut = np.zeros(len(recs) + 1, np.uint8)
        for r in recs:
            lut[r["instance_id"]] = r["class_id"]
        lab = lut[ids]
        cv2.imwrite(os.path.join(out, f"{bid}_inst_ids.png"), ids)
        cv2.imwrite(os.path.join(out, f"{bid}_semantic.png"), lab)
        with open(os.path.join(out, f"{bid}_instances.json"), "w") as f:
            json.dump({"board_id": bid, "threshold": thr_inst, "instances": recs}, f)
        print(bid, len(recs), "instances", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--skip-dslr", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = os.path.join(ROOT, cfg["paths"]["a1_segment_ckpt"])
    model = load_a1(ck)
    n = sum(p.numel() for p in model.model.parameters())
    res = eval_val(model, device, a, cfg)
    res.update({"run_id": "a1_yolo11n", "params_total": n, "checkpoint": os.path.relpath(ck, ROOT)})
    out = os.path.join(ROOT, cfg["paths"]["runs"], "a1_yolo11n")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "val_eval.json"), "w") as f:
        json.dump(res, f)
    print({k: {kk: vv for kk, vv in v.items() if kk not in ("curve", "ap", "n_gt")} if isinstance(v, dict) else v for k, v in res.items()})
    if not a.skip_dslr:
        run_dslr(model, device, a, cfg, res["semantic"]["tau"], res["instance"]["tau"])


if __name__ == "__main__":
    main()
