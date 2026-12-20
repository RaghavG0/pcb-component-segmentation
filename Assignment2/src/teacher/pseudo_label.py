import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import SAM, YOLO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from prepare_tiles import tiles_for
from rle import rle_encode
from subset import public_subset
from utils import ROOT, class_names, load_cfg

cv2.setNumThreads(2)
NAMES = class_names()


def detect(model, img, scale, tile, overlap, conf, imgsz):
    s = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    boxes, scores, cls = [], [], []
    tl = tiles_for(h, w, tile, overlap)
    for i in range(0, len(tl), 8):
        chunk = tl[i:i + 8]
        res = model.predict([s[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk], imgsz=imgsz, conf=conf, iou=0.6, max_det=1000, verbose=False)
        for (x1, y1, _, _), r in zip(chunk, res):
            if len(r.boxes) == 0:
                continue
            boxes.append(r.boxes.xyxy.cpu().numpy() + np.array([x1, y1, x1, y1]))
            scores.append(r.boxes.conf.cpu().numpy())
            cls.append(r.boxes.cls.cpu().numpy().astype(int))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    boxes, scores, cls = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    keep = torchvision.ops.batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores), torch.tensor(cls), 0.5).numpy()
    return boxes[keep] / scale, scores[keep], cls[keep]


def sam_masks(sam, img, boxes, win=1024, ov=256):
    h, w = img.shape[:2]
    out = [None] * len(boxes)
    wins = tiles_for(h, w, win, ov / win)
    todo = list(range(len(boxes)))
    for x1, y1, x2, y2 in wins:
        sel = [k for k in todo if boxes[k][0] >= x1 and boxes[k][1] >= y1 and boxes[k][2] <= x2 and boxes[k][3] <= y2]
        if not sel:
            continue
        crop = img[y1:y2, x1:x2]
        for j in range(0, len(sel), 64):
            part = sel[j:j + 64]
            b = [[boxes[k][0] - x1, boxes[k][1] - y1, boxes[k][2] - x1, boxes[k][3] - y1] for k in part]
            r = sam(crop, bboxes=b, verbose=False)[0]
            md = r.masks.data.cpu().numpy() > 0.5
            for k, m in zip(part, md):
                out[k] = (x1, y1, m)
        todo = [k for k in todo if out[k] is None]
    if todo:
        s = 1024 / max(h, w)
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        r = sam(small, bboxes=[list(np.array(boxes[k]) * s) for k in todo], verbose=False)[0]
        for k, m in zip(todo, r.masks.data.cpu().numpy() > 0.5):
            out[k] = (0, 0, cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool))
    return out


def to_board(entry, box, h, w):
    x0, y0, m = entry
    bx1, by1, bx2, by2 = [int(round(v)) for v in box]
    bx1, by1, bx2, by2 = max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)
    sub = m[by1 - y0:by2 - y0, bx1 - x0:bx2 - x0]
    return bx1, by1, sub


def build_reference(img, board_mask, boxes, scores, cls, masks, keep_thr, ignore_thr, nms_iou):
    h, w = img.shape[:2]
    cand = []
    nomask = []
    for k in np.argsort(-scores):
        if scores[k] < ignore_thr:
            continue
        if masks[k] is None:
            nomask.append(boxes[k])
            continue
        x1, y1, m = to_board(masks[k], boxes[k], h, w)
        if m.size == 0 or m.sum() < 4:
            continue
        on_board = board_mask[y1:y1 + m.shape[0], x1:x1 + m.shape[1]][m].mean() if board_mask is not None else 1.0
        if on_board < 0.5:
            continue
        cand.append((int(cls[k]), float(scores[k]), x1, y1, m))
    kept = []
    for c in cand:
        dup = False
        for d in kept:
            if d[0] != c[0]:
                continue
            ax1, ay1, ax2, ay2 = c[2], c[3], c[2] + c[4].shape[1], c[3] + c[4].shape[0]
            bx1, by1, bx2, by2 = d[2], d[3], d[2] + d[4].shape[1], d[3] + d[4].shape[0]
            ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (c[4][iy1 - ay1:iy2 - ay1, ix1 - ax1:ix2 - ax1] & d[4][iy1 - by1:iy2 - by1, ix1 - bx1:ix2 - bx1]).sum()
            if inter / max(1, c[4].sum() + d[4].sum() - inter) > nms_iou:
                dup = True
                break
        if not dup:
            kept.append(c)
    inst = np.zeros((h, w), np.uint16)
    ignore = np.zeros((h, w), np.uint8)
    recs = []
    for c, s, x1, y1, m in kept:
        reg = inst[y1:y1 + m.shape[0], x1:x1 + m.shape[1]]
        ig = ignore[y1:y1 + m.shape[0], x1:x1 + m.shape[1]]
        free = m & (reg == 0) & (ig == 0)
        if free.sum() < 4:
            continue
        if s < keep_thr:
            ig[free] = 255
            continue
        iid = len(recs) + 1
        reg[free] = iid
        full = np.zeros((h, w), bool)
        full[y1:y1 + m.shape[0], x1:x1 + m.shape[1]] = free
        ys, xs = np.nonzero(free)
        recs.append({"instance_id": iid, "class_id": c + 1, "class_name": NAMES[c], "score": round(s, 4),
                     "bbox_xyxy": [int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max() + 1), int(y1 + ys.max() + 1)],
                     "mask_rle": rle_encode(full)})
    for b in nomask:
        bx1, by1, bx2, by2 = [int(round(v)) for v in b]
        bx1, by1, bx2, by2 = max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)
        if bx2 <= bx1 or by2 <= by1:
            continue
        ig = ignore[by1:by2, bx1:bx2]
        ig[inst[by1:by2, bx1:bx2] == 0] = 255
    return inst, ignore, recs, len(nomask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "teacher_ref"))
    a = ap.parse_args()
    cfg = load_cfg()
    tc, dc = cfg["teacher"], cfg["dslr"]
    det = YOLO(a.detector or os.path.join(ROOT, cfg["paths"]["runs"], "teacher_yolo26l", "weights", "best.pt"))
    sam = SAM(os.path.join(ROOT, "weights", tc["sam"]))
    os.makedirs(a.out, exist_ok=True)
    names = class_names()
    summary = {"teacher_version": "teacher-repro-1.0", "detector": tc["detector"], "sam": tc["sam"], "scale": dc["inference_scale"],
               "keep_thr": tc["conf_keep"], "ignore_thr": tc["conf_ignore"], "mask_nms_iou": tc["mask_nms_iou"], "boards": {}}
    for bid, path in public_subset(os.path.join(ROOT, cfg["paths"]["dslr"])):
        t0 = time.time()
        img = cv2.imread(path)
        mp = path.replace(".jpg", "-mask.png")
        bm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(mp) else None
        boxes, scores, cls = detect(det, img, dc["inference_scale"], dc["tile"], dc["overlap"], tc["conf_ignore"], tc["imgsz"])
        boxes = np.clip(boxes, 0, [img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
        with torch.no_grad():
            masks = sam_masks(sam, img[:, :, ::-1].copy(), boxes) if len(boxes) else []
        inst, ignore, recs, n_nomask = build_reference(img, bm, boxes, scores, cls, masks, tc["conf_keep"], tc["conf_ignore"], tc["mask_nms_iou"])
        cv2.imwrite(os.path.join(a.out, f"{bid}_ref_inst.png"), inst)
        cv2.imwrite(os.path.join(a.out, f"{bid}_ref_ignore.png"), ignore)
        with open(os.path.join(a.out, f"{bid}_ref.json"), "w") as f:
            json.dump({"board_id": bid, "image": os.path.relpath(path, os.path.join(ROOT, cfg["paths"]["dslr"])), "size": list(img.shape[:2]),
                       "teacher_version": summary["teacher_version"], "instances": recs}, f)
        counts = {}
        for r in recs:
            counts[names[r["class_id"] - 1]] = counts.get(names[r["class_id"] - 1], 0) + 1
        summary["boards"][bid] = {"detections": int(len(boxes)), "instances": len(recs), "sam_missing": n_nomask, "ignored_px": int((ignore > 0).sum()),
                                  "per_class": counts, "seconds": round(time.time() - t0, 1)}
        print(bid, summary["boards"][bid], flush=True)
    with open(os.path.join(a.out, "teacher_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
