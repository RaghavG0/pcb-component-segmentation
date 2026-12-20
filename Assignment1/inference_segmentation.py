import argparse
import glob
import json
import os
import re
import shutil
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = [("R", "#E53935"), ("C", "#1E88E5"), ("U", "#00ACC1"), ("Q", "#8E24AA"), ("J", "#FB8C00"), ("L", "#43A047"),
           ("RA", "#6D4C41"), ("D", "#D81B60"), ("RN", "#3949AB"), ("TP", "#C0CA33"), ("IC", "#00897B"), ("P", "#FFB300"),
           ("CR", "#5E35B1"), ("M", "#039BE5"), ("BTN", "#757575"), ("FB", "#FDD835"), ("CRA", "#212121"), ("SW", "#7E57C2"),
           ("T", "#F4511E"), ("F", "#2E7D32"), ("V", "#283593"), ("LED", "#7CB342"), ("S", "#546E7A"), ("QA", "#C2185B"), ("JP", "#F9A825")]
NAMES = [c for c, _ in CLASSES]
BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for _, h in CLASSES]


def tiles_for(h, w, tile, overlap):
    if h <= tile and w <= tile:
        return [(0, 0, w, h)]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
    ys = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in sorted(set(ys)) for x in sorted(set(xs))]


def predict_board(model, img, meta, conf, scale):
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    boxes, scores, cls, masks = [], [], [], []
    tl = tiles_for(h, w, meta["tile"], meta["overlap"])
    for i in range(0, len(tl), 8):
        chunk = tl[i:i + 8]
        res = model.predict([img[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk], imgsz=meta["imgsz"], conf=conf, iou=0.6,
                            retina_masks=True, max_det=1000, verbose=False)
        for (x1, y1, _, _), r in zip(chunk, res):
            if r.masks is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy() + np.array([x1, y1, x1, y1])
            boxes.append(b)
            scores.append(r.boxes.conf.cpu().numpy())
            cls.append(r.boxes.cls.cpu().numpy().astype(int))
            tb = r.boxes.xyxy.cpu().numpy().astype(int)
            for m, (bx1, by1, bx2, by2) in zip(r.masks.data.cpu().numpy() > 0.5, tb):
                bx1, by1 = max(0, bx1), max(0, by1)
                masks.append((x1 + bx1, y1 + by1, m[by1:by2 + 1, bx1:bx2 + 1]))
    if not boxes:
        return img, np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), []
    boxes, scores, cls = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    keep = torchvision.ops.batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores), torch.tensor(cls), 0.5).numpy()
    return img, boxes[keep], scores[keep], cls[keep], [masks[k] for k in keep]


def overlay(img, scores, cls, masks, out_path, alpha=0.55, max_side=1200):
    color = img.copy()
    hit = np.zeros(img.shape[:2], bool)
    for k in np.argsort(scores):
        x1, y1, m = masks[k]
        mh, mw = min(m.shape[0], img.shape[0] - y1), min(m.shape[1], img.shape[1] - x1)
        m = m[:mh, :mw]
        region = color[y1:y1 + mh, x1:x1 + mw]
        region[m] = BGR[cls[k]]
        hit[y1:y1 + mh, x1:x1 + mw] |= m
    vis = img.copy()
    vis[hit] = (alpha * color[hit] + (1 - alpha) * img[hit]).astype(np.uint8)
    s = min(1.0, max_side / max(vis.shape[:2]))
    if s < 1:
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    present = sorted(set(int(c) for c in cls))
    lh = 26
    legend = np.full((lh * ((len(present) + 5) // 6 + 1), vis.shape[1], 3), 255, np.uint8)
    cv2.putText(legend, "Predicted instance masks (translucent, canonical 25-class palette)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for i, c in enumerate(present):
        x, y = 8 + (i % 6) * max(120, vis.shape[1] // 6), lh * (1 + i // 6)
        cv2.rectangle(legend, (x, y + 4), (x + 18, y + 20), BGR[c], -1)
        cv2.putText(legend, f"{NAMES[c]} ({int((cls == c).sum())})", (x + 24, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    Image.fromarray(np.vstack([vis, legend])[:, :, ::-1]).quantize(256, method=Image.Quantize.FASTOCTREE).save(out_path, optimize=True)


def official_test_images(root):
    out = []
    for ds in ("Graph-W", "Graph-F"):
        for p in sorted(glob.glob(os.path.join(root, ds, "graphs", "test", "graph_*.pt"))):
            name = re.match(r"^graph_\d+_(.+)\.pt$", os.path.basename(p)).group(1)
            ip = os.path.join(root, ds, "image_dir", name + (".jpg" if ds == "Graph-W" else "_image.png"))
            out.append((ds, name, ip))
    return out


def evaluate(model, data_yaml, meta, t):
    r = model.val(data=data_yaml, split="test", imgsz=meta["imgsz"], batch=8, conf=0.001, iou=0.6, plots=False, verbose=False,
                  project=tempfile.mkdtemp(), name="eval")
    seg = r.seg
    px = np.asarray(seg.px)
    idx = int(np.argmin(np.abs(px - t)))
    f1 = np.asarray(seg.f1_curve)
    ap50, mapv, f1m = float(seg.map50), float(seg.map), float(f1[:, idx].mean())
    per = {NAMES[c]: {"AP50": float(seg.all_ap[i, 0]), "AP50_95": float(seg.all_ap[i].mean()), "F1": float(f1[i, idx])} for i, c in enumerate(seg.ap_class_index)}
    return {"AP50": ap50, "mAP50_95": mapv, "mask_F1": f1m, "S_seg": 0.2 * ap50 + 0.5 * mapv + 0.3 * f1m, "threshold": t, "per_class": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "best_segment.ckpt"))
    ap.add_argument("--data-root", default=os.path.join(HERE, "data", "raw", "GraphPCB"))
    ap.add_argument("--data-yaml", default=os.path.join(HERE, "data", "processed", "seg", "data.yaml"))
    ap.add_argument("--image")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "segmentation"))
    ap.add_argument("--max-vis", type=int, default=3, help="boards visualised per dataset")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    meta = ck.get("csf425", {"threshold": 0.25, "tile": 1024, "overlap": 0.2, "imgsz": 1024, "scale": {"Graph-W": 1.0, "Graph-F": 0.5}, "config_name": "unknown"})
    tmp = os.path.join(tempfile.mkdtemp(), "best_segment.pt")
    shutil.copy(a.ckpt, tmp)
    model = YOLO(tmp)
    t = meta["threshold"] if a.conf is None else a.conf
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"model={meta['config_name']} params={n_params:,} t*={t:.3f} imgsz={meta['imgsz']} tile={meta['tile']}")
    items = [("custom", os.path.splitext(os.path.basename(a.image))[0], a.image)] if a.image else official_test_images(a.data_root)
    summary = {"checkpoint": os.path.basename(a.ckpt), "config_name": meta["config_name"], "threshold": t, "total_params": n_params, "boards": {}}
    drawn = []
    for k, (ds, name, ip) in enumerate(items):
        img = cv2.imread(ip)
        scale = a.scale if a.scale is not None else meta["scale"].get(ds, 1.0 if max(img.shape[:2]) < 3000 else 0.5)
        simg, boxes, scores, cls, masks = predict_board(model, img, meta, t, scale)
        summary["boards"][f"{ds}/{name}"] = {"instances": int(len(cls)), "per_class": {NAMES[c]: int((cls == c).sum()) for c in sorted(set(cls.tolist()))}}
        if sum(1 for q in drawn if q == ds) < a.max_vis or a.image:
            drawn.append(ds)
            overlay(simg, scores, cls, masks, os.path.join(a.out, f"test_{ds}_{name}_pred_masks.png"))
        print(f"{ds}/{name}: {len(cls)} instances")
    if not a.no_eval and os.path.exists(a.data_yaml):
        summary["test_metrics"] = evaluate(model, a.data_yaml, meta, t)
        m = summary["test_metrics"]
        print(f"TEST AP50={m['AP50']:.4f} mAP50:95={m['mAP50_95']:.4f} maskF1@t*={m['mask_F1']:.4f} S_seg={m['S_seg']:.4f}")
    with open(os.path.join(a.out, "inference_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
