import argparse
import glob
import json
import os
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import timm
import torch
from PIL import Image
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = [("R", "#E53935"), ("C", "#1E88E5"), ("U", "#00ACC1"), ("Q", "#8E24AA"), ("J", "#FB8C00"), ("L", "#43A047"),
           ("RA", "#6D4C41"), ("D", "#D81B60"), ("RN", "#3949AB"), ("TP", "#C0CA33"), ("IC", "#00897B"), ("P", "#FFB300"),
           ("CR", "#5E35B1"), ("M", "#039BE5"), ("BTN", "#757575"), ("FB", "#FDD835"), ("CRA", "#212121"), ("SW", "#7E57C2"),
           ("T", "#F4511E"), ("F", "#2E7D32"), ("V", "#283593"), ("LED", "#7CB342"), ("S", "#546E7A"), ("QA", "#C2185B"), ("JP", "#F9A825")]
NAMES = [c for c, _ in CLASSES]
BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for _, h in CLASSES]
FPIC_RGB = {"R": (255, 0, 0), "C": (255, 255, 0), "U": (0, 234, 255), "Q": (170, 0, 255), "J": (255, 127, 0), "L": (191, 255, 0),
            "RA": (0, 149, 255), "D": (106, 255, 0), "RN": (0, 64, 255), "TP": (237, 185, 185), "IC": (185, 215, 237), "P": (231, 233, 185),
            "CR": (220, 185, 237), "M": (185, 237, 224), "BTN": (143, 35, 35), "FB": (35, 98, 143), "CRA": (143, 106, 35), "SW": (107, 35, 143),
            "T": (79, 143, 35), "F": (115, 115, 115), "V": (204, 204, 204), "LED": (245, 130, 48), "S": (220, 190, 255), "QA": (170, 255, 195), "JP": (255, 250, 200)}
GW_TYPES = {"resistor": "R", "capacitor": "C", "electrolytic capacitor": "C", "ic": "U", "clock": "U", "transistor": "Q", "connector": "J",
            "inductor": "L", "diode": "D", "zener diode": "D", "diode zener array": "D", "resistor network": "RN", "test point": "TP", "led": "LED",
            "button": "BTN", "ferrite bead": "FB", "switch": "SW", "transformer": "T", "fuse": "F", "jumper": "JP", "resistor jumper": "JP", "capacitor jumper": "JP"}
GW_OVERRIDES = {"ic": {"IC": "IC", "U": "U"}, "connector": {"P": "P", "JP": "JP", "J": "J", "CN": "J"}, "switch": {"S": "S", "SW": "SW"}, "transistor": {"Q": "Q", "CR": "CR"}}
GW_IGNORED = ["text", "component text", "pads", "pins", "unknown", "emi filter", "potentiometer", "display", "heatsink", "battery", "buzzer"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def conv_bn(cin, cout, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class DWBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.dw = conv_bn(cin, cin, stride, groups=cin)
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))
        self.skip = stride == 1 and cin == cout

    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.skip else y


class ScratchCNN(nn.Module):
    def __init__(self, num_classes=25):
        super().__init__()
        chans = [(32, 48, 2), (48, 48, 1), (48, 96, 2), (96, 96, 1), (96, 160, 2), (160, 160, 1), (160, 256, 2)]
        self.stem = conv_bn(3, 32, 2)
        self.blocks = nn.Sequential(*[DWBlock(a, b, s) for a, b, s in chans])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def build(ckpt):
    m = ScratchCNN(ckpt["num_classes"]) if ckpt["arch"] == "scratch_cnn" else timm.create_model(ckpt["arch"], pretrained=False, num_classes=ckpt["num_classes"])
    m.load_state_dict(ckpt["state_dict"])
    return m.eval()


def parse_gw(name):
    s = re.sub(r"\s+", " ", re.sub(r"[\"\t]", " ", name.lower())).strip()
    t = next((k for k in sorted(list(GW_TYPES) + GW_IGNORED, key=len, reverse=True) if s == k or s.startswith(k + " ")), None)
    if t is None or t in GW_IGNORED:
        return -1
    rest = s[len(t):].split()
    des = re.match(r"[a-z]*", rest[0]).group(0).upper() if rest else ""
    return NAMES.index(GW_OVERRIDES.get(t, {}).get(des, GW_TYPES[t]))


def boxes_from_xml(path, shape):
    h, w = shape[:2]
    out = []
    for o in ET.parse(path).findall("object"):
        c = parse_gw(o.find("name").text or "")
        if c < 0:
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append((c, (x1, y1, x2, y2)))
    return out


def boxes_from_mask(path, shape, min_area=40, tol=40):
    mask = cv2.imread(path)[:, :, ::-1]
    if mask.shape[:2] != shape[:2]:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    pal = np.array([FPIC_RGB[n] for n in NAMES], np.float32)
    code = (mask[:, :, 0].astype(np.int32) << 16) | (mask[:, :, 1].astype(np.int32) << 8) | mask[:, :, 2]
    out = []
    for u in np.unique(code):
        if u == 0:
            continue
        d = np.linalg.norm(pal - np.array([(u >> 16) & 255, (u >> 8) & 255, u & 255], np.float32), axis=1)
        if d.min() > tol:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((code == u).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if a >= min_area:
                out.append((int(d.argmin()), (int(x), int(y), int(x + w), int(y + h))))
    return out


def crop(img, box, size, pad):
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad) + 2, int((y2 - y1) * pad) + 2
    h, w = img.shape[:2]
    c = img[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]


@torch.no_grad()
def classify(model, crops, device, size, bs=512):
    probs = []
    for i in range(0, len(crops), bs):
        x = torch.from_numpy(crops[i:i + bs].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        if x.shape[-1] != size:
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - torch.from_numpy(MEAN).view(1, 3, 1, 1).to(device)) / torch.from_numpy(STD).view(1, 3, 1, 1).to(device)
        probs.append(model(x).float().softmax(1).cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros((0, 25), np.float32)


def draw(img, gt, pred, conf, out_path, max_side=1200):
    vis = img.copy()
    th = max(1, int(round(max(img.shape[:2]) / 1500)))
    for (_, (x1, y1, x2, y2)), p in zip(gt, pred):
        col = BGR[p] if p >= 0 else (255, 255, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, th + 1 if p >= 0 else th)
    s = min(1.0, max_side / max(vis.shape[:2]))
    if s < 1:
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    present = sorted(set(int(p) for p in pred if p >= 0))
    lh = 26
    legend = np.full((lh * ((len(present) + 5) // 6 + 1), vis.shape[1], 3), 255, np.uint8)
    cv2.putText(legend, "Predicted class (box colour)  |  white = abstain (conf < t*)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for i, c in enumerate(present):
        x, y = 8 + (i % 6) * max(120, vis.shape[1] // 6), lh * (1 + i // 6)
        cv2.rectangle(legend, (x, y + 4), (x + 18, y + 20), BGR[c], -1)
        cv2.putText(legend, NAMES[c], (x + 24, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    Image.fromarray(np.vstack([vis, legend])[:, :, ::-1]).quantize(256, method=Image.Quantize.FASTOCTREE).save(out_path, optimize=True)


def official_test(root):
    items = []
    for ds in ("Graph-W", "Graph-F"):
        for p in sorted(glob.glob(os.path.join(root, ds, "graphs", "test", "graph_*.pt"))):
            name = re.match(r"^graph_\d+_(.+)\.pt$", os.path.basename(p)).group(1)
            if ds == "Graph-W":
                items.append((ds, name, os.path.join(root, ds, "image_dir", name + ".jpg"), os.path.join(root, ds, "mask_dir", name + ".xml")))
            else:
                items.append((ds, name, os.path.join(root, ds, "image_dir", name + "_image.png"), os.path.join(root, ds, "mask_dir", name + "_mask.png")))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "best_classification.ckpt"))
    ap.add_argument("--data-root", default=os.path.join(HERE, "data", "raw", "GraphPCB"))
    ap.add_argument("--image")
    ap.add_argument("--xml")
    ap.add_argument("--mask")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "classification"))
    ap.add_argument("--max-vis", type=int, default=3, help="boards visualised per dataset")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build(ckpt).to(device)
    t = ckpt["threshold"] if a.threshold is None else a.threshold
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={ckpt['config_name']} arch={ckpt['arch']} params={n_params:,} t*={t:.2f} device={device}")
    if a.image:
        ann = a.xml or a.mask
        items = [("custom", os.path.splitext(os.path.basename(a.image))[0], a.image, ann)]
    else:
        items = official_test(a.data_root)
    ys, ps, per_image = [], [], {}
    drawn = []
    for k, (ds, name, ip, ann) in enumerate(items):
        img = cv2.imread(ip)
        gt = boxes_from_xml(ann, img.shape) if ann.endswith(".xml") else boxes_from_mask(ann, img.shape)
        crops = np.stack([crop(img, b, ckpt["crop_size"], ckpt["crop_pad"]) for _, b in gt]) if gt else np.zeros((0, 1, 1, 3), np.uint8)
        prob = classify(model, crops, device, ckpt.get("input_size", ckpt["crop_size"]))
        pred = np.where(prob.max(1) >= t, prob.argmax(1), -1) if len(prob) else np.zeros(0, int)
        y = np.array([c for c, _ in gt], int)
        ys.append(y)
        ps.append(pred)
        per_image[f"{ds}/{name}"] = {"instances": int(len(y)), "accuracy": float((pred == y).mean()) if len(y) else None}
        if sum(1 for q in drawn if q == ds) < a.max_vis or a.image:
            drawn.append(ds)
            draw(img, gt, pred, prob.max(1) if len(prob) else [], os.path.join(a.out, f"test_{ds}_{name}_pred_boxes.png"))
        print(f"{ds}/{name}: {len(y)} components, acc={per_image[f'{ds}/{name}']['accuracy']}")
    y, pred = np.concatenate(ys), np.concatenate(ps)
    labels = sorted(set(y.tolist()))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    P, R, F1 = float(p.mean()), float(r.mean()), float(f.mean())
    res = {"checkpoint": os.path.basename(a.ckpt), "config_name": ckpt["config_name"], "threshold": t, "total_params": n_params,
           "num_instances": int(len(y)), "precision_macro": P, "recall_macro": R, "f1_macro": F1, "S_cls": 0.2 * P + 0.2 * R + 0.6 * F1,
           "accuracy": float((pred == y).mean()),
           "per_class": {NAMES[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(labels)},
           "per_image": per_image}
    with open(os.path.join(a.out, "inference_metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"P_macro={P:.4f} R_macro={R:.4f} F1_macro={F1:.4f} S_cls={res['S_cls']:.4f} (n={len(y)})")


if __name__ == "__main__":
    main()
