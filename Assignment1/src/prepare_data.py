import argparse
import glob
import json
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

cv2.setNumThreads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cfg():
    with open(os.path.join(ROOT, "config.yml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "data_mapping.json")) as f:
        mapping = json.load(f)
    return cfg, mapping


def official_splits(raw, seed, val_frac):
    splits = {}
    for ds in ("Graph-W", "Graph-F"):
        part = {}
        for sp in ("train", "test"):
            names = []
            for p in sorted(glob.glob(os.path.join(raw, ds, "graphs", sp, "graph_*.pt"))):
                m = re.match(r"^graph_\d+_(.+)\.pt$", os.path.basename(p))
                names.append(m.group(1))
            part[sp] = sorted(names)
        rng = random.Random(seed)
        train = part["train"][:]
        rng.shuffle(train)
        n_val = max(2, int(round(val_frac * len(train))))
        part["val"] = sorted(train[:n_val])
        part["train"] = sorted(train[n_val:])
        assert not set(part["test"]) & (set(part["train"]) | set(part["val"]))
        splits[ds] = part
    return splits


def graph_w_parser(mapping):
    gw = mapping["graph_w"]
    d2id = {c["designator"]: c["id"] for c in mapping["classes"]}
    known = sorted(list(gw["type_to_designator"]) + gw["ignored_types"], key=len, reverse=True)

    def parse(name):
        s = re.sub(r"[\"\t]", " ", name.lower()).strip()
        s = re.sub(r"\s+", " ", s)
        t = next((k for k in known if s == k or s.startswith(k + " ")), None)
        if t is None or t in gw["ignored_types"]:
            return 0
        rest = s[len(t):].split()
        des = re.match(r"[a-z]*", rest[0]).group(0).upper() if rest else ""
        target = gw["designator_overrides"].get(t, {}).get(des, gw["type_to_designator"][t])
        return d2id[target]

    return parse


def instances_graph_w(raw, name, parse):
    img = cv2.imread(os.path.join(raw, "Graph-W", "image_dir", name + ".jpg"))
    h, w = img.shape[:2]
    inst = []
    for o in ET.parse(os.path.join(raw, "Graph-W", "mask_dir", name + ".xml")).findall("object"):
        cid = parse(o.find("name").text or "")
        if cid == 0:
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        inst.append((cid, (x1, y1, x2, y2)))
    inst.sort(key=lambda r: -(r[1][2] - r[1][0]) * (r[1][3] - r[1][1]))
    idmap = np.zeros((h, w), np.int32)
    for i, (_, (x1, y1, x2, y2)) in enumerate(inst, 1):
        idmap[y1:y2, x1:x2] = i
    return img, [c for c, _ in inst], [b for _, b in inst], idmap


def instances_graph_f(raw, name, mapping):
    g = mapping["graph_f"]
    img = cv2.imread(os.path.join(raw, "Graph-F", "image_dir", name + "_image.png"))
    mask = cv2.imread(os.path.join(raw, "Graph-F", "mask_dir", name + "_mask.png"))[:, :, ::-1]
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    d2id = {c["designator"]: c["id"] for c in mapping["classes"]}
    palette = np.array([g["mask_rgb_to_designator"][c["designator"]] for c in mapping["classes"]], np.float32)
    code = (mask[:, :, 0].astype(np.int32) << 16) | (mask[:, :, 1].astype(np.int32) << 8) | mask[:, :, 2]
    uniq = np.unique(code)
    clsmap = np.zeros(code.shape, np.uint8)
    for u in uniq:
        if u == 0:
            continue
        rgb = np.array([(u >> 16) & 255, (u >> 8) & 255, u & 255], np.float32)
        dist = np.linalg.norm(palette - rgb, axis=1)
        if dist.min() <= g["color_tolerance_l2"]:
            clsmap[code == u] = int(dist.argmin()) + 1
    del code, mask
    classes, boxes = [], []
    idmap = np.zeros(clsmap.shape, np.int32)
    for cid in np.unique(clsmap):
        if cid == 0:
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats((clsmap == cid).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if a < g["min_instance_area_px"]:
                continue
            classes.append(int(cid))
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
            sub = lab[y:y + h, x:x + w] == k
            idmap[y:y + h, x:x + w][sub] = len(classes)
    return img, classes, boxes, idmap


def crop(img, box, size, pad):
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad) + 2, int((y2 - y1) * pad) + 2
    h, w = img.shape[:2]
    c = img[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def tiles_for(h, w, tile, overlap):
    if h <= tile and w <= tile:
        return [(0, 0, w, h)]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
    ys = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in sorted(set(ys)) for x in sorted(set(xs))]


def write_tiles(img, classes, boxes, idmap, scale, out_dir, split, stem, tile, overlap, min_px):
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        idmap = cv2.resize(idmap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    sboxes = [(int(x1 * scale), int(y1 * scale), int(np.ceil(x2 * scale)), int(np.ceil(y2 * scale))) for x1, y1, x2, y2 in boxes]
    n = 0
    for tx1, ty1, tx2, ty2 in tiles_for(h, w, tile, overlap):
        tw, th = tx2 - tx1, ty2 - ty1
        lines = []
        for i, (bx1, by1, bx2, by2) in enumerate(sboxes, 1):
            ix1, iy1, ix2, iy2 = max(bx1, tx1), max(by1, ty1), min(bx2 + 1, tx2), min(by2 + 1, ty2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            m = (idmap[iy1:iy2, ix1:ix2] == i).astype(np.uint8)
            if m.sum() < min_px:
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            if len(c) < 3:
                x, y, ww, hh = cv2.boundingRect(m)
                c = np.array([[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]], np.float32)
            c[:, 0] = (c[:, 0] + ix1 - tx1) / tw
            c[:, 1] = (c[:, 1] + iy1 - ty1) / th
            c = np.clip(c, 0, 1)
            lines.append(f"{classes[i - 1] - 1} " + " ".join(f"{v:.5f}" for v in c.ravel()))
        if not lines and split == "train":
            continue
        name = f"{stem}_{tx1}_{ty1}"
        cv2.imwrite(os.path.join(out_dir, "images", split, name + ".jpg"), img[ty1:ty2, tx1:tx2], [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(out_dir, "labels", split, name + ".txt"), "w") as f:
            f.write("\n".join(lines))
        n += 1
    return n


def process(job):
    ds, name, split, cfg, mapping = job
    raw = os.path.join(ROOT, cfg["data"]["raw_dir"])
    if ds == "Graph-W":
        img, classes, boxes, idmap = instances_graph_w(raw, name, graph_w_parser(mapping))
    else:
        img, classes, boxes, idmap = instances_graph_f(raw, name, mapping)
    cc, sc = cfg["classification"], cfg["segmentation"]
    crops = np.stack([crop(img, b, cc["crop_size"], cc["crop_pad"]) for b in boxes]) if boxes else np.zeros((0, cc["crop_size"], cc["crop_size"], 3), np.uint8)
    scale = sc["scale"][ds]
    seg_dir = os.path.join(ROOT, cfg["data"]["processed_dir"], "seg")
    n_tiles = write_tiles(img, classes, boxes, idmap, scale, seg_dir, split, f"{ds}__{name}", sc["tile"], sc["overlap"], sc["min_tile_px"])
    meta = [(ds, name, *b) for b in boxes]
    return split, ds, name, crops, np.array(classes, np.int64) - 1, meta, n_tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg, mapping = load_cfg()
    raw = os.path.join(ROOT, cfg["data"]["raw_dir"])
    out = os.path.join(ROOT, cfg["data"]["processed_dir"])
    splits = official_splits(raw, cfg["seed"], cfg["data"]["val_frac"])
    for sp in ("train", "val", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(out, "seg", sub, sp), exist_ok=True)
    os.makedirs(os.path.join(out, "cls"), exist_ok=True)
    with open(os.path.join(out, "splits.json"), "w") as f:
        json.dump(splits, f, indent=1)
    jobs = [(ds, n, sp, cfg, mapping) for ds in splits for sp in ("train", "val", "test") for n in splits[ds][sp]]
    acc = {sp: {"X": [], "y": [], "meta": []} for sp in ("train", "val", "test")}
    tiles = Counter()
    with Pool(a.workers) as pool:
        for sp, ds, name, X, y, meta, nt in pool.imap_unordered(process, jobs):
            acc[sp]["X"].append(X)
            acc[sp]["y"].append(y)
            acc[sp]["meta"] += meta
            tiles[sp] += nt
            print(f"{sp:5s} {ds} {name}: {len(y)} instances, {nt} tiles", flush=True)
    stats = {"tiles": dict(tiles), "class_counts": {}, "images": {ds: {sp: len(v) for sp, v in p.items()} for ds, p in splits.items()}}
    for sp, d in acc.items():
        X = np.concatenate(d["X"]) if d["X"] else np.zeros((0,))
        y = np.concatenate(d["y"])
        np.savez(os.path.join(out, "cls", f"{sp}.npz"), X=X, y=y, meta=np.array(d["meta"], dtype=object))
        stats["class_counts"][sp] = {mapping["classes"][i]["designator"]: int((y == i).sum()) for i in range(25)}
    names = {i: c["designator"] for i, c in enumerate(mapping["classes"])}
    with open(os.path.join(out, "seg", "data.yaml"), "w") as f:
        yaml.safe_dump({"path": os.path.join(out, "seg"), "train": "images/train", "val": "images/val", "test": "images/test", "names": names}, f, sort_keys=False)
    with open(os.path.join(out, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
