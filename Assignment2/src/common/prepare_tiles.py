import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np

from utils import ROOT, load_cfg, load_mapping

cv2.setNumThreads(1)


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
        return d2id[gw["designator_overrides"].get(t, {}).get(des, gw["type_to_designator"][t])]

    return parse


def graph_w_boxes(raw, name, parse):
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
    return img, inst


def instances_graph_w(raw, name, parse, refined_dir):
    img, inst = graph_w_boxes(raw, name, parse)
    h, w = img.shape[:2]
    ref = os.path.join(refined_dir, name + ".npz") if refined_dir else None
    sam = np.load(ref, allow_pickle=True) if ref and os.path.exists(ref) else None
    idmap = np.zeros((h, w), np.int32)
    for i, (_, (x1, y1, x2, y2)) in enumerate(inst, 1):
        if sam is not None and sam["ok"][i - 1]:
            m = sam["masks"][i - 1]
            idmap[y1:y2, x1:x2][m] = i
        else:
            idmap[y1:y2, x1:x2] = i
    return img, [c for c, _ in inst], idmap


def instances_graph_f(raw, name, mapping, refined_dir=None):
    g = mapping["graph_f"]
    img = cv2.imread(os.path.join(raw, "Graph-F", "image_dir", name + "_image.png"))
    mask = cv2.imread(os.path.join(raw, "Graph-F", "mask_dir", name + "_mask.png"))[:, :, ::-1]
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    palette = np.array([g["mask_rgb_to_designator"][c["designator"]] for c in mapping["classes"]], np.float32)
    code = (mask[:, :, 0].astype(np.int32) << 16) | (mask[:, :, 1].astype(np.int32) << 8) | mask[:, :, 2]
    clsmap = np.zeros(code.shape, np.uint8)
    for u in np.unique(code):
        if u == 0:
            continue
        rgb = np.array([(u >> 16) & 255, (u >> 8) & 255, u & 255], np.float32)
        dist = np.linalg.norm(palette - rgb, axis=1)
        if dist.min() <= g["color_tolerance_l2"]:
            clsmap[code == u] = int(dist.argmin()) + 1
    del code, mask
    classes = []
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
            idmap[y:y + h, x:x + w][lab[y:y + h, x:x + w] == k] = len(classes)
    ref = os.path.join(refined_dir, name + ".npz") if refined_dir else None
    if ref and os.path.exists(ref):
        r = np.load(ref, allow_pickle=True)
        for iid, (x1, y1, m) in zip(r["ids"], r["masks"]):
            if iid > len(classes):
                continue
            reg = idmap[y1:y1 + m.shape[0], x1:x1 + m.shape[1]]
            reg[reg == iid] = 0
            reg[m & (reg == 0)] = iid
    return img, classes, idmap


def tiles_for(h, w, tile, overlap):
    if h <= tile and w <= tile:
        return [(0, 0, w, h)]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
    ys = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in sorted(set(ys)) for x in sorted(set(xs))]


def write_tiles(img, classes, idmap, scale, out, split, stem, tile, overlap, min_px):
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        idmap = cv2.resize(idmap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    meta = {}
    for tx1, ty1, tx2, ty2 in tiles_for(h, w, tile, overlap):
        sub = idmap[ty1:ty2, tx1:tx2]
        ids, cnt = np.unique(sub, return_counts=True)
        keep = [(int(i), int(c)) for i, c in zip(ids, cnt) if i > 0 and c >= min_px]
        if not keep and split == "train":
            continue
        local = np.zeros(sub.shape, np.uint16)
        cls = []
        for j, (i, _) in enumerate(keep, 1):
            local[sub == i] = j
            cls.append(classes[i - 1])
        name = f"{stem}_{tx1}_{ty1}"
        cv2.imwrite(os.path.join(out, "images", split, name + ".jpg"), img[ty1:ty2, tx1:tx2], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, "inst", split, name + ".png"), local)
        meta[name] = cls
    return meta


def process(job):
    ds, name, split, cfg, mapping, refined_dir, f_refined, out_root = job
    raw = os.path.join(ROOT, cfg["paths"]["graphpcb_raw"])
    if ds == "Graph-W":
        img, classes, idmap = instances_graph_w(raw, name, graph_w_parser(mapping), refined_dir)
    else:
        img, classes, idmap = instances_graph_f(raw, name, mapping, f_refined if split == "train" else None)
    d = cfg["data"]
    out = out_root
    meta = write_tiles(img, classes, idmap, d["scale"][ds], out, split, f"{ds}__{name}", d["tile"], d["overlap"], d["min_tile_px"])
    return split, ds, name, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refined", default=os.path.join(ROOT, "data", "graphw_sam"))
    ap.add_argument("--graphf-refined", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg, mapping = load_cfg(), load_mapping()
    out = a.out or os.path.join(ROOT, cfg["paths"]["tiles"])
    with open(os.path.join(ROOT, cfg["paths"]["a1_splits"])) as f:
        splits = json.load(f)
    for sp in ("train", "val", "test"):
        for sub in ("images", "inst"):
            os.makedirs(os.path.join(out, sub, sp), exist_ok=True)
    refined = a.refined if cfg["data"]["graphw_sam_refine"] else None
    jobs = [(ds, n, sp, cfg, mapping, refined, a.graphf_refined, out) for ds in splits for sp in ("train", "val", "test") for n in splits[ds][sp]]
    meta = {sp: {} for sp in ("train", "val", "test")}
    with Pool(a.workers) as pool:
        for sp, ds, name, m in pool.imap_unordered(process, jobs):
            meta[sp].update(m)
            print(f"{sp:5s} {ds} {name}: {len(m)} tiles, {sum(len(v) for v in m.values())} instances", flush=True)
    stats = {}
    for sp in meta:
        counts = np.zeros(26, int)
        for v in meta[sp].values():
            for c in v:
                counts[c] += 1
        stats[sp] = {"tiles": len(meta[sp]), "instances": int(counts.sum()),
                     "per_class": {mapping["classes"][k - 1]["designator"]: int(counts[k]) for k in range(1, 26)}}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: (v["tiles"], v["instances"]) for k, v in stats.items()}))


if __name__ == "__main__":
    main()
