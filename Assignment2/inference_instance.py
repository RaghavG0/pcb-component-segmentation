import argparse
import glob
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = [("R", "#E53935"), ("C", "#1E88E5"), ("U", "#00ACC1"), ("Q", "#8E24AA"), ("J", "#FB8C00"), ("L", "#43A047"),
           ("RA", "#6D4C41"), ("D", "#D81B60"), ("RN", "#3949AB"), ("TP", "#C0CA33"), ("IC", "#00897B"), ("P", "#FFB300"),
           ("CR", "#5E35B1"), ("M", "#039BE5"), ("BTN", "#757575"), ("FB", "#FDD835"), ("CRA", "#212121"), ("SW", "#7E57C2"),
           ("T", "#F4511E"), ("F", "#2E7D32"), ("V", "#283593"), ("LED", "#7CB342"), ("S", "#546E7A"), ("QA", "#C2185B"), ("JP", "#F9A825")]
NAMES = [c for c, _ in CLASSES]
RGB = np.zeros((256, 3), np.uint8)
for _i, (_, _h) in enumerate(CLASSES, 1):
    RGB[_i] = [int(_h[k:k + 2], 16) for k in (1, 3, 5)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def sine_pos(x, dim):
    b, _, h, w = x.shape
    half = dim // 2
    y = torch.arange(h, device=x.device, dtype=torch.float32).add_(0.5).div_(h) * 2 * math.pi
    xx = torch.arange(w, device=x.device, dtype=torch.float32).add_(0.5).div_(w) * 2 * math.pi
    t = 10000 ** (2 * (torch.arange(half // 2, device=x.device, dtype=torch.float32)) / half)
    py = y[:, None] / t
    px = xx[:, None] / t
    py = torch.cat([py.sin(), py.cos()], 1)
    px = torch.cat([px.sin(), px.cos()], 1)
    pos = torch.cat([py[:, None, :].expand(h, w, -1), px[None, :, :].expand(h, w, -1)], 2)
    return pos.permute(2, 0, 1).unsqueeze(0).expand(b, -1, -1, -1).to(x.dtype)


def ms_deform_attn(value, shapes, loc, attw):
    b, _, nh, hd = value.shape
    _, nq, _, nl, npt, _ = loc.shape
    vals = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * loc - 1
    out = []
    for l, (h, w) in enumerate(shapes):
        v = vals[l].flatten(2).transpose(1, 2).reshape(b * nh, hd, h, w)
        g = grids[:, :, :, l].transpose(1, 2).flatten(0, 1)
        out.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    attw = attw.transpose(1, 2).reshape(b * nh, 1, nq, nl * npt)
    o = (torch.stack(out, -2).flatten(-2) * attw).sum(-1)
    return o.view(b, nh * hd, nq).transpose(1, 2)


class MSDeformAttn(nn.Module):
    def __init__(self, dim, levels, heads, points):
        super().__init__()
        self.h, self.l, self.p = heads, levels, points
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, q, ref, src, shapes):
        b, nq, _ = q.shape
        v = self.value(src).view(b, src.shape[1], self.h, -1)
        off = self.offsets(q).view(b, nq, self.h, self.l, self.p, 2)
        w = self.weights(q).view(b, nq, self.h, self.l * self.p).softmax(-1).view(b, nq, self.h, self.l, self.p)
        norm = torch.tensor([[w_, h_] for h_, w_ in shapes], device=q.device, dtype=q.dtype)
        loc = ref[:, :, None, :, None, :] + off / norm[None, None, None, :, None, :]
        return self.out(ms_deform_attn(v, shapes, loc, w.flatten(-2)))


class EncLayer(nn.Module):
    def __init__(self, dim, levels, heads, points, ffn):
        super().__init__()
        self.attn = MSDeformAttn(dim, levels, heads, points)
        self.n1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.n2 = nn.LayerNorm(dim)

    def forward(self, x, pos, ref, shapes):
        x = self.n1(x + self.attn(x + pos, ref, x, shapes))
        return self.n2(x + self.ffn(x))


class PixelDecoder(nn.Module):
    def __init__(self, in_ch, dim, layers, heads, points, ffn):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, dim, 1), nn.GroupNorm(32, dim)) for c in in_ch[1:][::-1]])
        self.level_embed = nn.Parameter(torch.zeros(3, dim))
        self.layers = nn.ModuleList([EncLayer(dim, 3, heads, points, ffn) for _ in range(layers)])
        self.lateral = nn.Sequential(nn.Conv2d(in_ch[0], dim, 1, bias=False), nn.GroupNorm(32, dim))
        self.out = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.GroupNorm(32, dim), nn.ReLU())
        self.mask_proj = nn.Conv2d(dim, dim, 1)
        self.dim = dim

    @staticmethod
    def ref_points(shapes, device):
        refs = []
        for h, w in shapes:
            y, x = torch.meshgrid(torch.linspace(0.5, h - 0.5, h, device=device) / h, torch.linspace(0.5, w - 0.5, w, device=device) / w, indexing="ij")
            refs.append(torch.stack([x.reshape(-1), y.reshape(-1)], -1))
        return torch.cat(refs, 0)

    def forward(self, feats):
        srcs = [p(f) for p, f in zip(self.proj, feats[1:][::-1])]
        shapes = [(int(s.shape[-2]), int(s.shape[-1])) for s in srcs]
        pos = [sine_pos(s, self.dim) + self.level_embed[i].view(1, -1, 1, 1).to(s.dtype) for i, s in enumerate(srcs)]
        x = torch.cat([s.flatten(2).transpose(1, 2) for s in srcs], 1)
        p = torch.cat([q.flatten(2).transpose(1, 2) for q in pos], 1)
        ref = self.ref_points(shapes, x.device).to(x.dtype)
        ref = ref[None, :, None, :].expand(x.shape[0], -1, 3, -1)
        for layer in self.layers:
            x = layer(x, p, ref, shapes)
        b = x.shape[0]
        outs = [t.transpose(1, 2).reshape(b, self.dim, h, w) for t, (h, w) in zip(x.split([h * w for h, w in shapes], 1), shapes)]
        lat = self.lateral(feats[0])
        y = self.out(lat + F.interpolate(outs[-1], size=lat.shape[-2:], mode="bilinear", align_corners=False))
        return self.mask_proj(y), outs, x, p, shapes


class DecLayer(nn.Module):
    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(), nn.Linear(ffn, dim))
        self.n3 = nn.LayerNorm(dim)

    def forward(self, q, qpos, mem, mpos, attn_mask):
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, attn_mask=attn_mask, need_weights=False)[0])
        q = self.n2(q + self.self_attn(q + qpos, q + qpos, q, need_weights=False)[0])
        return self.n3(q + self.ffn(q))


class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__()
        dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = l(x)
            if k < len(self.layers) - 1:
                x = F.relu(x)
        return x


class PCBMask2Former(nn.Module):
    def __init__(self, backbone, num_classes, dim, queries, enc_layers, dec_layers, ffn, heads, points, query_mode):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3))
        ch = self.backbone.feature_info.channels()
        self.pixel_decoder = PixelDecoder(ch, dim, enc_layers, heads, points, ffn)
        self.num_classes, self.nq, self.query_mode, self.heads = num_classes, queries, query_mode, heads
        if query_mode == "learned":
            self.query_feat = nn.Embedding(queries, dim)
            self.query_pos = nn.Embedding(queries, dim)
        else:
            self.enc_norm = nn.LayerNorm(dim)
            self.enc_class = nn.Linear(dim, num_classes + 1)
            self.query_in = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
            self.pos_in = MLP(dim, dim, dim, 2)
        self.layers = nn.ModuleList([DecLayer(dim, heads, ffn) for _ in range(dec_layers)])
        self.level_embed = nn.Embedding(3, dim)
        self.norm = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, num_classes + 1)
        self.mask_head = MLP(dim, dim, dim, 3)

    def predict(self, q, mask_feat, size):
        q = self.norm(q)
        logits = self.class_head(q)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_head(q), mask_feat)
        am = F.interpolate(masks, size=size, mode="bilinear", align_corners=False)
        am = (am.sigmoid().flatten(2) < 0.5).detach()
        am[am.all(-1)] = False
        am = am.unsqueeze(1).repeat(1, self.heads, 1, 1).flatten(0, 1)
        return logits, masks, am

    def init_queries(self, mem, mpos, b):
        if self.query_mode == "learned":
            return self.query_feat.weight[None].expand(b, -1, -1), self.query_pos.weight[None].expand(b, -1, -1)
        m = self.enc_norm(mem)
        score = 1 - self.enc_class(m).float().softmax(-1)[..., -1]
        idx = score.topk(self.nq, dim=1).indices
        g = lambda t: torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1]))
        return self.query_in(g(m).detach()), self.pos_in(g(mpos))

    def forward(self, x):
        feats = self.backbone(x)
        mask_feat, outs, mem, mpos, shapes = self.pixel_decoder(feats)
        q, qpos = self.init_queries(mem, mpos, x.shape[0])
        levels = [o.flatten(2).transpose(1, 2) for o in outs]
        lpos = [sine_pos(o, o.shape[1]).flatten(2).transpose(1, 2) + self.level_embed.weight[i].to(o.dtype) for i, o in enumerate(outs)]
        logits, masks, am = self.predict(q, mask_feat, shapes[0])
        for i, layer in enumerate(self.layers):
            q = layer(q, qpos, levels[i % 3], lpos[i % 3], am)
            logits, masks, am = self.predict(q, mask_feat, shapes[(i + 1) % 3])
        return logits, masks


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mc = ck["model_cfg"]
    model = PCBMask2Former(mc["backbone"], 25, mc["hidden_dim"], mc["num_queries"], mc["enc_layers"], mc["dec_layers"], mc["ffn_dim"],
                           mc["heads"], mc["points"], ck["query_mode"])
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model.to(device).eval(), ck


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tiles_for(h, w, tile, overlap):
    if h <= tile and w <= tile:
        return [(0, 0, w, h)]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
    ys = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in sorted(set(ys)) for x in sorted(set(xs))]


def normalize(x):
    return (x.float() - MEAN.to(x.device)) / STD.to(x.device)


def semantic_probs(logits, masks):
    return torch.einsum("bqc,bqhw->bchw", logits.float().softmax(-1)[..., :-1], masks.float().sigmoid())


def crop_mask(m):
    ys = torch.nonzero(m.any(1))[:, 0]
    xs = torch.nonzero(m.any(0))[:, 0]
    y1, y2, x1, x2 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    return x1, y1, m[y1:y2, x1:x2]


def tile_instances(logits, masks, size, score_min=0.05, topk=300):
    prob = logits.float().softmax(-1)[:, :-1]
    s, c = prob.max(-1)
    order = s.argsort(descending=True)[:topk]
    order = order[s[order] > score_min]
    if order.numel() == 0:
        return []
    mp = F.interpolate(masks[order][None].float(), size=size, mode="bilinear", align_corners=False)[0].sigmoid()
    binm = mp > 0.5
    area = binm.flatten(1).sum(1)
    score = s[order] * (mp * binm).flatten(1).sum(1) / area.clamp(min=1)
    return [(int(c[order[k]]), float(score[k]), binm[k], int(order[k])) for k in torch.nonzero(area >= 4)[:, 0].tolist()]


def mask_nms(inst, thr=0.5):
    keep = []
    for r in sorted(inst, key=lambda r: -r[1]):
        cls, x1, y1, m = r[0], r[2][0], r[2][1], r[2][2]
        h, w = m.shape
        ok = True
        for k in keep:
            if k[0] != cls:
                continue
            a1, b1, m2 = k[2]
            ix1, iy1, ix2, iy2 = max(x1, a1), max(y1, b1), min(x1 + w, a1 + m2.shape[1]), min(y1 + h, b1 + m2.shape[0])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = int((m[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] & m2[iy1 - b1:iy2 - b1, ix1 - a1:ix2 - a1]).sum())
            if inter / max(1, min(int(m.sum()), int(m2.sum()))) > thr:
                ok = False
                break
        if ok:
            keep.append(r)
    return keep


def paint_non_overlap(inst, shape, device, min_keep=0.5, min_px=4):
    occ = torch.zeros(shape, dtype=torch.bool, device=device)
    res = []
    for r in sorted(inst, key=lambda r: -r[1]):
        x1, y1, m = r[2]
        h, w = m.shape
        reg = occ[y1:y1 + h, x1:x1 + w]
        free = m & ~reg
        n = int(free.sum())
        if n < min_px or n < min_keep * int(m.sum()):
            continue
        occ[y1:y1 + h, x1:x1 + w] = reg | free
        res.append((r[0], r[1], (x1, y1, free)) + tuple(r[3:]))
    return res


@torch.no_grad()
def run_board(model, img_bgr, device, scale, tile, overlap, batch=4, score_min=0.05):
    img = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img_bgr
    h, w = img.shape[:2]
    tl = tiles_for(h, w, tile, overlap)
    sem = torch.zeros((25, (h + 3) // 4, (w + 3) // 4), device=device)
    cnt = torch.zeros(((h + 3) // 4, (w + 3) // 4), device=device)
    inst = []
    margin = int(tile * overlap / 2)
    for i in range(0, len(tl), batch):
        chunk = tl[i:i + batch]
        arr = np.zeros((len(chunk), tile, tile, 3), np.uint8)
        for j, (x1, y1, x2, y2) in enumerate(chunk):
            arr[j, :y2 - y1, :x2 - x1] = img[y1:y2, x1:x2, ::-1]
        x = normalize(torch.from_numpy(arr).permute(0, 3, 1, 2).to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, masks = model(x)
        logits, masks = logits.float(), masks.float()
        sp = semantic_probs(logits, masks)
        for j, (x1, y1, x2, y2) in enumerate(chunk):
            th, tw = (y2 - y1 + 3) // 4, (x2 - x1 + 3) // 4
            sem[:, y1 // 4:y1 // 4 + th, x1 // 4:x1 // 4 + tw] += sp[j, :, :th, :tw]
            cnt[y1 // 4:y1 // 4 + th, x1 // 4:x1 // 4 + tw] += 1
            for cls, score, m, q in tile_instances(logits[j], masks[j], (tile, tile), score_min):
                m = m[:y2 - y1, :x2 - x1]
                if not m.any():
                    continue
                bx1, by1, cm = crop_mask(m)
                bx2, by2 = bx1 + cm.shape[1], by1 + cm.shape[0]
                inner = (bx1 <= 1 and x1 > 0) or (by1 <= 1 and y1 > 0) or (bx2 >= x2 - x1 - 1 and x2 < w) or (by2 >= y2 - y1 - 1 and y2 < h)
                if inner and max(cm.shape) < margin:
                    continue
                inst.append((cls, score, (x1 + bx1, y1 + by1, cm), i + j, q))
    sem = sem / cnt.clamp(min=1)
    inst = paint_non_overlap(mask_nms(inst), (h, w), device)
    return img, tl, sem, inst


def vis_scale(shape, max_side):
    return min(1.0, max_side / max(shape[:2])) if max_side else 1.0


def save_png(arr_rgb, path, quantize=True):
    im = Image.fromarray(arr_rgb)
    if quantize:
        im = im.quantize(256, method=Image.Quantize.FASTOCTREE)
    im.save(path, optimize=True)


def legend_strip(width, entries, title):
    per_row = max(1, width // 260)
    rows = (len(entries) + per_row - 1) // per_row
    lh = 28
    strip = np.full((lh * (rows + 1) + 8, width, 3), 255, np.uint8)
    cv2.putText(strip, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    for i, (cid, text) in enumerate(entries):
        x, y = 8 + (i % per_row) * (width // per_row), lh * (1 + i // per_row)
        cv2.rectangle(strip, (x, y + 6), (x + 20, y + 24), tuple(int(v) for v in RGB[cid]), -1)
        cv2.rectangle(strip, (x, y + 6), (x + 20, y + 24), (0, 0, 0), 1)
        cv2.putText(strip, text, (x + 26, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def jet_overlay(rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (alpha * heat + (1 - alpha) * rgb).astype(np.uint8)


def list_inputs(inp, boards):
    if os.path.isfile(inp):
        return [(os.path.splitext(os.path.basename(inp))[0], inp)]
    files = sorted(glob.glob(os.path.join(inp, "pcb*", "rec*.jpg")))
    if files:
        items = [(f"{os.path.basename(os.path.dirname(p))}_{os.path.splitext(os.path.basename(p))[0]}", p) for p in files]
    else:
        items = [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(inp, "*.jpg")) + glob.glob(os.path.join(inp, "*.png")))]
    if boards:
        want = set(boards.split(","))
        items = [it for it in items if it[0] in want]
    items.sort(key=lambda it: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", it[0])])
    return items


def software():
    return {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def gradcam_target(model, layer_name):
    mod = dict(model.named_modules())[layer_name]
    store = {}

    def fwd(_, __, out):
        out.retain_grad()
        store["a"] = out

    return mod.register_forward_hook(fwd), store


def cam_from(store):
    a = store["a"]
    g = a.grad
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1))[0]
    return cam.detach()


def rle_from_crop(m, x1, y1, H, W):
    p = np.zeros((m.shape[1], m.shape[0] + 2), np.int8)
    p[:, 1:-1] = m.T
    d = np.diff(p, axis=1)
    cs, ys = np.nonzero(d == 1)
    ce, ye = np.nonzero(d == -1)
    starts = (x1 + cs) * H + y1 + ys
    ends = (x1 + ce) * H + y1 + ye
    b = np.empty(2 * len(starts), np.int64)
    b[0::2], b[1::2] = starts, ends
    counts = np.diff(np.r_[0, b, H * W]).tolist()
    return {"size": [int(H), int(W)], "counts": [int(c) for c in counts]}


def to_full_res(inst, scale, size, thr, device):
    out = []
    for r in inst:
        cls, score, (x1, y1, m) = r[0], r[1], r[2]
        if score < thr:
            continue
        X1, Y1 = int(round(x1 / scale)), int(round(y1 / scale))
        W = min(max(1, int(round(m.shape[1] / scale))), size[1] - X1)
        H = min(max(1, int(round(m.shape[0] / scale))), size[0] - Y1)
        if W <= 0 or H <= 0:
            continue
        mm = F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0.5
        if mm.any():
            out.append((cls, score, (X1, Y1, mm)) + tuple(r[3:]))
    return paint_non_overlap(out, size, device, min_keep=0.0, min_px=1)


def instance_cam(model, img, tl, tile, rec, layer, device):
    x1, y1, x2, y2 = tl[rec[3]]
    arr = np.zeros((1, tile, tile, 3), np.uint8)
    arr[0, :y2 - y1, :x2 - x1] = img[y1:y2, x1:x2, ::-1]
    x = normalize(torch.from_numpy(arr).permute(0, 3, 1, 2).to(device))
    hook, store = gradcam_target(model, layer)
    with torch.enable_grad():
        logits, masks = model(x)
        q, cls = rec[4], rec[0]
        mx, my, m = rec[2]
        region = torch.zeros((tile, tile), dtype=torch.bool, device=device)
        region[my - y1:my - y1 + m.shape[0], mx - x1:mx - x1 + m.shape[1]] = m
        ml = F.interpolate(masks[:, q:q + 1].float(), size=(tile, tile), mode="bilinear", align_corners=False)[0, 0]
        score = logits[0, q, cls].float() + ml[region].mean()
        model.zero_grad(set_to_none=True)
        score.backward()
    hook.remove()
    cam = F.interpolate(cam_from(store)[None, None], size=(tile, tile), mode="bilinear", align_corners=False)[0, 0]
    return cam[:y2 - y1, :x2 - x1].cpu().numpy(), (x1, y1), float(score.detach())


def pick_cam_targets(inst, n):
    best = {}
    for k, r in enumerate(inst):
        if r[0] not in best or r[1] > inst[best[r[0]]][1]:
            best[r[0]] = k
    chosen = sorted(best.values(), key=lambda k: -inst[k][1])[:n]
    for k in sorted(range(len(inst)), key=lambda k: -inst[k][1]):
        if len(chosen) >= n:
            break
        if k not in chosen:
            chosen.append(k)
    return chosen


def draw_ids(canvas, items, s, min_side=12):
    for iid, (x1, y1, x2, y2) in items:
        if max(x2 - x1, y2 - y1) * s < min_side:
            continue
        cx, cy = int((x1 + x2) / 2 * s), int((y1 + y2) / 2 * s)
        t = str(iid)
        fs = 0.32 if max(x2 - x1, y2 - y1) * s < 40 else 0.45
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(canvas, t, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, t, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


def process_board(model, ck, bid, path, a, device):
    t0 = time.time()
    img0 = cv2.imread(path)
    H, W = img0.shape[:2]
    thr = ck["threshold"] if a.conf is None else a.conf
    scale = a.scale or ck["scale"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    img, tl, _, inst = run_board(model, img0, device, scale, ck["tile"], ck["overlap"], a.batch)
    full = to_full_res(inst, scale, (H, W), thr, device)
    ids = np.zeros((H, W), np.uint16)
    recs = []
    for k, (cls, score, (x1, y1, m), tix, q) in enumerate(full, 1):
        mm = m.cpu().numpy()
        ids[y1:y1 + mm.shape[0], x1:x1 + mm.shape[1]][mm] = k
        ys, xs = np.nonzero(mm)
        recs.append({"instance_id": k, "class_id": cls + 1, "class_name": NAMES[cls], "score": round(score, 4),
                     "bbox_xyxy": [int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max() + 1), int(y1 + ys.max() + 1)],
                     "area": int(mm.sum()), "mask_rle": rle_from_crop(mm, x1, y1, H, W)})
    infer_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    cv2.imwrite(os.path.join(a.out, f"{bid}_inst_ids.png"), ids)
    per = {}
    for r in recs:
        per.setdefault(r["class_name"], []).append(r["score"])
    summary = {c: {"count": len(v), "mean_conf": round(float(np.mean(v)), 4), "min_conf": round(float(np.min(v)), 4),
                   "max_conf": round(float(np.max(v)), 4)} for c, v in sorted(per.items(), key=lambda kv: -len(kv[1]))}
    s = vis_scale(img0.shape, a.vis_max_side)
    rgb = cv2.resize(img0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:, :, ::-1] if s < 1 else img0[:, :, ::-1].copy()
    vh, vw = rgb.shape[:2]
    ids_v = cv2.resize(ids, (vw, vh), interpolation=cv2.INTER_NEAREST)
    cls_lut = np.zeros(len(recs) + 1, np.uint8)
    for r in recs:
        cls_lut[r["instance_id"]] = r["class_id"]
    cls_v = cls_lut[ids_v]
    edge = np.zeros_like(ids_v, bool)
    edge[:, 1:] |= ids_v[:, 1:] != ids_v[:, :-1]
    edge[1:, :] |= ids_v[1:, :] != ids_v[:-1, :]
    black = RGB[cls_v].copy()
    black[edge & (ids_v > 0)] = 0
    boxes = [(r["instance_id"], r["bbox_xyxy"]) for r in recs]
    draw_ids(black, boxes, s)
    entries = [(NAMES.index(c) + 1, f"{c} n={v['count']} c={v['mean_conf']:.2f}") for c, v in summary.items()]
    title = f"{bid}: {len(recs)} instances, t*={thr:.2f} (source-val), colour = class, text = instance id, c = mean confidence"
    leg = legend_strip(vw, entries, title)
    save_png(rgb, os.path.join(a.out, f"{bid}_rgb.png"))
    save_png(np.vstack([black, leg]), os.path.join(a.out, f"{bid}_black_masks.png"))
    ov = rgb.copy()
    hit = cls_v > 0
    ov[hit] = (0.55 * RGB[cls_v][hit] + 0.45 * rgb[hit]).astype(np.uint8)
    ov[edge & hit] = 255
    draw_ids(ov, boxes, s)
    save_png(np.vstack([ov, leg]), os.path.join(a.out, f"{bid}_overlay.png"))
    cam_meta = []
    if a.gradcam and full:
        layer = a.cam_layer
        board_cam = np.zeros(img.shape[:2], np.float32)
        panels = []
        for k in pick_cam_targets(full, a.cam_instances):
            cls, score, (x1, y1, m), tix, q = full[k]
            src = next(r for r in inst if r[3] == tix and r[4] == q)
            cam, (ox, oy), sc = instance_cam(model, img, tl, ck["tile"], src, layer, device)
            mx, my, mm = src[2]
            pad = max(48, 2 * max(mm.shape))
            wx1, wy1 = max(ox, mx - pad), max(oy, my - pad)
            wx2, wy2 = min(ox + cam.shape[1], mx + mm.shape[1] + pad), min(oy + cam.shape[0], my + mm.shape[0] + pad)
            sub = cam[wy1 - oy:wy2 - oy, wx1 - ox:wx2 - ox]
            sub = sub / (sub.max() + 1e-8)
            board_cam[wy1:wy1 + sub.shape[0], wx1:wx1 + sub.shape[1]] = np.maximum(board_cam[wy1:wy1 + sub.shape[0], wx1:wx1 + sub.shape[1]], sub)
            crop = img[wy1:wy1 + sub.shape[0], wx1:wx1 + sub.shape[1], ::-1]
            pane = np.hstack([crop, jet_overlay(crop, sub)])
            cv2.rectangle(pane, (mx - wx1, my - wy1), (mx - wx1 + mm.shape[1], my - wy1 + mm.shape[0]), (255, 255, 255), 1)
            pane = cv2.resize(pane, (512, int(512 * pane.shape[0] / pane.shape[1])), interpolation=cv2.INTER_LINEAR)
            cv2.putText(pane, f"id {k + 1} {NAMES[cls]} s={score:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(pane)
            inside = sub[my - wy1:my - wy1 + mm.shape[0], mx - wx1:mx - wx1 + mm.shape[1]][mm.cpu().numpy()].mean() if mm.any() else 0
            cam_meta.append({"instance_id": k + 1, "class": NAMES[cls], "score": round(score, 4), "tile_xyxy_at_inference_scale": list(tl[tix]),
                             "query": int(q), "layer": layer, "score_fn": "class_logit[q, c] + mean(mask_logit[q] over the instance mask), pre-softmax / pre-sigmoid",
                             "target_value": round(sc, 4), "cam_mass_inside_mask": round(float(inside), 4)})
        cs = vis_scale(img.shape, a.vis_max_side)
        rgb_s = cv2.resize(img, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA)[:, :, ::-1] if cs < 1 else img[:, :, ::-1].copy()
        cam_s = cv2.resize(board_cam, (rgb_s.shape[1], rgb_s.shape[0]), interpolation=cv2.INTER_LINEAR)
        view = jet_overlay(rgb_s, cam_s, 0.5)
        for c in cam_meta:
            r = recs[c["instance_id"] - 1]
            bx1, by1, bx2, by2 = [int(v * scale * cs) for v in r["bbox_xyxy"]]
            cv2.rectangle(view, (bx1 - 3, by1 - 3), (bx2 + 3, by2 + 3), (255, 255, 255), 2)
            cv2.putText(view, f"{c['instance_id']} {c['class']}", (bx1, max(12, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        head = np.full((30, view.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{bid}: mask-conditioned Grad-CAM, layer {layer}, top-{len(cam_meta)} instances", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        save_png(np.vstack([head, view]), os.path.join(a.out, f"{bid}_gradcam.png"))
        if panels:
            w0 = max(p.shape[1] for p in panels)
            save_png(np.vstack([np.pad(p, ((0, 4), (0, w0 - p.shape[1]), (0, 0))) for p in panels]), os.path.join(a.out, f"{bid}_gradcam_instances.png"))
    with open(os.path.join(a.out, f"{bid}_instances.json"), "w") as f:
        json.dump({"board_id": bid, "image": os.path.abspath(path), "size_hw": [H, W], "inference_scale": scale, "threshold": thr,
                   "num_instances": len(recs), "per_class_summary": summary, "gradcam": cam_meta, "instances": recs}, f)
    return {"board_id": bid, "image": os.path.abspath(path), "height": H, "width": W, "instances": len(recs), "per_class": {k: v["count"] for k, v in summary.items()},
            "inference_seconds": round(infer_s, 2), "total_seconds": round(time.time() - t0, 2), "peak_gpu_mem_mb": peak,
            "timestamp": datetime.now(timezone.utc).isoformat()}


def main():
    ap = argparse.ArgumentParser(description="Zero-shot PCB instance segmentation (CSF425_2026_13, Assignment-II, Q2)")
    ap.add_argument("--input", default=os.path.join(HERE, "data", "pcb_dslr"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "best_instance.ckpt"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "instance"))
    ap.add_argument("--boards", default=None, help="comma separated board ids, e.g. pcb1_rec1,pcb15_rec1")
    ap.add_argument("--gradcam", action="store_true")
    ap.add_argument("--cam-layer", default="pixel_decoder.out")
    ap.add_argument("--cam-instances", type=int, default=5)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--vis-max-side", type=int, default=2000)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    os.makedirs(a.out, exist_ok=True)
    model, ck = load_model(a.ckpt, device)
    n = count_params(model)
    items = list_inputs(a.input, a.boards)
    print(f"model {ck['run_id']} params={n:,} t*={ck['threshold']} scale={a.scale or ck['scale']} boards={len(items)} device={device}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    boards = []
    for bid, path in items:
        info = process_board(model, ck, bid, path, a, device)
        boards.append(info)
        print(f"{bid}: {info['instances']} instances in {info['total_seconds']}s", flush=True)
    manifest = {"task": "instance", "group": "CSF425_2026_13", "checkpoint": os.path.basename(a.ckpt), "model_md5": md5(a.ckpt), "run_id": ck["run_id"],
                "params_inference": n, "threshold_source_val": ck["threshold"], "threshold_used": a.conf if a.conf is not None else ck["threshold"],
                "inference_scale": a.scale or ck["scale"], "tile": ck["tile"], "overlap": ck["overlap"], "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
                "software": software(), "started": started, "finished": datetime.now(timezone.utc).isoformat(), "boards": boards}
    with open(os.path.join(a.out, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
