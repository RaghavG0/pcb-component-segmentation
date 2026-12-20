import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import normalize
from prepare_tiles import tiles_for


def semantic_probs(logits, masks):
    prob = logits.float().softmax(-1)[..., :-1]
    return torch.einsum("bqc,bqhw->bchw", prob, masks.float().sigmoid())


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
    ms = (mp * binm).flatten(1).sum(1) / area.clamp(min=1)
    score = s[order] * ms
    out = []
    for k in torch.nonzero(area >= 4)[:, 0].tolist():
        out.append((int(c[order[k]]), float(score[k]), binm[k]))
    return out


def paint_non_overlap(inst, shape, device, min_keep=0.5, min_px=4):
    occ = torch.zeros(shape, dtype=torch.bool, device=device)
    res = []
    for cls, score, (x1, y1, m) in sorted(inst, key=lambda r: -r[1]):
        h, w = m.shape
        reg = occ[y1:y1 + h, x1:x1 + w]
        free = m & ~reg
        n = int(free.sum())
        if n < min_px or n < min_keep * int(m.sum()):
            continue
        occ[y1:y1 + h, x1:x1 + w] = reg | free
        res.append((cls, score, (x1, y1, free)))
    return res


def crop_mask(m):
    ys = torch.nonzero(m.any(1))[:, 0]
    xs = torch.nonzero(m.any(0))[:, 0]
    y1, y2, x1, x2 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    return x1, y1, m[y1:y2, x1:x2]


def mask_nms(inst, iou_thr=0.5):
    inst = sorted(inst, key=lambda r: -r[1])
    keep = []
    for cls, score, (x1, y1, m) in inst:
        h, w = m.shape
        ok = True
        for c2, _, (a1, b1, m2) in keep:
            if c2 != cls:
                continue
            ix1, iy1 = max(x1, a1), max(y1, b1)
            ix2, iy2 = min(x1 + w, a1 + m2.shape[1]), min(y1 + h, b1 + m2.shape[0])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = int((m[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] & m2[iy1 - b1:iy2 - b1, ix1 - a1:ix2 - a1]).sum())
            if inter / max(1, min(int(m.sum()), int(m2.sum()))) > iou_thr:
                ok = False
                break
        if ok:
            keep.append((cls, score, (x1, y1, m)))
    return keep


@torch.no_grad()
def predict_tiles(model, batch_rgb, device, amp=True):
    x = normalize(batch_rgb.to(device))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        out = model(x)
    return out["logits"].float(), out["masks"].float()


@torch.no_grad()
def predict_board(model, img_bgr, device, scale=0.75, tile=1024, overlap=0.25, score_min=0.05, batch=4, amp=True):
    h0, w0 = img_bgr.shape[:2]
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
        logits, masks = predict_tiles(model, torch.from_numpy(arr).permute(0, 3, 1, 2), device, amp)
        sp = semantic_probs(logits, masks)
        for j, (x1, y1, x2, y2) in enumerate(chunk):
            th, tw = (y2 - y1 + 3) // 4, (x2 - x1 + 3) // 4
            sem[:, y1 // 4:y1 // 4 + th, x1 // 4:x1 // 4 + tw] += sp[j, :, :th, :tw]
            cnt[y1 // 4:y1 // 4 + th, x1 // 4:x1 // 4 + tw] += 1
            for cls, score, m in tile_instances(logits[j], masks[j], (tile, tile), score_min):
                m = m[:y2 - y1, :x2 - x1]
                if not m.any():
                    continue
                bx1, by1, cm = crop_mask(m)
                bx2, by2 = bx1 + cm.shape[1], by1 + cm.shape[0]
                inner = (bx1 <= 1 and x1 > 0) or (by1 <= 1 and y1 > 0) or (bx2 >= x2 - x1 - 1 and x2 < w) or (by2 >= y2 - y1 - 1 and y2 < h)
                if inner and max(cm.shape) < margin:
                    continue
                inst.append((cls, score, (x1 + bx1, y1 + by1, cm)))
    sem = sem / cnt.clamp(min=1)
    inst = paint_non_overlap(mask_nms(inst), (h, w), device)
    return sem, inst, (h0, w0), scale


def finalize_semantic(sem, size, thr):
    up = F.interpolate(sem[None], size=size, mode="bilinear", align_corners=False)[0]
    conf, cls = up.max(0)
    lab = (cls + 1).to(torch.uint8)
    lab[conf < thr] = 0
    return lab, conf


def finalize_instances(inst, size, scale, thr):
    out = []
    for cls, score, (x1, y1, m) in inst:
        if score < thr:
            continue
        if scale != 1:
            X1, Y1 = int(round(x1 / scale)), int(round(y1 / scale))
            W, H = max(1, int(round(m.shape[1] / scale))), max(1, int(round(m.shape[0] / scale)))
            W, H = min(W, size[1] - X1), min(H, size[0] - Y1)
            mm = F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0.5
        else:
            X1, Y1, mm = x1, y1, m
        if mm.sum() == 0:
            continue
        out.append((cls, score, (X1, Y1, mm)))
    return paint_non_overlap(out, size, out[0][2][2].device if out else "cpu", min_keep=0.0, min_px=1)
