import time

import numpy as np
import torch
import torch.nn.functional as F

from engine import crop_mask, paint_non_overlap, predict_tiles, semantic_probs, tile_instances
from metrics import InstanceEval, SemanticEval


def gt_instances(ids, cls):
    out = []
    ys, xs = np.nonzero(ids)
    if len(ys) == 0:
        return out
    v = ids[ys, xs]
    order = np.argsort(v, kind="stable")
    v, ys, xs = v[order], ys[order], xs[order]
    cuts = np.flatnonzero(np.diff(v)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(v)]):
        k = int(v[a])
        y1, y2, x1, x2 = ys[a:b].min(), ys[a:b].max() + 1, xs[a:b].min(), xs[a:b].max() + 1
        m = ids[y1:y2, x1:x2] == k
        out.append((int(cls[k - 1]) - 1, 1.0, (int(x1), int(y1), m)))
    return out


def semantic_gt(ids, cls):
    lut = np.zeros(int(ids.max()) + 1, np.uint8)
    lut[1:] = cls[:int(ids.max())]
    return lut[ids]


@torch.no_grad()
def evaluate_tiles(model, imgs, ids, classes, device, criterion=None, tile=1024, batch=4, score_min=0.05):
    model.eval()
    sem_eval, inst_eval = SemanticEval(device), InstanceEval()
    losses = []
    t0 = time.time()
    n_inst, n_px = [], []
    for i in range(0, len(imgs), batch):
        sl = range(i, min(len(imgs), i + batch))
        arr = np.zeros((len(sl), tile, tile, 3), np.uint8)
        for j, k in enumerate(sl):
            h, w = ids[k].shape
            arr[j, :h, :w] = imgs[k][:, :, ::-1]
        x = torch.from_numpy(arr).permute(0, 3, 1, 2)
        logits, masks = predict_tiles(model, x, device)
        if criterion is not None:
            tm, tl = [], []
            for j, k in enumerate(sl):
                full = np.zeros((tile, tile), ids[k].dtype)
                h, w = ids[k].shape
                full[:h, :w] = ids[k]
                u = [int(v) for v in np.unique(full) if v > 0][:280]
                tm.append(torch.from_numpy(np.stack([full == v for v in u]) if u else np.zeros((0, tile, tile), bool)).to(device))
                tl.append(torch.tensor([classes[k][v - 1] - 1 for v in u], dtype=torch.long, device=device))
            out = {"logits": logits, "masks": masks, "aux": []}
            loss, _ = criterion(out, tm, tl)
            losses.append(float(loss))
        sp = semantic_probs(logits, masks)
        sp = F.interpolate(sp, size=(tile, tile), mode="bilinear", align_corners=False)
        conf, cls = sp.max(1)
        for j, k in enumerate(sl):
            h, w = ids[k].shape
            gt = torch.from_numpy(semantic_gt(ids[k], classes[k])).to(device)
            sem_eval.add(conf[j, :h, :w], cls[j, :h, :w] + 1, gt)
            raw = tile_instances(logits[j], masks[j], (tile, tile), score_min)
            pred = []
            for c, s, m in raw:
                m = m[:h, :w]
                if m.any():
                    pred.append((c, s, crop_mask(m)))
            pred = paint_non_overlap(pred, (h, w), device)
            inst_eval.add(pred, gt_instances(ids[k], classes[k]))
            n_inst.append(len(pred))
            n_px.append(h * w)
    sem = sem_eval.summary()
    curve = inst_eval.f1_curve()
    ap = inst_eval.ap()
    ti = int(np.argmax(curve["f1"]))
    ts = int(np.argmax(sem["f1_macro"]))
    res = {
        "semantic": {"tau": sem["tau"][ts], "f1_macro": sem["f1_macro"][ts], "miou": sem["miou"][ts],
                     "precision_macro": sem["precision_macro"][ts], "recall_macro": sem["recall_macro"][ts],
                     "C1": 0.75 * sem["f1_macro"][ts] + 0.25 * sem["miou"][ts], "curve": sem},
        "instance": {"tau": curve["tau"][ti], "f1": curve["f1"][ti], "precision": curve["precision"][ti], "recall": curve["recall"][ti],
                     "f1_macro": curve["f1_macro"][ti], "AP50": ap["AP50"], "mAP50_95": ap["mAP50_95"],
                     "matched_iou": curve["matched_iou"][ti], "matched_dice": curve["matched_dice"][ti],
                     "C2": 0.75 * curve["f1"][ti] + 0.25 * ap["AP50"], "curve": curve, "ap": ap, "n_gt": inst_eval.n_gt.tolist()},
        "val_loss": float(np.mean(losses)) if losses else None,
        "eval_seconds": time.time() - t0,
        "mean_pred_instances": float(np.mean(n_inst)) if n_inst else 0.0,
    }
    return res
