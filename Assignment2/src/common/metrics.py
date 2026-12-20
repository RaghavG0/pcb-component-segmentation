import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

TAUS = np.round(np.arange(0, 1.0001, 0.05), 2)
IOUS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def to_np(m):
    return m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m)


def sparse_iou(pred, gt):
    out = np.zeros((len(pred), len(gt)))
    if not len(pred) or not len(gt):
        return out
    pb = np.array([[x, y, x + m.shape[1], y + m.shape[0]] for x, y, m in pred])
    gb = np.array([[x, y, x + m.shape[1], y + m.shape[0]] for x, y, m in gt])
    pa = np.array([m.sum() for _, _, m in pred], float)
    ga = np.array([m.sum() for _, _, m in gt], float)
    ix1 = np.maximum(pb[:, None, 0], gb[None, :, 0])
    iy1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
    ix2 = np.minimum(pb[:, None, 2], gb[None, :, 2])
    iy2 = np.minimum(pb[:, None, 3], gb[None, :, 3])
    for i, j in zip(*np.nonzero((ix2 > ix1) & (iy2 > iy1))):
        x1, y1, a = pred[i]
        u1, v1, b = gt[j]
        X1, Y1, X2, Y2 = ix1[i, j], iy1[i, j], ix2[i, j], iy2[i, j]
        inter = np.logical_and(a[Y1 - y1:Y2 - y1, X1 - x1:X2 - x1], b[Y1 - v1:Y2 - v1, X1 - u1:X2 - u1]).sum()
        out[i, j] = inter / max(1.0, pa[i] + ga[j] - inter)
    return out


class InstanceEval:
    def __init__(self, num_classes=25):
        self.nc = num_classes
        self.records = []
        self.n_gt = np.zeros(num_classes, int)

    def add(self, pred, gt, ignore=None):
        pred = [(c, s, (x, y, to_np(m))) for c, s, (x, y, m) in pred]
        gt = [(c, (x, y, to_np(m))) for c, _, (x, y, m) in gt]
        if ignore is not None:
            ignore = to_np(ignore)
            pred = [p for p in pred if ignore[p[2][1]:p[2][1] + p[2][2].shape[0], p[2][0]:p[2][0] + p[2][2].shape[1]][p[2][2]].mean() < 0.5]
        pc = np.array([p[0] for p in pred], int)
        ps = np.array([p[1] for p in pred], float)
        gc = np.array([g[0] for g in gt], int)
        for c in set(pc.tolist()) | set(gc.tolist()):
            pi, gi = np.nonzero(pc == c)[0], np.nonzero(gc == c)[0]
            iou = sparse_iou([pred[i][2] for i in pi], [gt[i][1] for i in gi])
            self.records.append((c, ps[pi], iou, len(gi)))
            self.n_gt[c] += len(gi)

    def f1_curve(self):
        tp, fp, fn = np.zeros((len(TAUS), self.nc)), np.zeros((len(TAUS), self.nc)), np.zeros((len(TAUS), self.nc))
        dice_sum, iou_sum = np.zeros(len(TAUS)), np.zeros(len(TAUS))
        for c, sc, iou, ng in self.records:
            for t, tau in enumerate(TAUS):
                k = sc >= tau
                np_ = int(k.sum())
                if np_ == 0 or ng == 0:
                    fp[t, c] += np_
                    fn[t, c] += ng
                    continue
                m = iou[k]
                r, q = linear_sum_assignment(-m)
                good = m[r, q] >= 0.5
                n = int(good.sum())
                tp[t, c] += n
                fp[t, c] += np_ - n
                fn[t, c] += ng - n
                v = m[r, q][good]
                iou_sum[t] += v.sum()
                dice_sum[t] += (2 * v / (1 + v)).sum()
        T, P, N = tp.sum(1), fp.sum(1), fn.sum(1)
        f1 = 2 * T / np.maximum(1, 2 * T + P + N)
        prec = T / np.maximum(1, T + P)
        rec = T / np.maximum(1, T + N)
        sup = self.n_gt > 0
        pc = tp / np.maximum(1, tp + fp)
        rc = tp / np.maximum(1, tp + fn)
        f1c = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        return {"tau": TAUS.tolist(), "f1": f1.tolist(), "precision": prec.tolist(), "recall": rec.tolist(),
                "f1_macro": f1c[:, sup].mean(1).tolist() if sup.any() else [0.0] * len(TAUS),
                "matched_iou": (iou_sum / np.maximum(1, T)).tolist(), "matched_dice": (dice_sum / np.maximum(1, T)).tolist(),
                "per_class_tp": tp.tolist(), "per_class_fp": fp.tolist(), "per_class_fn": fn.tolist(), "per_class_p": pc.tolist(),
                "per_class_r": rc.tolist(), "per_class_f1": f1c.tolist()}

    def ap(self):
        scores = [[] for _ in range(self.nc)]
        hits = [[] for _ in range(self.nc)]
        for c, sc, iou, ng in self.records:
            if len(sc) == 0:
                continue
            order = np.argsort(-sc)
            h = np.zeros((len(order), len(IOUS)), bool)
            if ng:
                for j, thr in enumerate(IOUS):
                    used = np.zeros(ng, bool)
                    for r, p in enumerate(order):
                        cand = np.where(~used, iou[p], -1)
                        g = int(cand.argmax())
                        if cand[g] >= thr:
                            used[g] = True
                            h[r, j] = True
            scores[c].append(sc[order])
            hits[c].append(h)
        ap = np.full((self.nc, len(IOUS)), np.nan)
        for c in range(self.nc):
            if self.n_gt[c] == 0:
                continue
            if not scores[c]:
                ap[c] = 0
                continue
            s = np.concatenate(scores[c])
            h = np.concatenate(hits[c])[np.argsort(-s, kind="stable")]
            for j in range(len(IOUS)):
                ctp = np.cumsum(h[:, j])
                cfp = np.cumsum(~h[:, j])
                rec = ctp / self.n_gt[c]
                pre = ctp / np.maximum(1, ctp + cfp)
                pre = np.maximum.accumulate(pre[::-1])[::-1]
                rs = np.linspace(0, 1, 101)
                idx = np.searchsorted(rec, rs, side="left")
                ap[c, j] = np.mean([pre[i] if i < len(pre) else 0 for i in idx])
        sup = self.n_gt > 0
        return {"AP50": float(np.nanmean(ap[sup, 0])) if sup.any() else 0.0, "mAP50_95": float(np.nanmean(ap[sup])) if sup.any() else 0.0,
                "per_class_AP50": [None if np.isnan(v) else float(v) for v in ap[:, 0]],
                "per_class_AP50_95": [None if np.isnan(v).all() else float(np.nanmean(v)) for v in ap]}


class SemanticEval:
    def __init__(self, device, num_classes=25):
        self.nc = num_classes + 1
        self.conf = torch.zeros((len(TAUS), self.nc, self.nc), dtype=torch.float64, device=device)
        self.taus = torch.tensor(TAUS, device=device, dtype=torch.float32)

    def add(self, conf, cls, gt, ignore=None):
        valid = gt != 255 if ignore is None else (gt != 255) & ~ignore
        g = gt[valid].long()
        c = conf[valid].float()
        k = cls[valid].long()
        for t in range(len(TAUS)):
            p = torch.where(c >= self.taus[t], k, torch.zeros_like(k))
            self.conf[t] += torch.bincount(g * self.nc + p, minlength=self.nc * self.nc).view(self.nc, self.nc).double()

    def summary(self):
        m = self.conf.cpu().numpy()
        tp = np.stack([np.diag(x) for x in m])
        fp = m.sum(1) - tp
        fn = m.sum(2) - tp
        sup = m[0].sum(1)[1:] > 0
        P = tp / np.maximum(1, tp + fp)
        R = tp / np.maximum(1, tp + fn)
        F = 2 * P * R / np.maximum(1e-12, P + R)
        I = tp / np.maximum(1, tp + fp + fn)
        f1 = F[:, 1:][:, sup].mean(1) if sup.any() else np.zeros(len(TAUS))
        miou = I[:, 1:][:, sup].mean(1) if sup.any() else np.zeros(len(TAUS))
        return {"tau": TAUS.tolist(), "f1_macro": f1.tolist(), "miou": miou.tolist(), "precision_macro": P[:, 1:][:, sup].mean(1).tolist(),
                "recall_macro": R[:, 1:][:, sup].mean(1).tolist(), "per_class_p": P[:, 1:].tolist(), "per_class_r": R[:, 1:].tolist(),
                "per_class_f1": F[:, 1:].tolist(), "per_class_iou": I[:, 1:].tolist(), "supported": sup.tolist()}
