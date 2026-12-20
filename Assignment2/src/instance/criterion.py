import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def soft_targets(masks, size):
    if masks.shape[0] == 0:
        return masks.new_zeros((0,) + size, dtype=torch.float32)
    return F.adaptive_avg_pool2d(masks[None].float(), size)[0]


def boundary_map(t):
    if t.shape[0] == 0:
        return t
    x = t[:, None]
    return (F.max_pool2d(x, 3, 1, 1) + F.max_pool2d(-x, 3, 1, 1))[:, 0].clamp(0, 1)


@torch.no_grad()
def hungarian(logits, masks, labels, tmasks, w_cls, w_bce, w_dice):
    out = []
    for b in range(logits.shape[0]):
        if labels[b].numel() == 0:
            out.append((np.zeros(0, np.int64), np.zeros(0, np.int64)))
            continue
        prob = logits[b].float().softmax(-1)
        c_cls = -prob[:, labels[b]]
        p = F.avg_pool2d(masks[b][None].float(), 2)[0].flatten(1)
        t = F.avg_pool2d(tmasks[b][None], 2)[0].flatten(1)
        hw = p.shape[1]
        pos = F.binary_cross_entropy_with_logits(p, torch.ones_like(p), reduction="none")
        neg = F.binary_cross_entropy_with_logits(p, torch.zeros_like(p), reduction="none")
        c_bce = (pos @ t.T + neg @ (1 - t).T) / hw
        s = p.sigmoid()
        c_dice = 1 - (2 * s @ t.T + 1) / (s.sum(-1)[:, None] + t.sum(-1)[None, :] + 1)
        c = w_cls * c_cls + w_bce * c_bce + w_dice * c_dice
        r, k = linear_sum_assignment(c.cpu().numpy())
        out.append((r, k))
    return out


class SetCriterion(nn.Module):
    def __init__(self, num_classes=25, w_cls=2.0, w_bce=5.0, w_dice=5.0, eos=0.1, class_weights=None, boundary=0.0):
        super().__init__()
        self.nc, self.w_cls, self.w_bce, self.w_dice, self.boundary = num_classes, w_cls, w_bce, w_dice, boundary
        w = torch.ones(num_classes + 1)
        if class_weights is not None:
            w[:num_classes] = torch.as_tensor(class_weights, dtype=torch.float32)
        w[-1] = eos
        self.register_buffer("empty_weight", w)

    def single(self, logits, masks, labels, tmasks, bmaps, n_norm):
        idx = hungarian(logits, masks, labels, tmasks, self.w_cls, self.w_bce, self.w_dice)
        tgt = torch.full(logits.shape[:2], self.nc, dtype=torch.long, device=logits.device)
        pm, tm, bm = [], [], []
        for b, (r, k) in enumerate(idx):
            if len(r) == 0:
                continue
            r, k = torch.as_tensor(r, device=logits.device), torch.as_tensor(k, device=logits.device)
            tgt[b, r] = labels[b][k]
            pm.append(masks[b][r])
            tm.append(tmasks[b][k])
            if bmaps is not None:
                bm.append(bmaps[b][k])
        l_cls = F.cross_entropy(logits.float().transpose(1, 2), tgt, self.empty_weight)
        if not pm:
            z = masks.sum() * 0
            return l_cls, z, z
        p = torch.cat(pm).float()
        t = torch.cat(tm)
        if bmaps is not None:
            w = 1 + self.boundary * torch.cat(bm)
            l_bce = (F.binary_cross_entropy_with_logits(p, t, reduction="none") * w).flatten(1).sum(1) / w.flatten(1).sum(1)
        else:
            l_bce = F.binary_cross_entropy_with_logits(p, t, reduction="none").flatten(1).mean(1)
        s = p.sigmoid().flatten(1)
        tf = t.flatten(1)
        l_dice = 1 - (2 * (s * tf).sum(1) + 1) / (s.sum(1) + tf.sum(1) + 1)
        return l_cls, l_bce.sum() / n_norm, l_dice.sum() / n_norm

    def forward(self, out, masks, labels):
        size = out["masks"].shape[-2:]
        tmasks = [soft_targets(m, size) for m in masks]
        bmaps = [boundary_map(t) for t in tmasks] if self.boundary > 0 else None
        n_norm = max(1.0, float(sum(l.numel() for l in labels)))
        outputs = list(out["aux"]) + [(out["logits"], out["masks"])]
        if "enc_logits" in out:
            idx = out["enc_idx"]
            enc = torch.gather(out["enc_logits"], 1, idx[..., None].expand(-1, -1, out["enc_logits"].shape[-1]))
            outputs = [(enc, out["aux"][0][1])] + outputs
        total, logs = 0, {}
        for i, (lg, mk) in enumerate(outputs):
            a, b, c = self.single(lg, mk, labels, tmasks, bmaps, n_norm)
            total = total + self.w_cls * a + self.w_bce * b + self.w_dice * c
            if i == len(outputs) - 1:
                logs = {"cls": float(a), "bce": float(b), "dice": float(c)}
        logs["total"] = float(total)
        return total, logs
