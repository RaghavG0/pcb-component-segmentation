import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def load_split(root, split, limit=None):
    with open(os.path.join(root, "meta.json")) as f:
        meta = json.load(f)[split]
    names = sorted(meta)
    if limit:
        names = names[:limit]
    imgs, ids = [], []
    for n in names:
        imgs.append(cv2.imread(os.path.join(root, "images", split, n + ".jpg")))
        ids.append(cv2.imread(os.path.join(root, "inst", split, n + ".png"), cv2.IMREAD_UNCHANGED))
    return names, imgs, ids, [np.array(meta[n], np.int64) for n in names]


def repeat_factors(classes, thr=0.1):
    n = len(classes)
    freq = np.zeros(26)
    for c in classes:
        for k in set(c.tolist()):
            freq[k] += 1
    freq /= max(1, n)
    rc = np.where(freq > 0, np.maximum(1.0, np.sqrt(thr / np.maximum(freq, 1e-9))), 1.0)
    return np.array([max([1.0] + [rc[k] for k in set(c.tolist())]) for c in classes])


def color_jitter(img, rng):
    if rng.random() < 0.5:
        img = img[:, :, rng.permutation(3)]
    img = img.astype(np.float32)
    if rng.random() < 0.8:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-25, 25)) % 180
        hsv[..., 1] *= rng.uniform(0.5, 1.5)
        hsv[..., 2] *= rng.uniform(0.6, 1.4)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.8:
        img = (img - img.mean()) * rng.uniform(0.7, 1.3) + img.mean() + rng.uniform(-25, 25)
    if rng.random() < 0.1:
        g = img.mean(2, keepdims=True)
        img = np.repeat(g, 3, 2)
    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.25:
        img = img + rng.normal(0, rng.uniform(2, 8), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        q = int(rng.integers(40, 90))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return img


def background_patch(img, ids, rng):
    h, w = ids.shape
    side = rng.integers(4)
    frac = rng.uniform(0.1, 0.45)
    base = rng.uniform(0, 60) if rng.random() < 0.7 else rng.uniform(90, 220)
    tint = rng.uniform(-10, 10, 3)
    noise = rng.normal(0, rng.uniform(2, 10), (h, w, 3))
    fill = np.clip(base + tint + noise, 0, 255).astype(np.uint8)
    m = np.zeros((h, w), bool)
    if side == 0:
        m[:, :int(w * frac)] = True
    elif side == 1:
        m[:, w - int(w * frac):] = True
    elif side == 2:
        m[:int(h * frac)] = True
    else:
        m[h - int(h * frac):] = True
    img = img.copy()
    img[m] = fill[m]
    ids = ids.copy()
    ids[m] = 0
    return img, ids


class TileTrainSet(Dataset):
    def __init__(self, root, crop=768, scale=(0.6, 1.8), bg_p=0.3, class_balance=False, length=10 ** 7, seed=0):
        self.names, self.imgs, self.ids, self.cls = load_split(root, "train")
        self.crop, self.scale, self.bg_p, self.length, self.seed = crop, scale, bg_p, length, seed
        w = repeat_factors(self.cls) if class_balance else np.ones(len(self.cls))
        self.p = w / w.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, random.getrandbits(32)))
        k = rng.choice(len(self.imgs), p=self.p)
        img, ids, cls = self.imgs[k], self.ids[k], self.cls[k]
        s = float(np.exp(rng.uniform(np.log(self.scale[0]), np.log(self.scale[1]))))
        src = int(round(self.crop / s))
        h, w = ids.shape
        x0 = int(rng.integers(0, max(1, w - src + 1)))
        y0 = int(rng.integers(0, max(1, h - src + 1)))
        ci, cd = img[y0:y0 + src, x0:x0 + src], ids[y0:y0 + src, x0:x0 + src]
        if ci.shape[0] < src or ci.shape[1] < src:
            pi = np.zeros((src, src, 3), np.uint8)
            pi[:] = rng.integers(0, 60)
            pd = np.zeros((src, src), ids.dtype)
            pi[:ci.shape[0], :ci.shape[1]] = ci
            pd[:cd.shape[0], :cd.shape[1]] = cd
            ci, cd = pi, pd
        ci = cv2.resize(ci, (self.crop, self.crop), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        cd = cv2.resize(cd, (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            ci, cd = ci[:, ::-1], cd[:, ::-1]
        if rng.random() < 0.5:
            ci, cd = ci[::-1], cd[::-1]
        if rng.random() < 0.5:
            ci, cd = ci.transpose(1, 0, 2), cd.T
        ci, cd = np.ascontiguousarray(ci), np.ascontiguousarray(cd)
        if rng.random() < self.bg_p:
            ci, cd = background_patch(ci, cd, rng)
        ci = color_jitter(ci, rng)
        u, cnt = np.unique(cd, return_counts=True)
        keep = [int(x) for x, c in zip(u, cnt) if x > 0 and c >= 6]
        if len(keep) > 280:
            keep = sorted(rng.choice(keep, 280, replace=False).tolist())
        masks = np.stack([cd == x for x in keep]) if keep else np.zeros((0, self.crop, self.crop), bool)
        labels = np.array([cls[x - 1] - 1 for x in keep], np.int64)
        return torch.from_numpy(ci[:, :, ::-1].copy()).permute(2, 0, 1), torch.from_numpy(masks), torch.from_numpy(labels)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch]


def normalize(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() - mean) / std
