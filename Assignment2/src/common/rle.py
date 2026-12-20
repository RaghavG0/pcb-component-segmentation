import numpy as np


def rle_encode(mask):
    v = np.asarray(mask, np.uint8).flatten(order="F")
    d = np.flatnonzero(np.diff(np.r_[0, v, 0]))
    counts = np.diff(np.r_[0, d]).tolist()
    if not len(d) or d[-1] < len(v):
        counts.append(len(v) - (d[-1] if len(d) else 0))
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(c) for c in counts]}


def rle_decode(rle):
    h, w = rle["size"]
    v = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for c in rle["counts"]:
        if val:
            v[pos:pos + c] = 1
        pos += c
        val ^= 1
    return v.reshape((w, h)).T.astype(bool)
