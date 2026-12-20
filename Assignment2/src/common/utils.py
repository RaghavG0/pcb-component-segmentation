import hashlib
import json
import os
import platform
import random

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_cfg():
    with open(os.path.join(ROOT, os.environ.get("A2_CONFIG", "config.yml"))) as f:
        return yaml.safe_load(f)


def load_mapping():
    with open(os.path.join(ROOT, "data_mapping.json")) as f:
        return json.load(f)


def trial_cfg(cfg, name):
    for t in cfg["trials"]:
        if t["name"] == name:
            return t
    raise KeyError(name)


def class_names(mapping=None):
    mapping = mapping or load_mapping()
    return [c["designator"] for c in mapping["classes"]]


def palette_rgb(mapping=None):
    mapping = mapping or load_mapping()
    out = np.zeros((256, 3), np.uint8)
    for c in mapping["classes"]:
        h = c["color"].lstrip("#")
        out[c["id"]] = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return out


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    import torch
    import timm
    out = {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__, "numpy": np.__version__}
    try:
        import cv2
        out["opencv"] = cv2.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
