import json
import os
import shutil
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from model import build_model
from utils import ROOT, load_cfg

from ultralytics import YOLO


def timeit(fn, x, device, n=20):
    for _ in range(3):
        fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(n):
        fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t) / n * 1000, torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None


def main():
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(1, 3, 1024, 1024, device=device)
    out = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "input": "1 x 3 x 1024 x 1024 tile, bf16 autocast, batch 1", "models": {}}
    y = YOLO(os.path.join(ROOT, "weights", "yolo26m-seg.pt"))
    y.fuse()
    out["P_max_yolo26m_seg_fused"] = sum(p.numel() for p in y.model.parameters())
    y = YOLO(os.path.join(ROOT, "weights", "yolo26l-seg.pt"))
    y.fuse()
    out["yolo26l_seg_fused"] = sum(p.numel() for p in y.model.parameters())
    for t in cfg["trials"]:
        m = build_model(cfg["model"], t["query_mode"]).to(device).eval()
        tot = sum(p.numel() for p in m.parameters())

        def f(inp, m=m):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                return m(inp)
        ms, mem = timeit(f, x, device)
        out["models"][t["name"]] = {"params_total": tot, "params_inference": tot, "params_trainable_during_training": tot, "ms_per_tile": round(ms, 2),
                                    "peak_mem_mb": round(mem, 1) if mem else None}
        del m
    tmp = os.path.join(tempfile.mkdtemp(), "a1.pt")
    shutil.copy(os.path.join(ROOT, cfg["paths"]["a1_segment_ckpt"]), tmp)
    a1 = YOLO(tmp)
    net = a1.model.to(device).eval()
    tot = sum(p.numel() for p in net.parameters())

    def g(inp):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return net(inp)
    ms, mem = timeit(g, x, device)
    out["models"]["a1_yolo11n"] = {"params_total": tot, "params_inference": tot, "params_trainable_during_training": tot, "ms_per_tile": round(ms, 2),
                                   "peak_mem_mb": round(mem, 1) if mem else None}
    for k, v in out["models"].items():
        v["E_i"] = round(min(1.10, max(1.0, (out["P_max_yolo26m_seg_fused"] / v["params_inference"]) ** 0.5)), 4)
        v["compliant"] = v["params_inference"] <= out["P_max_yolo26m_seg_fused"]
    with open(os.path.join(ROOT, cfg["paths"]["runs"], "benchmark.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
