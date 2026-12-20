import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from ultralytics import YOLO

from utils import ROOT, load_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "a1_yolo", "data.yaml"))
    a = ap.parse_args()
    cfg = load_cfg()
    tc = cfg["teacher"]
    t0 = time.time()
    model = YOLO(os.path.join(ROOT, "weights", tc["detector"]))
    model.train(data=a.data, imgsz=tc["imgsz"], epochs=tc["epochs"], time=a.hours or tc["hours"], batch=8, workers=4, seed=cfg["seed"],
                project=os.path.join(ROOT, cfg["paths"]["runs"]), name="teacher_yolo26l", exist_ok=True, degrees=90, flipud=0.5,
                fliplr=0.5, close_mosaic=5, cos_lr=True, patience=100, plots=True, verbose=True)
    best = os.path.join(ROOT, cfg["paths"]["runs"], "teacher_yolo26l", "weights", "best.pt")
    m = YOLO(best)
    r = m.val(data=a.data, split="val", imgsz=tc["imgsz"], batch=8, conf=0.001, plots=False)
    stats = {"detector": tc["detector"], "data": "Assignment-I source tiles (Graph-W + Graph-F), 25 classes", "runtime_s": time.time() - t0,
             "val_mask_AP50": float(r.seg.map50), "val_mask_mAP50_95": float(r.seg.map), "val_box_AP50": float(r.box.map50),
             "params": sum(p.numel() for p in m.model.parameters()), "checkpoint": best}
    with open(os.path.join(ROOT, cfg["paths"]["runs"], "teacher_yolo26l", "teacher_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(stats)


if __name__ == "__main__":
    main()
