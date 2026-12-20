import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from utils import ROOT, load_cfg

cfg = load_cfg()
best, name = -1, "m2f_pcb"
for t in cfg["trials"]:
    p = os.path.join(ROOT, cfg["paths"]["runs"], t["name"], "train_stats.json")
    if not os.path.exists(p):
        continue
    with open(p) as f:
        b = json.load(f)["best"]
    score = b["C1"] + b["C2"]
    if score > best:
        best, name = score, t["name"]
print(name)
