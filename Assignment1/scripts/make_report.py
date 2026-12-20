import json
import os
import re
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p)) if os.path.exists(p) else []


def f(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "-"


def cls_table(stats):
    if not stats:
        return "_Classification trials not run yet._"
    best = max(stats, key=lambda s: s["val_metrics"]["S_cls"])
    rows = ["| Trial | Arch (init) | Loss / sampler | Total params | Trainable params | Epochs | t* (val) | Val S_cls | Test P_macro | Test R_macro | Test F1_macro | **Test S_cls** | Runtime (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in stats:
        v, t = s["val_metrics"], s["test_metrics"]
        mark = " (selected)" if s is best else ""
        init = "ImageNet" if s.get("pretrained") else "scratch"
        fr = s.get("freeze_backbone")
        init += {False: "", "partial": ", last-2-blocks+head trainable", True: ", head only"}.get(fr, "")
        rows.append(f"| {s['config_name']}{mark} | {s['architecture']} ({init}) | {s['loss']} / {s['sampler']} | {s['total_params']:,} | {s['trainable_params']:,} | {s['epochs']} | {s['threshold']:.2f} | {f(v['S_cls'])} | {f(t['precision_macro'])} | {f(t['recall_macro'])} | {f(t['f1_macro'])} | **{f(t['S_cls'])}** | {s['runtime']} |")
    groups = defaultdict(list)
    for s in stats:
        groups[re.sub(r"_seed\d+$", "", s["config_name"])].append(s)
    for g, runs in groups.items():
        if len(runs) > 1:
            seeds = ", ".join(str(r["seed"]) for r in runs)
            rows += ["", f"**Seed repeats of `{g}`** (seeds {seeds}), test mean ± std over {len(runs)} runs:", "",
                     "| Metric | Mean ± std |", "|---|---|"]
            for k in ("precision_macro", "recall_macro", "f1_macro", "S_cls"):
                v = np.array([r["test_metrics"][k] for r in runs])
                rows.append(f"| {k} | {v.mean():.4f} ± {v.std(ddof=1):.4f} |")
    pc = best["test_metrics"]["per_class"]
    rows += ["", f"Per-class test metrics of the selected model (**{best['config_name']}**, chosen by validation S_cls, t* = {best['threshold']:.2f}):", "",
             "| Class | Support | P | R | F1 |", "|---|---:|---:|---:|---:|"]
    rows += [f"| {k} | {v['support']} | {f(v['precision'])} | {f(v['recall'])} | {f(v['f1'])} |" for k, v in pc.items()]
    return "\n".join(rows)


def init_name(w):
    if w.startswith("checkpoints/"):
        return f"warm start from {os.path.splitext(os.path.basename(w))[0]}"
    return f"{w} (COCO)"


def seg_table(stats):
    if not stats:
        return "_Segmentation trials not run yet._"
    best = max(stats, key=lambda s: s["val_metrics"]["S_seg"])
    rows = ["| Trial | Init weights | imgsz | Params (all trainable) | Epochs | t* (val) | Val S_seg | Test AP50 | Test mAP50:95 | Test mask F1@t* | **Test S_seg** | Final train loss | Final val loss | Runtime (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in stats:
        v, t = s["val_metrics"], s["test_metrics"]
        mark = " (selected)" if s is best else ""
        rows.append(f"| {s['config_name']}{mark} | {init_name(s['weights_init'])} | {s['imgsz']} | {s['trainable_params']:,} | {s['epochs']} | {s['threshold']:.3f} | {f(v['S_seg'])} | {f(t['AP50'])} | {f(t['mAP50_95'])} | {f(t['mask_F1'])} | **{f(t['S_seg'])}** | {f(s['train_loss'][-1])} | {f(s['val_loss'][-1])} | {s['runtime']} |")
    pc = best["test_metrics"]["per_class"]
    rows += ["", f"Class-wise test metrics of the selected model (**{best['config_name']}**, chosen by validation S_seg, t* = {best['threshold']:.3f}):", "",
             "| Class | AP50 | AP50:95 | F1@t* |", "|---|---:|---:|---:|"]
    rows += [f"| {k} | {f(v['AP50'])} | {f(v['AP50_95'])} | {f(v['F1'])} |" for k, v in pc.items()]
    return "\n".join(rows)


def compare_plot(stats, key, metrics, out):
    if not stats:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(metrics)
    for j, m in enumerate(metrics):
        ax.bar([i + j * w for i in range(len(stats))], [s["test_metrics"][m] for s in stats], w, label=m)
    ax.set_xticks([i + w * (len(metrics) - 1) / 2 for i in range(len(stats))], [f"{s['config_name']}\n{s['trainable_params'] / 1e6:.2f}M trainable" for s in stats], fontsize=8)
    ax.set(title=f"{key}: test metrics per trial", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    cs = load("results/classification/classification_stats.json")
    ss = load("results/segmentation/segmentation_stats.json")
    compare_plot(cs, "Classification", ["precision_macro", "recall_macro", "f1_macro", "S_cls"], os.path.join(ROOT, "results", "classification", "trial_comparison.png"))
    compare_plot(ss, "Segmentation", ["AP50", "mAP50_95", "mask_F1", "S_seg"], os.path.join(ROOT, "results", "segmentation", "trial_comparison.png"))
    p = os.path.join(ROOT, "README.md")
    s = open(p, encoding="utf-8").read()
    s = re.sub(r"(<!-- RESULTS_CLS -->).*?(<!-- /RESULTS_CLS -->)", lambda m: f"{m.group(1)}\n{cls_table(cs)}\n{m.group(2)}", s, flags=re.S)
    s = re.sub(r"(<!-- RESULTS_SEG -->).*?(<!-- /RESULTS_SEG -->)", lambda m: f"{m.group(1)}\n{seg_table(ss)}\n{m.group(2)}", s, flags=re.S)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("README updated")


if __name__ == "__main__":
    main()
