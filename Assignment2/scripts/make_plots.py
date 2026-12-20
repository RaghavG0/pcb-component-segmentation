import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from utils import ROOT, class_names, load_cfg, palette_rgb

NAMES = class_names()
COL = palette_rgb() / 255.0
TRIAL_COLORS = {"a1_yolo11n": "#7f7f7f", "m2f_vanilla": "#1f77b4", "m2f_qsel": "#ff7f0e", "m2f_pcb": "#2ca02c"}
LABELS = {"a1_yolo11n": "A-I YOLO11n-seg (ported)", "m2f_vanilla": "Mask2Former (vanilla queries)", "m2f_qsel": "+ dense query selection",
          "m2f_pcb": "+ boundary loss + class balance (final)"}


def jload(p):
    with open(p) as f:
        return json.load(f)


def runs_dir():
    return os.path.join(ROOT, load_cfg()["paths"]["runs"])


def trials():
    return [t["name"] for t in load_cfg()["trials"] if os.path.exists(os.path.join(runs_dir(), t["name"], "train_stats.json"))]


def plot_losses(out):
    ts = trials()
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    for t in ts:
        s = jload(os.path.join(runs_dir(), t, "train_stats.json"))
        h = s["history"]
        c = TRIAL_COLORS.get(t)
        ax[0].plot(h["iter"], h["train_loss"], color=c, label=f"{t} train", lw=1)
        ev = s["evals"]
        ax[0].plot([e["iter"] for e in ev], [e["val_loss"] for e in ev], "o--", color=c, label=f"{t} val", ms=3)
        ax[1].plot(h["iter"], h["train_cls"], color=c, label=t, lw=1)
        ax[2].plot(h["iter"], h["train_bce"], color=c, label=t, lw=1)
        ax[3].plot(h["iter"], h["train_dice"], color=c, label=t, lw=1)
    for a, ttl in zip(ax, ["total loss (train, val = final layer only)", "class CE (final layer)", "mask BCE (final layer)", "mask Dice (final layer)"]):
        a.set_title(ttl)
        a.set_xlabel("iteration")
        a.grid(alpha=0.3)
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.suptitle("Source-domain training losses (Graph-W + Graph-F train split)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "source_losses.png"), dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    for t in ts:
        ev = jload(os.path.join(runs_dir(), t, "train_stats.json"))["evals"]
        it = [e["iter"] for e in ev]
        c = TRIAL_COLORS.get(t)
        ax[0].plot(it, [e["semantic"]["C1"] for e in ev], "o-", color=c, label=t, ms=3)
        ax[1].plot(it, [e["semantic"]["miou"] for e in ev], "o-", color=c, ms=3)
        ax[2].plot(it, [e["instance"]["C2"] for e in ev], "o-", color=c, ms=3)
        ax[3].plot(it, [e["instance"]["AP50"] for e in ev], "o-", color=c, ms=3)
    for a, ttl in zip(ax, ["val C1 = 0.75 F1_sem + 0.25 mIoU", "val mIoU", "val C2 = 0.75 F1_inst + 0.25 AP50", "val mask AP50"]):
        a.set_title(ttl)
        a.set_xlabel("iteration")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Source validation metrics during training (used for checkpoint selection)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "source_val_metrics_vs_iter.png"), dpi=130)
    plt.close(fig)


def prf_plot(curves, task, title, path, tau_mark=None):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, c in curves.items():
        tau = c["tau"]
        if task == "semantic":
            P, R, F = c["precision_macro"], c["recall_macro"], c["f1_macro"]
        else:
            P, R, F = c["precision"], c["recall"], c["f1"]
        col = TRIAL_COLORS.get(name.split(":")[0])
        ax[0].plot(tau, P, color=col, label=LABELS.get(name, name))
        ax[1].plot(tau, R, color=col)
        ax[2].plot(tau, F, color=col)
    for a, ttl in zip(ax, ["precision", "recall", "F1"]):
        a.set_title(ttl)
        a.set_xlabel("confidence threshold t")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.grid(alpha=0.3)
        if tau_mark is not None:
            a.axvline(tau_mark, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def per_class_plot(ev_sem, ev_inst, path, title):
    fig, ax = plt.subplots(3, 1, figsize=(16, 11))
    sc = ev_sem["curve"]
    t = sc["tau"].index(ev_sem["tau"]) if ev_sem["tau"] in sc["tau"] else int(np.argmax(sc["f1_macro"]))
    x = np.arange(25)
    sup = np.array(sc["supported"])
    ax[0].bar(x - 0.2, np.where(sup, sc["per_class_f1"][t], 0), 0.4, color=COL[1:26], edgecolor="k", label="F1")
    ax[0].bar(x + 0.2, np.where(sup, sc["per_class_iou"][t], 0), 0.4, color=COL[1:26], edgecolor="k", hatch="//", label="IoU")
    ax[0].set_title(f"semantic per-class pixel F1 / IoU at t*={ev_sem['tau']}")
    ic = ev_inst["curve"]
    ti = ic["tau"].index(ev_inst["tau"]) if ev_inst["tau"] in ic["tau"] else int(np.argmax(ic["f1"]))
    ap50 = [v if v is not None else 0 for v in ev_inst["ap"]["per_class_AP50"]]
    ax[1].bar(x - 0.2, ic["per_class_f1"][ti], 0.4, color=COL[1:26], edgecolor="k", label="F1")
    ax[1].bar(x + 0.2, ap50, 0.4, color=COL[1:26], edgecolor="k", hatch="//", label="AP50")
    ax[1].set_title(f"instance per-class mask F1 (IoU>=0.5) at t*={ev_inst['tau']} and AP50")
    n = np.array(ev_inst["n_gt"])
    tp = np.array(ic["per_class_tp"][ti])
    fp = np.array(ic["per_class_fp"][ti])
    ax[2].bar(x - 0.27, n, 0.27, color="#999999", label="reference instances")
    ax[2].bar(x, tp, 0.27, color="#2ca02c", label="TP")
    ax[2].bar(x + 0.27, fp, 0.27, color="#d62728", label="FP")
    ax[2].set_yscale("symlog")
    ax[2].set_title("class-wise counts at t*")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(NAMES)
        a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=8)
    ax[0].set_ylim(0, 1)
    ax[1].set_ylim(0, 1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ablation_plot(rows, path):
    keys = [("C1", "val C1"), ("sem_f1", "val sem F1"), ("miou", "val mIoU"), ("C2", "val C2"), ("inst_f1", "val inst F1"), ("AP50", "val AP50"),
            ("mAP", "val mAP50:95"), ("dice", "matched Dice")]
    fig, ax = plt.subplots(1, 2, figsize=(18, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    x = np.arange(len(keys))
    w = 0.8 / max(1, len(rows))
    for i, (name, r) in enumerate(rows.items()):
        ax[0].bar(x + i * w - 0.4 + w / 2, [r.get(k, 0) or 0 for k, _ in keys], w, color=TRIAL_COLORS.get(name), label=LABELS.get(name, name))
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([l for _, l in keys])
    ax[0].set_ylim(0, 1)
    ax[0].grid(alpha=0.3, axis="y")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Controlled comparison on the source validation split (same tiles, same evaluator)")
    for name, r in rows.items():
        ax[1].scatter(r["params"] / 1e6, r["C2"], s=40 + r.get("ms", 0), color=TRIAL_COLORS.get(name), label=f"{name} ({r.get('ms', 0):.0f} ms/tile)")
    ax[1].axvline(23.569148, color="r", ls="--", lw=1)
    ax[1].axvline(23.569148 / 1.21, color="g", ls=":", lw=1)
    ax[1].set_xlabel("inference parameters (M)")
    ax[1].set_ylabel("val C2")
    ax[1].set_title("size vs quality (red: P_max, green: full E_i bonus)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pseudo_bar(ps, path):
    keys = [("C1_ps", "C1^ps"), ("f1_macro_ps", "F1_sem^ps"), ("miou_ps", "mIoU^ps"), ("C2_ps", "C2^ps"), ("f1_ps", "F1_inst^ps"), ("AP50_ps", "AP50^ps"),
            ("mAP50_95_ps", "mAP50:95^ps"), ("matched_dice", "matched Dice")]
    fig, ax = plt.subplots(figsize=(14, 4.6))
    x = np.arange(len(keys))
    w = 0.8 / max(1, len(ps))
    for i, (name, r) in enumerate(ps.items()):
        vals = []
        for k, _ in keys:
            v = r.get("semantic", {}).get(k, r.get("instance", {}).get(k))
            vals.append(v or 0)
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, color=TRIAL_COLORS.get(name), label=LABELS.get(name, name))
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    ax.set_title("Diagnostic pseudo-reference agreement on the public DSLR subset (self-built YOLO26-L + SAM reference, not human GT, thresholds from source val)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    cfg = load_cfg()
    out = os.path.join(ROOT, "results", "plots")
    os.makedirs(out, exist_ok=True)
    rd = runs_dir()
    plot_losses(out)
    ft = os.path.join(rd, "final_trial.txt")
    final = open(ft).read().strip() if os.path.exists(ft) else "m2f_pcb"
    sem_curves, inst_curves, rows = {}, {}, {}
    bench = jload(os.path.join(rd, "benchmark.json")) if os.path.exists(os.path.join(rd, "benchmark.json")) else {"models": {}}
    for t in ["a1_yolo11n"] + trials():
        if t == "a1_yolo11n":
            p = os.path.join(rd, t, "val_eval.json")
            if not os.path.exists(p):
                continue
            es = ei = jload(p)
            es, ei = es["semantic"], ei["instance"]
        else:
            es = jload(os.path.join(rd, t, "best_semantic_eval.json"))["semantic"]
            ei = jload(os.path.join(rd, t, "best_instance_eval.json"))["instance"]
        sem_curves[t], inst_curves[t] = es["curve"], ei["curve"]
        b = bench["models"].get(t, {})
        rows[t] = {"C1": es["C1"], "sem_f1": es["f1_macro"], "miou": es["miou"], "C2": ei["C2"], "inst_f1": ei["f1"], "AP50": ei["AP50"],
                   "mAP": ei["mAP50_95"], "dice": ei["matched_dice"], "params": b.get("params_inference", 0), "ms": b.get("ms_per_tile", 0)}
        if t == final:
            per_class_plot(es, ei, os.path.join(out, "source_val_per_class_final.png"), f"Final model ({t}) per-class results on source validation")
        if t == "a1_yolo11n":
            per_class_plot(es, ei, os.path.join(out, "source_val_per_class_a1_baseline.png"), "A-I YOLO11n-seg baseline per-class results on source validation")
    prf_plot(sem_curves, "semantic", "Semantic P/R/F1 (macro over supported classes) vs threshold, source validation", os.path.join(out, "semantic_PRF_threshold_source_val.png"))
    prf_plot(inst_curves, "instance", "Instance P/R/F1 (class-aware, one-to-one, mask IoU>=0.5) vs threshold, source validation",
             os.path.join(out, "instance_PRF_threshold_source_val.png"))
    if rows:
        ablation_plot(rows, os.path.join(out, "ablation_summary.png"))
    pd = os.path.join(rd, "pseudo")
    if os.path.isdir(pd):
        ps = {n[:-5]: jload(os.path.join(pd, n)) for n in sorted(os.listdir(pd)) if n.endswith(".json")}
        if ps:
            sem = {k: v["semantic"]["curve"] for k, v in ps.items() if "semantic" in v}
            ins = {k: v["instance"]["curve"] for k, v in ps.items() if "instance" in v}
            if sem:
                prf_plot(sem, "semantic", "Semantic P/R/F1 vs threshold on the public DSLR subset (pseudo-reference, diagnostic only)", os.path.join(out, "semantic_PRF_threshold_pseudo_ref.png"))
            if ins:
                prf_plot(ins, "instance", "Instance P/R/F1 vs threshold on the public DSLR subset (pseudo-reference, diagnostic only)", os.path.join(out, "instance_PRF_threshold_pseudo_ref.png"))
            pseudo_bar(ps, os.path.join(out, "pseudo_reference_diagnostic.png"))
            if final in ps and "semantic" in ps[final] and "instance" in ps[final]:
                per_class_plot({"curve": ps[final]["semantic"]["curve"], "tau": ps[final]["semantic"]["tau"]},
                               {"curve": ps[final]["instance"]["curve"], "tau": ps[final]["instance"]["tau"], "ap": ps[final]["instance"]["ap"], "n_gt": ps[final]["instance"]["n_ref"]},
                               os.path.join(out, "pseudo_ref_per_class_final.png"), "Final model vs self-built teacher reference on the public DSLR subset (diagnostic)")
    print("plots written to", out)


if __name__ == "__main__":
    main()
