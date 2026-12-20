import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "common"))

from utils import ROOT, load_cfg

SOURCE = "Graph-W + Graph-F source training split only (Assignment-I splits, seed 42); no DSLR labels or pseudo-labels"


def jload(p):
    with open(p) as f:
        return json.load(f)


def strip_curve(d):
    return {k: v for k, v in d.items() if k not in ("curve", "ap", "n_gt")}


def pseudo(runs, name, task):
    p = os.path.join(runs, "pseudo", name + ".json")
    if not os.path.exists(p):
        return None
    d = jload(p)
    if task not in d:
        return None
    out = strip_curve(d[task])
    out["note"] = "agreement with our self-built YOLO26-L + SAM 2.1 teacher (teacher-repro-1.0) on the 12 public diagnostic boards; not human ground truth, not the Instructor reference"
    out["boards"] = d.get("boards")
    return out


def trial_record(runs, cfg, bench, name, task, final):
    st = jload(os.path.join(runs, name, "train_stats.json"))
    ev = jload(os.path.join(runs, name, f"best_{task}_eval.json"))
    b = bench["models"].get(name, {})
    h = st["history"]
    return {
        "run_id": name,
        "task": task,
        "seed": st["seed"],
        "selected_as_final": name == final,
        "query_mode": st["query_mode"],
        "boundary_loss": st["boundary_loss"],
        "class_balance": st["class_balance"],
        "iters": st["iters"],
        "best_iter": ev["iter"],
        "train_loss": {"iter": h["iter"], "total": h["train_loss"], "cls": h["train_cls"], "bce": h["train_bce"], "dice": h["train_dice"]},
        "val_loss": {"iter": [e["iter"] for e in st["evals"]], "total": [e["val_loss"] for e in st["evals"]]},
        "val_metrics": strip_curve(ev[task]),
        "val_metrics_per_eval": [{"iter": e["iter"], task: strip_curve(e[task])} for e in st["evals"]],
        "params_total": b.get("params_total", st["params_total"]),
        "params_inference": b.get("params_inference", st["params_total"]),
        "params_trainable": st["params_trainable"],
        "runtime": {"train_seconds": round(st["runtime_s"], 1), "ms_per_tile_1024": b.get("ms_per_tile"), "peak_gpu_mem_mb": b.get("peak_mem_mb"),
                    "device": bench.get("device")},
        "data_source": SOURCE,
        "threshold": ev[task]["tau"],
        "threshold_source": "argmax of " + ("macro F1" if task == "semantic" else "instance F1") + " on source validation, grid 0.00-1.00 step 0.05",
        "checkpoint": f"checkpoints/best_{task}.ckpt" if name == final else f"runs/{name}/export/best_{task}.ckpt (not shipped)",
        "teacher_version": "none (zero-shot; no teacher labels used for training or selection)",
        "pseudo_metrics": pseudo(runs, name, task),
    }


def baseline_record(runs, bench, task):
    p = os.path.join(runs, "a1_yolo11n", "val_eval.json")
    if not os.path.exists(p):
        return None
    ev = jload(p)
    b = bench["models"].get("a1_yolo11n", {})
    return {
        "run_id": "a1_yolo11n",
        "task": task,
        "seed": 42,
        "selected_as_final": False,
        "iters": None,
        "train_loss": "see ../Assignment1 (seg_yolo11n_1024_long), not retrained",
        "val_loss": None,
        "val_metrics": strip_curve(ev[task]),
        "params_total": ev["params_total"],
        "params_inference": b.get("params_inference", ev["params_total"]),
        "params_trainable": ev["params_total"],
        "runtime": {"ms_per_tile_1024": b.get("ms_per_tile"), "peak_gpu_mem_mb": b.get("peak_mem_mb"), "device": bench.get("device")},
        "data_source": "Assignment-I training split (Graph-W + Graph-F)",
        "threshold": ev[task]["tau"],
        "threshold_source": "same rule as the new model, source validation",
        "checkpoint": ev["checkpoint"],
        "teacher_version": "none",
        "pseudo_metrics": pseudo(runs, "a1_yolo11n", task),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    cfg = load_cfg()
    runs = a.runs or os.path.join(ROOT, cfg["paths"]["runs"])
    bench = jload(os.path.join(runs, "benchmark.json"))
    final = open(os.path.join(runs, "final_trial.txt")).read().strip()
    tp = os.path.join(runs, "teacher_yolo26l", "teacher_stats.json")
    teacher = jload(tp) if os.path.exists(tp) else None
    if teacher:
        teacher["checkpoint"] = "runs/teacher_yolo26l/weights/best.pt (offline only, not shipped)"
        teacher["teacher_version"] = "teacher-repro-1.0"
        teacher["use"] = "pseudo-references on the public diagnostic boards only; never used for student training, thresholds or selection"
    audit = {"P_max_yolo26m_seg_fused": bench["P_max_yolo26m_seg_fused"], "yolo26l_seg_fused": bench.get("yolo26l_seg_fused"),
             "final_params_inference": bench["models"][final]["params_inference"], "compliant": bench["models"][final]["compliant"],
             "E_i": bench["models"][final]["E_i"], "data_ratio_r": cfg["data"]["data_ratio"], "A_i": 1.0}
    for task in ("semantic", "instance"):
        recs = [baseline_record(runs, bench, task)] + [trial_record(runs, cfg, bench, t["name"], task, final) for t in cfg["trials"]
                                                        if os.path.exists(os.path.join(runs, t["name"], "train_stats.json"))]
        recs = [r for r in recs if r is not None]
        ho = os.path.join(a.out, "source_heldout_eval.json")
        px = os.path.join(a.out, "dslr_proxy_checks.json")
        ho = jload(ho) if os.path.exists(ho) else None
        px = jload(px) if os.path.exists(px) else None
        for r in recs:
            if ho and r["run_id"] in ho["results"]:
                r["source_board_disjoint_metrics"] = {k: v[task] for k, v in ho["results"][r["run_id"]].items()}
            if px and r["run_id"] in px["models"]:
                r["dslr_proxy_checks"] = px["models"][r["run_id"]]["total"]
        fin = next(r for r in recs if r["run_id"] == final)
        out = dict(fin)
        out["ablation_runs"] = recs
        out["parameter_audit"] = audit
        out["teacher"] = teacher
        if px and "teacher (teacher-repro-1.0)" in px["models"]:
            out["teacher_reliability_check"] = px["models"]["teacher (teacher-repro-1.0)"]["total"]
        if ho:
            out["source_board_disjoint_definition"] = {k: ho[k] for k in ("definition", "tiles", "size_bins_px", "boundary_f1") if k in ho}
        os.makedirs(os.path.join(a.out, task), exist_ok=True)
        path = os.path.join(a.out, task, f"{task}_stats.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(path, "final", final, "threshold", out["threshold"], {k: round(v, 4) for k, v in out["val_metrics"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
