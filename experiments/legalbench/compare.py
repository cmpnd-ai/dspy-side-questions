"""Compare two LegalBench runs on the same folds: balanced accuracy per task and macro mean with paired bootstrap.

Usage: compare.py [run_a run_b]    (paths under experiments/; default legalbench/results/v1 legalbench/results/v3)
"""

import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
A, B = (f"{S}/{d}" for d in (sys.argv[1:3] if len(sys.argv) > 2 else ("legalbench/results/v1", "legalbench/results/v3")))
for d in (A, B):
    if not glob.glob(f"{d}/*.json"):
        sys.exit(f"No results in {d}/.")


def load(d):
    out = {}
    for p in glob.glob(f"{d}/*.json"):
        r = json.load(open(p))
        rows = sorted(r["rows"], key=lambda x: x["index"])
        out[r["task"]] = {
            "idx": [x["index"] for x in rows], "y": np.array([x["y"] for x in rows]),
            **{k: np.array([np.argmax(x[k]) for x in rows]) for k in ("raw", "baseline", "final")},
            "kept": [len(f["questions"]) for f in r["folds"]],
            "teacher": sum(f["teacher_calls"] for f in r["folds"]),
            "tin": sum((u or {}).get("prompt_tokens", 0) or 0 for u in r["teacher_usage"]),
        }
    return out


a, b = load(A), load(B)
tasks = sorted(set(a) & set(b))
ba = balanced_accuracy_score
print(f"{'task':<44}{'raw':>7}{'recal':>7}{'v1':>7}{'v2':>7}{'v2-v1':>8}  kept v1 -> v2")
for t in tasks:
    assert a[t]["idx"] == b[t]["idx"], t
    y = a[t]["y"]
    print(f"{t:<44}{ba(y, b[t]['raw']):>7.3f}{ba(y, b[t]['baseline']):>7.3f}{ba(y, a[t]['final']):>7.3f}"
          f"{ba(y, b[t]['final']):>7.3f}{ba(y, b[t]['final']) - ba(y, a[t]['final']):>+8.3f}  {a[t]['kept']} -> {b[t]['kept']}")

rng = np.random.default_rng(0)
keys = {"raw (v2)": (b, "raw"), "recal (v2)": (b, "baseline"), "final v1": (a, "final"), "final v2": (b, "final")}
boot = {k: [] for k in keys}
for _ in range(2000):
    per = {k: [] for k in keys}
    for t in tasks:
        y = a[t]["y"]
        i = rng.integers(0, len(y), len(y))
        for k, (run, col) in keys.items():
            per[k].append(ba(y[i], run[t][col][i]))
    for k in keys:
        boot[k].append(np.mean(per[k]))
point = {k: np.mean([ba(a[t]["y"], run[t][col]) for t in tasks]) for k, (run, col) in keys.items()}
print(f"\nmacro mean over {len(tasks)} tasks:")
for k in keys:
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    print(f"  {k:<11} {point[k]:.3f}  [{lo:.3f}, {hi:.3f}]")
for x, y_ in (("final v2", "final v1"), ("final v2", "recal (v2)"), ("final v2", "raw (v2)")):
    d = np.array(boot[x]) - np.array(boot[y_])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {x} - {y_}: {point[x] - point[y_]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
for name, run in (("v1", a), ("v2", b)):
    print(f"teacher {name}: {sum(run[t]['teacher'] for t in tasks)} calls, {sum(run[t]['tin'] for t in tasks)} input tokens")
