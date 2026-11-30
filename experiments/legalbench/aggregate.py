"""Combine per-task LegalBench results: balanced accuracy per task, macro mean, bootstrap intervals.

Usage: aggregate.py [run]    (a folder in legalbench/results/; default v3)
Reads the fold results of the earlier harness runs: v1, v2_partial and v3.
"""

import glob
import os
import sys
import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
ROWS = ("raw", "baseline", "final")

tasks = {}
run = sys.argv[1] if len(sys.argv) > 1 else "v3"
paths = sorted(glob.glob(f"{S}/legalbench/results/{run}/*.json"))
if not paths:
    sys.exit(f"No results in experiments/legalbench/results/{run}/.")
for path in paths:
    d = json.load(open(path))
    y = np.array([r["y"] for r in d["rows"]])
    preds = {k: np.array([np.argmax(r[k]) for r in d["rows"]]) for k in ROWS}
    tasks[d["task"]] = (y, preds, d)


def bacc(y, p):
    return balanced_accuracy_score(y, p)


print(f"{'task':<44}{'n':>5}{'raw':>8}{'recal':>8}{'final':>8}{'gain':>8}  kept questions per fold")
for t, (y, p, d) in tasks.items():
    s = {k: bacc(y, p[k]) for k in ROWS}
    kept = [len(f["questions"]) for f in d["folds"]]
    print(f"{t:<44}{len(y):>5}{s['raw']:>8.3f}{s['baseline']:>8.3f}{s['final']:>8.3f}{s['final'] - s['baseline']:>+8.3f}  {kept}")

rng = np.random.default_rng(0)
B = 2000
boot = {k: [] for k in ROWS}
for _ in range(B):
    per = {k: [] for k in ROWS}
    for y, p, _ in tasks.values():
        idx = rng.integers(0, len(y), len(y))
        for k in ROWS:
            per[k].append(bacc(y[idx], p[k][idx]))
    for k in ROWS:
        boot[k].append(np.mean(per[k]))
point = {k: np.mean([bacc(y, p[k]) for y, p, _ in tasks.values()]) for k in ROWS}
print(f"\nmacro mean over {len(tasks)} tasks (balanced accuracy, 95% bootstrap interval):")
for k in ROWS:
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    print(f"  {k:<9} {point[k]:.3f}  [{lo:.3f}, {hi:.3f}]")
for a, b in (("final", "baseline"), ("final", "raw"), ("baseline", "raw")):
    diff = np.array(boot[a]) - np.array(boot[b])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"  {a} - {b}: {point[a] - point[b]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

jev = sum(d["jev_prompt_tokens"] for _, _, d in tasks.values())
calls = sum(f["jev_calls"] for _, _, d in tasks.values() for f in d["folds"])
teach = sum(f["teacher_calls"] for _, _, d in tasks.values() for f in d["folds"])
tin = sum((u or {}).get("prompt_tokens", 0) or 0 for _, _, d in tasks.values() for u in d["teacher_usage"])
tout = sum((u or {}).get("completion_tokens", 0) or 0 for _, _, d in tasks.values() for u in d["teacher_usage"])
print(f"\nJev: {calls} calls, {jev} billed prompt tokens. Teacher: {teach} calls, {tin} in / {tout} out tokens.")
