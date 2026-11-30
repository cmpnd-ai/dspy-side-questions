"""Summarize a SummEval run: correlation with expert consistency ratings, pooled over all held-out summaries.

Usage: aggregate.py [results subdirectory, default latest]
Intervals resample source documents, since a document's 16 summaries are not independent.
"""

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
run = sys.argv[1] if len(sys.argv) > 1 else "latest"
paths = sorted(glob.glob(f"{S}/summeval/results/{run}/fold*.json"))
if not paths:
    sys.exit(f"No fold results in experiments/summeval/results/{run}/.")
folds = [json.load(open(p)) for p in paths]
rows = [r for f in folds for r in f["rows"]]
docs = sorted({r["doc_id"] for r in rows})
by_doc = {d: [r for r in rows if r["doc_id"] == d] for d in docs}
COLS = ("raw", "baseline", "final")


def metrics(rs):
    y = np.array([r["y"] for r in rs])
    out = {}
    for c in COLS:
        p = np.array([r[c] for r in rs])
        out[c] = {"spearman": spearmanr(p, y).statistic, "kendall": kendalltau(p, y).statistic,
                  "mae": float(np.abs(p - y).mean()),
                  "qwk": cohen_kappa_score(np.rint(y).astype(int), np.clip(np.rint(p), 0, 4).astype(int),
                                           weights="quadratic")}
    return out


point = metrics(rows)
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    pick = rng.choice(docs, len(docs))
    boot.append(metrics([r for d in pick for r in by_doc[d]]))

print(f"SummEval consistency, {len(rows)} held-out summaries from {len(docs)} documents, {len(folds)} folds")
print(f"{'':<10}" + "".join(f"{m:>22}" for m in ("spearman", "kendall", "mae", "qwk")))
for c in COLS:
    cells = []
    for m in ("spearman", "kendall", "mae", "qwk"):
        lo, hi = np.percentile([b[c][m] for b in boot], [2.5, 97.5])
        cells.append(f"{point[c][m]:.3f} [{lo:.3f},{hi:.3f}]")
    print(f"{c:<10}" + "".join(f"{x:>22}" for x in cells))
for a, b in (("final", "baseline"), ("final", "raw")):
    d = np.array([x[a]["spearman"] - x[b]["spearman"] for x in boot])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"spearman {a} - {b}: {point[a]['spearman'] - point[b]['spearman']:+.3f} [{lo:+.3f}, {hi:+.3f}]")

for f in folds:
    print(f"\nfold {f['fold']}: train {f['n_train']}, val {f['n_val']}, test {f['n_test']}, "
          f"{f['teacher_calls']} teacher calls, {f['jev_calls']} Jev calls")
    for q, w in zip(f["questions"], f["weights"]):
        print(f"  {w:+.3f}  {q['instructions']}")
tin = [(u or {}).get("prompt_tokens", 0) or 0 for f in folds for u in f["teacher_usage"]]
print(f"\nteacher input tokens: total {sum(tin)}, median per call {int(np.median(tin)) if tin else 0}, max {max(tin, default=0)}")
print(f"Jev billed prompt tokens: {sum(f['jev_prompt_tokens'] for f in folds)}")
