"""Summarize SummEval runs through SideQuestions.compile: student versus returned program on the test folds.

Intervals resample source articles, since an article's 16 summaries are not independent.
"""

import glob
import json
import os

import numpy as np
from scipy.stats import kendalltau, spearmanr

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
folds = [json.load(open(p)) for p in sorted(glob.glob(f"{S}/summeval/results/compile/fold[0-9].json"))]
rows = [r for f in folds for r in f["rows"]]
docs = sorted({r["doc_id"] for r in rows})
by_doc = {d: [r for r in rows if r["doc_id"] == d] for d in docs}


def stats(rs):
    y = [r["y"] for r in rs]
    return {c: (spearmanr([r[c] for r in rs], y).statistic, kendalltau([r[c] for r in rs], y).statistic,
                float(np.mean([abs(r[c] - r["y"]) for r in rs]))) for c in ("student", "program")}


point = stats(rows)
rng = np.random.default_rng(0)
boot = [stats([r for d in rng.choice(docs, len(docs)) for r in by_doc[d]]) for _ in range(1000)]
print(f"{len(rows)} test summaries from {len(docs)} articles, {len(folds)} folds")
for c in ("student", "program"):
    lo, hi = np.percentile([b[c][0] for b in boot], [2.5, 97.5])
    print(f"  {c:<8} spearman {point[c][0]:.3f} [{lo:.3f}, {hi:.3f}]  kendall {point[c][1]:.3f}  mae {point[c][2]:.3f}")
d = np.array([b["program"][0] - b["student"][0] for b in boot])
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"  program - student spearman: {point['program'][0] - point['student'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
for f in folds:
    c = f["report"]["check"]
    print(f"\nfold {f['fold']}: returned {f['returned']}; check on {c['examples']} summaries: student {c['student']:.3f}, "
          f"refit core {c['refit_core_only']:.3f}, side questions "
          f"{'none kept' if c['side_questions'] is None else format(c['side_questions'], '.3f')}; "
          f"{f['teacher_calls']} teacher calls")
    for q, w in zip(f["report"]["questions"], f["report"]["weights"]):
        print(f"  {w:+.3f}  {q['instructions']}")
