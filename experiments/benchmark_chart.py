"""Draws the README benchmark chart: Jev, Jev + ReAnchor and Jev + SideQuestions on each benchmark.

Usage: uv run --no-project --with matplotlib --with scipy --with scikit-learn python experiments/benchmark_chart.py
Writes assets/benchmarks.png and assets/benchmarks-{light,dark}.svg. Jev and SideQuestions scores come
from each benchmark's test predictions in results/user/, ReAnchor scores from experiments/reanchor/results/.
Latency is the median of 40 calls made one at a time, from each benchmark's cost measurement. ReAnchor
only changes how the program reads Jev's probabilities, so its requests, latency and cost are Jev's.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import MONO, MONO_MEDIUM, ROOT, SANS, SANS_MEDIUM, canvas, plt, save, write_all

accuracy = lambda rows, key: float(np.mean([r[key] == r["y"] for r in rows]))
qwk = lambda rows, key: float(cohen_kappa_score([r["y"] for r in rows], [r[key] for r in rows], weights="quadratic"))
spearman = lambda rows, key: float(spearmanr([r[key] for r in rows], [r["y"] for r in rows]).statistic)

# (title, metric name, score function, result file, test-rows key, cost file, ReAnchor task)
BENCHMARKS = [
    ("Deceptive hotel reviews", "accuracy", accuracy, "opspam/results/user/result.json", "test",
     "opspam/results/user/cost.json", "opspam"),
    ("Beemo, raw model output", "accuracy", accuracy, "beemo/results/user/model.json", "test",
     "beemo/results/user/model_cost.json", "beemo_model"),
    ("Beemo, expert-edited output", "accuracy", accuracy, "beemo/results/user/expert_edited.json", "test",
     "beemo/results/user/expert_edited_cost.json", "beemo_expert_edited"),
    ("Ghostbuster essays", "accuracy", accuracy, "ghostbuster/results/user/result.json", "test",
     "ghostbuster/results/user/cost.json", "ghostbuster"),
    ("LegalBench learned_hands_consumer", "accuracy", accuracy, "legalbench/results/user/learned_hands_consumer.json",
     "test", "legalbench/results/user/learned_hands_consumer_cost.json", "learned_hands_consumer"),
    ("CIRCL vulnerability severity", "QWK", qwk, "circl/results/user/result.json", "test",
     "circl/results/user/cost.json", "circl"),
    ("SummEval consistency", "Spearman", spearman, "summeval/results/user/result.json", "rows",
     "summeval/results/user/cost.json", "summeval"),
]


def load():
    exp = os.path.join(ROOT, "experiments")
    groups = []
    for title, metric, score, result, key, cost_file, task in BENCHMARKS:
        rows = json.load(open(os.path.join(exp, result)))[key]
        cost = json.load(open(os.path.join(exp, cost_file)))
        reanchor = json.load(open(os.path.join(exp, "reanchor/results", f"{task}.json")))["scores"]
        jev = score(rows, "student")
        assert abs(jev - reanchor["student"]) < 1e-9, f"{task}: ReAnchor was scored on a different Jev baseline"
        groups.append((title, metric, [
            ("Jev", "base", jev, cost["student"]),
            ("Jev + ReAnchor", "other", reanchor["reanchor"], cost["student"]),
            ("Jev + SideQuestions", "ours", score(rows, "program"), cost["program"]),
        ]))
    return groups


def draw(groups, theme, path):
    left, x0, scale = 0.42, 3.3, 3.7          # label column, bar origin, inches for a score of 1
    val_x, gain_x, q_x, lat_x, cost_x = 7.85, 8.7, 9.85, 10.72, 11.58
    head_h, row_h, bar_h, gap = 0.42, 0.315, 0.205, 0.3
    top = 0.7
    W = 12.0
    H = top + len(groups) * (head_h + 3 * row_h + gap) + 0.75
    fig, ax, t = canvas(theme, W, H)

    ax.text(left, 0.42, "Benchmarks on Jev", fontproperties=SANS_MEDIUM, fontsize=14.5, color=t["ink"], va="center")
    y = top
    for title, metric, arms in groups:
        ax.text(left, y + head_h * 0.55, title, fontproperties=SANS_MEDIUM, fontsize=12.5, color=t["ink"], va="center")
        for x, h in ((val_x, metric), (gain_x, "gain"), (q_x, "questions"), (lat_x, "latency"), (cost_x, "cost")):
            ax.text(x, y + head_h * 0.6, h, fontproperties=MONO, fontsize=10, color=t["muted"], ha="right", va="center")
        y += head_h
        ax.plot([left, cost_x], [y, y], color=t["rule"], lw=1.2)
        group_top = y
        base = arms[0][2]
        for name, color, value, cost in arms:
            mid = y + row_h / 2
            ax.text(left, mid, name, fontproperties=SANS, fontsize=12, color=t["label"], va="center")
            ax.add_patch(plt.Rectangle((x0, mid - bar_h / 2), max(value, 0) * scale, bar_h, color=t[color], lw=0))
            ax.text(val_x, mid, f"{value:.3f}", fontproperties=MONO_MEDIUM, fontsize=12, color=t["ink"],
                    ha="right", va="center")
            if name != "Jev":
                ax.text(gain_x, mid, f"{value - base:+.3f}", fontproperties=MONO, fontsize=12, color=t["muted"],
                        ha="right", va="center")
            ax.text(q_x, mid, f"{cost['questions']}", fontproperties=MONO, fontsize=12, color=t["muted"],
                    ha="right", va="center")
            ax.text(lat_x, mid, f"{cost['median_seconds']:.2f} s", fontproperties=MONO, fontsize=12,
                    color=t["muted"], ha="right", va="center")
            ax.text(cost_x, mid, f"${cost['cost_usd'] * 1000:.3f}", fontproperties=MONO, fontsize=12,
                    color=t["muted"], ha="right", va="center")
            y += row_h
            ax.plot([left, cost_x], [y, y], color=t["rule"], lw=1.2)
        ax.plot([x0, x0], [group_top, y], color=t["axis"], lw=1.4)
        y += gap

    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        ax.text(x0 + v * scale, y - gap + 0.22, f"{v:.1f}", fontproperties=MONO, fontsize=10, color=t["muted"],
                ha="center", va="center")
    for i, line in enumerate(("Scores on held-out test sets. Questions per call, median latency of 40 sequential calls,",
                              "cost per 1,000 calls. ReAnchor sends the same request as Jev.")):
        ax.text(left, H - 0.42 + i * 0.2, line, fontproperties=MONO, fontsize=10, color=t["muted"], va="center")
    save(fig, path)


groups = load()
write_all(lambda theme, path: draw(groups, theme, path), "benchmarks")
