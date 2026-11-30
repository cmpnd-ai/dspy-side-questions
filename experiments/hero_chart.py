"""Draws the README chart: deceptive hotel reviews on Jev, Jev with side questions, and GPT-6-luna.

Usage: uv run --with matplotlib experiments/hero_chart.py
Writes assets/hotel-reviews.png and assets/hotel-reviews-{light,dark}.svg. Text is drawn as paths,
so the SVGs need no fonts. Accuracy is on the 640 test reviews; latency is the median of 40 calls
made one at a time; cost is per 1,000 reviews.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import MONO, MONO_MEDIUM, ROOT, SANS, SANS_MEDIUM, canvas, plt, save, write_all

QUESTION = "Was this hotel review written by someone who did not actually stay at the hotel?"


def load():
    cost = json.load(open(os.path.join(ROOT, "experiments/opspam/results/user/cost.json")))
    test = json.load(open(os.path.join(ROOT, "experiments/opspam/results/user/result.json")))["test"]
    accuracy = lambda key: sum(row[key] == row["y"] for row in test) / len(test)
    luna = json.load(open(os.path.join(ROOT, "experiments/students/results/gpt-6-luna.json")))
    return [
        ("Jev", "base", accuracy("student"), cost["student"]["median_seconds"], cost["student"]["cost_usd"]),
        ("GPT-6-Luna", "other", luna["accuracy"], luna["latency"]["median_seconds"],
         luna["usage"]["cost_usd_per_call"]),
        ("Jev + SideQuestions", "ours", accuracy("program"), cost["program"]["median_seconds"], cost["program"]["cost_usd"]),
    ]


def draw(rows, theme, path):
    W, H = 12.0, 3.35
    left, label_w = 0.42, 2.6
    fig, ax, t = canvas(theme, W, H, side=left - 0.02)
    x0 = left + label_w            # bar origin
    scale = 5.1                    # inches for 100%
    acc_x, lat_x, cost_x = 9.05, 10.35, 11.58
    row_h, bar_h = 0.315, 0.205
    top = 1.28

    ax.text(left, 0.42, "Deceptive Hotel Reviews", fontproperties=SANS_MEDIUM, fontsize=14.5, color=t["ink"],
            va="center")
    ax.text(left, 0.72, f"“{QUESTION}”", fontproperties=SANS, fontsize=12.5, color=t["label"], va="center")
    for x, h in ((acc_x, "accuracy"), (lat_x, "latency"), (cost_x, "cost")):
        ax.text(x, top - 0.18, h, fontproperties=MONO, fontsize=10.5, color=t["muted"], ha="right", va="bottom")
    ax.plot([left, cost_x], [top - 0.08, top - 0.08], color=t["rule"], lw=1.2)

    for i, (name, color, acc, sec, usd) in enumerate(rows):
        y = top + row_h * (i + 0.5)
        ax.text(left, y, name, fontproperties=SANS, fontsize=12.5, color=t["label"], va="center")
        ax.add_patch(plt.Rectangle((x0, y - bar_h / 2), acc * scale, bar_h, color=t[color], lw=0))
        ax.text(acc_x, y, f"{acc:.1%}", fontproperties=MONO_MEDIUM, fontsize=12.5, color=t["ink"], ha="right", va="center")
        ax.text(lat_x, y, f"{sec:.2f} s", fontproperties=MONO, fontsize=12.5, color=t["muted"], ha="right", va="center")
        ax.text(cost_x, y, f"${usd * 1000:.3f}", fontproperties=MONO, fontsize=12.5, color=t["muted"], ha="right",
                va="center")
        ax.plot([left, cost_x], [top + row_h * (i + 1), top + row_h * (i + 1)], color=t["rule"], lw=1.2)

    bottom = top + row_h * len(rows)
    ax.plot([x0, x0], [top - 0.08, bottom + 0.08], color=t["axis"], lw=1.4)
    for p in (0, 20, 40, 60, 80, 100):
        ax.text(x0 + p / 100 * scale, bottom + 0.25, f"{p}%", fontproperties=MONO, fontsize=10.5, color=t["muted"],
                ha="center", va="center")

    ax.text(left, H - 0.52, "640 held-out reviews from Ott et al. (2011, 2013), median latency of 40 sequential calls, "
            "cost per 1,000 reviews", fontproperties=MONO, fontsize=10, color=t["muted"], va="center")
    save(fig, path)


rows = load()
write_all(lambda theme, path: draw(rows, theme, path), "hotel-reviews")
