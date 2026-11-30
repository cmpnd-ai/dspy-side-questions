"""Draws the README's opening chart: the three largest gains on Jev, each against GPT-6-Luna.

Usage: .venv/bin/python experiments/hero_chart.py
Writes assets/hero.png and assets/hero-{light,dark}.svg. Jev and SideQuestions accuracies come from each
benchmark's test predictions in results/user/, GPT-6-Luna's from its run of the same test set. Latency is
the median of 40 calls made one at a time; cost is per 1,000 calls.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import ROOT, grouped, write_all

# (title, question, result file, cost file, GPT-6-Luna file)
BENCHMARKS = [
    ("Deceptive hotel reviews", "Was this hotel review written by someone who did not actually stay at the hotel?",
     "opspam/results/user/result.json", "opspam/results/user/cost.json", "students/results/gpt-6-luna.json"),
    ("Beemo, raw model output", "Was this response written by an AI language model rather than a person?",
     "beemo/results/user/model.json", "beemo/results/user/model_cost.json", "beemo/results/user/gpt-6-luna_model.json"),
    ("Ghostbuster essays", "Was this essay written by an AI language model rather than a student?",
     "ghostbuster/results/user/result.json", "ghostbuster/results/user/cost.json",
     "ghostbuster/results/user/gpt-6-luna.json"),
]


def columns(seconds, usd):
    return {"latency": f"{seconds:.2f} s", "cost": f"${usd * 1000:.3f}"}


def load():
    exp = os.path.join(ROOT, "experiments")
    groups = []
    for title, question, result, cost_file, luna_file in BENCHMARKS:
        test = json.load(open(os.path.join(exp, result)))["test"]
        cost = json.load(open(os.path.join(exp, cost_file)))
        luna = json.load(open(os.path.join(exp, luna_file)))
        acc = lambda key: sum(r[key] == r["y"] for r in test) / len(test)
        assert luna["test"] == len(test), f"{title}: GPT-6-Luna ran on a different test set"
        groups.append((title, f"“{question}”", "accuracy", [
            ("Jev", "base", acc("student"), columns(cost["student"]["median_seconds"], cost["student"]["cost_usd"])),
            ("GPT-6-Luna", "other", luna["accuracy"],
             columns(luna["latency"]["median_seconds"], luna["usage"]["cost_usd_per_call"])),
            ("Jev + SideQuestions", "ours", acc("program"),
             columns(cost["program"]["median_seconds"], cost["program"]["cost_usd"])),
        ]))
    return groups


FOOTNOTE = ("Accuracy on held-out test sets. Median latency of 40 sequential calls, cost per 1,000 calls.",)
groups = load()
write_all(lambda theme, path: grouped(groups, "SideQuestions on Jev", ["latency", "cost"], FOOTNOTE, theme, path,
                                      percent=True), "hero")
