"""Draws the README benchmark chart: Jev, Jev + ReAnchor and Jev + SideQuestions on each benchmark.

Usage: uv run --no-project --with matplotlib --with scikit-learn --with fonttools python experiments/benchmark_chart.py
Writes assets/benchmarks.png and assets/benchmarks-{light,dark}.svg. Jev and SideQuestions scores come
from each benchmark's test predictions in results/user/, ReAnchor scores from experiments/reanchor/results/.
Latency is the median of 40 calls made one at a time, from each benchmark's cost measurement. ReAnchor
only changes how the program reads Jev's probabilities, so its requests, latency and cost are Jev's.
"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import ROOT, grouped, write_all

accuracy = lambda rows, key: float(np.mean([r[key] == r["y"] for r in rows]))
qwk = lambda rows, key: float(cohen_kappa_score([r["y"] for r in rows], [r[key] for r in rows], weights="quadratic"))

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
        groups.append((title, None, metric, [
            ("Jev", "base", jev, columns(cost["student"])),
            ("Jev + ReAnchor", "other", reanchor["reanchor"], columns(cost["student"])),
            ("Jev + SideQuestions", "ours", score(rows, "program"), columns(cost["program"])),
        ]))
    return groups


def columns(cost):
    return {"questions": str(cost["questions"]), "latency": f"{cost['median_seconds']:.2f} s",
            "cost": f"${cost['cost_usd'] * 1000:.3f}"}


FOOTNOTE = ("Scores on held-out test sets. Questions per call, median latency of 40 sequential calls,",
            "cost per 1,000 calls. ReAnchor sends the same request as Jev.")
groups = load()
write_all(lambda theme, path: grouped(groups, "Benchmarks on Jev", ["questions", "latency", "cost"], FOOTNOTE,
                                      theme, path), "benchmarks")
