"""Draws the README chart of the several-output runs on Jev.

Usage: .venv/bin/python experiments/multi_output_chart.py
Writes assets/several-outputs.png and assets/several-outputs-{light,dark}.svg from
experiments/multi_output/results/. The score is the mean over outputs of each output's score.
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import ROOT, grouped, write_all

CASES = [("Deceptive hotel reviews and polarity", "reviews", "1 Choice, 1 Noul"),
         ("CVSS v3.1 base metrics", "cvss", "8 Choice"),
         ("Measuring Hate Speech items", "hate", "3 Score")]
NAMES = {"side_questions": "side questions", "reanchor_only": "reanchoring", "student": "the student's answer"}


def load():
    groups = []
    for title, case, outputs in CASES:
        d = json.load(open(os.path.join(ROOT, f"experiments/multi_output/results/{case}.json")))
        chosen = Counter(d["report"]["chosen"].values())
        kept = ", ".join(f"{NAMES[k]} on {n}" for k, n in sorted(chosen.items(), key=lambda kv: kv[0] != "side_questions"))
        groups.append((title, f"{outputs} outputs: {kept}", "score", [
            ("Jev", "base", d["overall"]["student"], {}),
            ("Jev + SideQuestions", "ours", d["overall"]["program"], {})]))
    return groups


FOOTNOTE = ("Mean per-output score on held-out test sets: 1 if correct for Choice and Noul,",
            "1 minus the level error over the scale's length for Score.")
groups = load()
write_all(lambda theme, path: grouped(groups, "Several outputs on Jev", [], FOOTNOTE, theme, path),
          "several-outputs")
