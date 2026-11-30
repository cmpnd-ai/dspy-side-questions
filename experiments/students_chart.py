"""Draws the README chart of the hotel-review benchmark on four decision models.

Usage: .venv/bin/python experiments/students_chart.py
Writes assets/decision-models.png and assets/decision-models-{light,dark}.svg. Each model's student and
compiled accuracies come from experiments/students/results/, and Jev's from experiments/opspam/results/user/.
"Jev's questions" reuses the side questions found on Jev, with the combiner refitted to the model's answers.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_style import ROOT, grouped, write_all

STUDENTS = [("clef-flash", "clef-flash"), ("djev", "djev"), ("pplx-decider-v1.3", "pplx-decider")]


def load():
    test = json.load(open(os.path.join(ROOT, "experiments/opspam/results/user/result.json")))["test"]
    acc = lambda key: sum(r[key] == r["y"] for r in test) / len(test)
    groups = [("jev-latest", None, "accuracy", [("Student", "base", acc("student"), {}),
                                                ("Student + SideQuestions", "ours", acc("program"), {})])]
    for title, name in STUDENTS:
        a = json.load(open(os.path.join(ROOT, f"experiments/students/results/{name}.json")))["accuracy"]
        groups.append((title, None, "accuracy", [("Student", "base", a["student"], {}),
                                                 ("Student + Jev's questions", "other", a["transfer"], {}),
                                                 ("Student + SideQuestions", "ours", a["compile"], {})]))
    return groups


FOOTNOTE = ("Accuracy on 640 held-out hotel reviews. Jev's questions: the side questions found on Jev,",
            "with the combiner refitted to each model's answers.")
groups = load()
write_all(lambda theme, path: grouped(groups, "Deceptive hotel reviews, by decision model", [], FOOTNOTE, theme,
                                      path), "decision-models")
