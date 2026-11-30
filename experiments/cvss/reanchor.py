"""ReAnchor on each CVSS metric's student, with the split and students of run_user.py.

Usage: reanchor.py [metric ...]    (default: all eight)
ReAnchor fits the student's Choice weights on the 400 train items with accuracy as the metric. The plain
student, the ReAnchored student and the side-question program saved by run_user.py are scored on the test set.
Results go to experiments/cvss/results/reanchor/<metric>.json.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from probe import CVSS_QUESTIONS  # also loads API keys

import dspy
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from dspy.teleprompt.reanchor.reanchor import ReAnchor
from dspy_side_questions import SideQuestionsPredict
from dspy_side_questions.decisions import annotation

QUESTIONS = {q.name: q for q in CVSS_QUESTIONS}
INSTRUCTIONS = "Rate the CVSS v3.1 base metrics of a software vulnerability from its description."
rows = pd.read_csv(os.path.join(EXP, "data/cvss/vectors.csv"))
out_dir = os.path.join(HERE, "results/reanchor")
os.makedirs(out_dir, exist_ok=True)

for name in sys.argv[1:] or list(QUESTIONS):
    q = QUESTIONS[name]
    ex = lambda r: dspy.Example(description=r.description, **{name: getattr(r, name)}).with_inputs("description")
    train = [ex(r) for r in rows.itertuples() if r.part == "train"]
    test = [ex(r) for r in rows.itertuples() if r.part == "test"]
    sig = dspy.Signature({"description": (str, dspy.InputField()),
                          name: (annotation(q), dspy.OutputField(desc=q.instructions))}, INSTRUCTIONS)
    jev = dspy.LM("typesafe:jev-latest")
    student = dspy.Predict(sig)
    student.set_lm(jev)

    def accuracy(example, pred, trace=None, name=name):
        return float(getattr(pred, name).value == getattr(example, name))

    reanchor = ReAnchor(accuracy, num_threads=8)
    calibrated = reanchor.compile(student, trainset=train)
    arms = {"plain": student, "reanchor": calibrated}
    path = os.path.join(HERE, f"results/user/{name}_program.json")
    if os.path.exists(path):
        program = SideQuestionsPredict(sig)
        program.load(path)
        program.ask.lm = jev
        arms["side_questions"] = program
    else:  # compile returned the refitted core; run_user.py saved no program
        arms["side_questions"] = None

    y = np.array([getattr(e, name) for e in test])
    scores = {}
    with ThreadPoolExecutor(8) as pool:
        for label, prog in arms.items():
            if prog is None:
                continue
            p = np.array([getattr(r, name).value for r in pool.map(lambda e: prog(**e.inputs()), test)])
            scores[label] = {"accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro"))}
    print(f"{name}: " + "  ".join(f"{k} acc {v['accuracy']:.3f} F1 {v['macro_f1']:.3f}" for k, v in scores.items()), flush=True)
    json.dump({"metric": name, "scores": scores, "report": reanchor.report},
              open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1, default=str)
