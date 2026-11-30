"""Accuracy against coverage: does the returned confidence rank answers by how likely they are right?

Usage: coverage.py [task ...]    (default: all five)

For each benchmark, three programs answer the test set: Jev alone (dspy.Predict), Jev + ReAnchor (fitted on
train, as in experiments/reanchor/run.py) and the saved Side Questions program from the benchmark's user run.
Each program keeps only its most confident answers at each coverage level, and the script reports accuracy on
what it keeps. CIRCL counts an answer right when its level matches the label.
Results go to experiments/confidence/results/<task>.json.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "prompts"))
from one_call import TASKS  # also loads API keys

import dspy
import numpy as np
from dspy.teleprompt.reanchor.reanchor import ReAnchor
from sklearn.metrics import roc_auc_score

from loaders import load_circl, load_ghostbuster
from dspy_side_questions import SideQuestionsPredict

BENCHMARKS = {
    "opspam": (TASKS["opspam"], "opspam/results/user/program.json"),
    "ghostbuster": (load_ghostbuster, "ghostbuster/results/user/program.json"),
    "beemo_model": (TASKS["beemo_model"], "beemo/results/user/model_program.json"),
    "learned_hands_consumer": (TASKS["learned_hands_consumer"], "legalbench/results/user/learned_hands_consumer_program.json"),
    "circl": (load_circl, "circl/results/user/program.json"),
}
COVERAGE = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]


def curve(correct, confidence):
    """Accuracy on the most confident fraction of answers; ties keep their test order."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    right = np.asarray(correct, dtype=float)[order]
    return {str(c): float(right[: max(1, round(c * len(right)))].mean()) for c in COVERAGE}


def summarize(correct, confidence):
    correct, confidence = np.asarray(correct), np.asarray(confidence)
    both = len(set(correct.tolist())) > 1
    return {"accuracy": float(correct.mean()), "coverage": curve(correct, confidence),
            # How well confidence separates right answers from wrong ones; 0.5 is no better than chance.
            "auc": float(roc_auc_score(correct, confidence)) if both else None,
            # Area under the accuracy-coverage curve, averaged over every cut point.
            "aurc_accuracy": float(np.mean(np.cumsum(correct[np.argsort(-confidence, kind="stable")]) /
                                           np.arange(1, len(correct) + 1)))}


out_dir = os.path.join(HERE, "results")
os.makedirs(out_dir, exist_ok=True)
for task in sys.argv[1:] or list(BENCHMARKS):
    load, program_path = BENCHMARKS[task]
    sig, train, test = load()
    name = list(sig.output_fields)[0]
    jev = dspy.LM("typesafe:jev-latest")

    student = dspy.Predict(sig)
    student.set_lm(jev)
    if task == "circl":
        metric = lambda e, p, trace=None: 1 - ((p.severity.level - e.severity) / 3) ** 2
        right = lambda d, y: d.level == y
    else:
        metric = lambda e, p, trace=None, name=name: float(getattr(p, name).value == getattr(e, name))
        right = lambda d, y: d.value == y
    calibrated = ReAnchor(metric, num_threads=8).compile(student, trainset=train)
    side = SideQuestionsPredict(sig)
    side.load(os.path.join(EXP, program_path))
    side.set_lm(jev)

    ys = [getattr(e, name) for e in test]
    out = {"task": task, "test": len(test), "programs": {}}
    for label, program in (("jev", student), ("reanchor", calibrated), ("side_questions", side)):
        with ThreadPoolExecutor(8) as pool:
            decisions = [getattr(r, name) for r in pool.map(lambda e: program(**e.inputs()), test)]
        correct = [bool(right(d, y)) for d, y in zip(decisions, ys)]
        confidence = [float(d.confidence) for d in decisions]
        out["programs"][label] = {**summarize(correct, confidence), "correct": correct, "confidence": confidence}
        s = out["programs"][label]
        print(f"{task:<24} {label:<15} acc {s['accuracy']:.3f}  AUC {s['auc'] if s['auc'] is None else round(s['auc'], 3)}  "
              f"top 50% {s['coverage']['0.5']:.3f}  top 20% {s['coverage']['0.2']:.3f}", flush=True)
    json.dump(out, open(os.path.join(out_dir, f"{task}.json"), "w"), indent=1)
