"""Small live checks of SideQuestions on students with several decision fields.

Usage: smoke.py <cvss|reviews|hate>
  cvss     eight Choice fields (CVSS v3.1 base metrics)
  reviews  a Choice field and a Noul field (deceptive hotel reviews and their polarity)
  hate     three Score fields (Measuring Hate Speech survey items)

Each run takes a small slice of the benchmark (120 train, 80 val, 120 test), compiles once with two
proposals, scores the student and the returned program on the test slice, and checks that a saved and
reloaded program gives the same answers. The metric is the mean over fields of a per-field score:
1 if correct for Choice and Noul, 1 - level error / (levels - 1) for Score.
Results go to experiments/multi_output/results/<case>.json.
"""

import csv
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, EXP)
from probe import CVSS_QUESTIONS, HATE_QUESTIONS  # also loads API keys

import dspy
import numpy as np
import pandas as pd

from dspy_side_questions import SideQuestions, SideQuestionsPredict
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question

N_TRAIN, N_VAL, N_TEST = 120, 80, 120


def thin(rows, n):
    return rows[:: max(1, len(rows) // n)][:n]


def cvss():
    d = pd.read_csv(f"{EXP}/data/cvss/vectors.csv")
    cores = list(CVSS_QUESTIONS)
    ex = lambda r: dspy.Example(description=r.description, **{q.name: getattr(r, q.name) for q in cores}).with_inputs("description")
    parts = {p: [ex(r) for r in d.itertuples() if r.part == p] for p in ("train", "val", "test")}
    inputs = {"description": (str, dspy.InputField())}
    return cores, inputs, "Rate the CVSS v3.1 base metrics of a software vulnerability from its description.", parts


def reviews():
    verdict = Question("verdict", "Was this hotel review written by someone who did not actually stay at the hotel?", "choice",
                       {"Deceptive": "Fabricated by someone who did not stay at the hotel.",
                        "Truthful": "Written by a real guest about an actual stay."})
    positive = Question("positive", "Is the review positive about the hotel overall?", "noul", None)
    rows = list(csv.DictReader(open(f"{EXP}/data/opspam/reviews.csv")))
    ex = lambda r: dspy.Example(review=r["text"], verdict=r["label"], positive=r["polarity"] == "positive").with_inputs("review")
    parts = {"test": [ex(r) for r in rows if int(r["fold"]) <= 2], "train": [ex(r) for r in rows if int(r["fold"]) in (3, 4)],
             "val": [ex(r) for r in rows if int(r["fold"]) == 5]}
    inputs = {"review": (str, dspy.InputField(desc="A review of a Chicago hotel."))}
    return [verdict, positive], inputs, "Decide whether an online hotel review is a genuine guest review or a fake one.", parts


def hate():
    d = pd.read_csv(f"{EXP}/data/hatespeech/sample.csv")
    cores = [q for q in HATE_QUESTIONS if q.name in ("hatespeech", "insult", "violence")]
    ex = lambda r: dspy.Example(text=r.text, **{q.name: int(getattr(r, q.name)) for q in cores}).with_inputs("text")
    parts = {p: [ex(r) for r in d.itertuples() if r.part == p] for p in ("train", "val", "test")}
    inputs = {"text": (str, dspy.InputField())}
    return cores, inputs, "Rate how a social media comment treats the identity group(s) it targets.", parts


def field_score(core, example, pred):
    decision = getattr(pred, core.name)
    if core.kind == "score":
        return 1 - abs(decision.level - int(getattr(example, core.name))) / (core.size - 1)
    return float(decision.value == getattr(example, core.name))


case = sys.argv[1]
cores, inputs, instructions, parts = {"cvss": cvss, "reviews": reviews, "hate": hate}[case]()
train, val, test = thin(parts["train"], N_TRAIN), thin(parts["val"], N_VAL), thin(parts["test"], N_TEST)
sig = dspy.Signature({**inputs, **{q.name: (annotation(q), dspy.OutputField(desc=q.instructions)) for q in cores}},
                     instructions)
lm = dspy.LM("typesafe:jev-latest")
student = dspy.Predict(sig)
student.set_lm(lm)


def metric(example, pred, trace=None):
    return float(np.mean([field_score(q, example, pred) for q in cores]))


teacher_lm = dspy.LM("openai/gpt-6.1-sol")
t0 = time.time()
optimizer = SideQuestions(metric, reflection_lm=teacher_lm, max_proposals=2, display_progress_bar=False)
program = optimizer.compile(student, trainset=train, valset=val)
seconds = round(time.time() - t0)

with ThreadPoolExecutor(8) as pool:
    preds = {name: list(pool.map(lambda e: prog(**e.inputs()), test)) for name, prog in (("student", student), ("program", program))}
per_field = {name: {q.name: float(np.mean([field_score(q, e, p) for e, p in zip(test, ps)])) for q in cores}
             for name, ps in preds.items()}
overall = {name: float(np.mean([metric(e, p) for e, p in zip(test, ps)])) for name, ps in preds.items()}

round_trip = None
if isinstance(program, SideQuestionsPredict):
    path = os.path.join(tempfile.mkdtemp(), "program.json")
    program.save(path)
    loaded = SideQuestionsPredict(sig)
    loaded.load(path)
    loaded.ask.lm = lm
    same = [all(getattr(loaded(**e.inputs()), q.name) == getattr(p, q.name) for q in cores) for e, p in zip(test[:5], preds["program"])]
    round_trip = sum(same)

r = optimizer.report
print(f"{case}: {len(cores)} fields, train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s, "
      f"{len(teacher_lm.history)} teacher calls, {r['decision_calls']} decision calls")
print(f"  returned {type(program).__name__}; chosen {r['chosen']}")
print(f"  check {r['check']}")
print(f"  test overall: student {overall['student']:.3f} -> program {overall['program']:.3f}")
for q in cores:
    print(f"    {q.name:<22} {per_field['student'][q.name]:.3f} -> {per_field['program'][q.name]:.3f}  ({r['chosen'][q.name]})")
print(f"  {len(r['questions'])} side questions kept; save/load identical on {round_trip} of 5" if round_trip is not None else "")

out = os.path.join(HERE, "results")
os.makedirs(out, exist_ok=True)
json.dump({"case": case, "report": r, "seconds": seconds, "overall": overall, "per_field": per_field,
           "round_trip_same": round_trip, "teacher_usage": [h.get("usage") for h in teacher_lm.history]},
          open(f"{out}/{case}.json", "w"), indent=1, default=str)
