"""Deceptive Opinion Spam, benchmarked the way a user would run the optimizer.

The corpus folds group reviews by hotel. Folds 1-2 are the test set, folds 3-4 the train set and
fold 5 the val set, so no hotel appears in two splits. One call to SideQuestions.compile with default
settings and accuracy as the metric. The student and the returned program are then scored on the
test set. Results go to experiments/opspam/results/user/.
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import dspy
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import balanced_accuracy_score

load_dotenv(os.path.join(ROOT, ".env"))  # API keys; variables already set take precedence

from dspy_side_questions import SideQuestions, SideQuestionsPredict
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question

QUESTION = "Was this hotel review written by someone who did not actually stay at the hotel?"
CRITERIA = {"Deceptive": "Fabricated by someone who did not stay at the hotel.",
            "Truthful": "Written by a real guest about an actual stay."}


def accuracy(example, pred, trace=None):
    return float(pred.verdict.value == example.verdict)


rows = list(csv.DictReader(open(os.path.join(ROOT, "experiments/data/opspam/reviews.csv"))))
ex = lambda r: dspy.Example(review=r["text"], verdict=r["label"], polarity=r["polarity"]).with_inputs("review")
test = [ex(r) for r in rows if int(r["fold"]) <= 2]
train = [ex(r) for r in rows if int(r["fold"]) in (3, 4)]
val = [ex(r) for r in rows if int(r["fold"]) == 5]

core = Question("verdict", QUESTION, "choice", CRITERIA)
Review = dspy.Signature({"review": (str, dspy.InputField(desc="A review of a Chicago hotel.")),
                         "verdict": (annotation(core), dspy.OutputField(desc=QUESTION))},
                        "Decide whether an online hotel review is a genuine guest review or a fake one.")
student = dspy.Predict(Review)
student.set_lm(dspy.LM("typesafe:jev-latest"))
teacher_lm = dspy.LM("openai/gpt-6.1-sol")

t0 = time.time()
optimizer = SideQuestions(accuracy, reflection_lm=teacher_lm, display_progress_bar=False)
program = optimizer.compile(student, trainset=train, valset=val)
seconds = round(time.time() - t0)

with ThreadPoolExecutor(8) as pool:
    preds = {name: list(pool.map(lambda e: prog(**e.inputs()).verdict.value, test))
             for name, prog in (("student", student), ("program", program))}
y = [e.verdict for e in test]
acc = {n: np.mean([a == b for a, b in zip(p, y)]) for n, p in preds.items()}
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    diffs.append(np.mean([preds["program"][j] == y[j] for j in i]) - np.mean([preds["student"][j] == y[j] for j in i]))

print(f"train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s; {len(teacher_lm.history)} teacher calls")
print(f"returned: {type(program).__name__}; check: {optimizer.report['check']}")
for name, p in preds.items():
    by_pol = {pol: np.mean([p[i] == y[i] for i, e in enumerate(test) if e.polarity == pol])
              for pol in ("positive", "negative")}
    print(f"  {name:<8} test accuracy {acc[name]:.3f}  balanced {balanced_accuracy_score(y, p):.3f}  "
          f"positive {by_pol['positive']:.3f}  negative {by_pol['negative']:.3f}")
print(f"  program - student: {acc['program'] - acc['student']:+.3f} "
      f"[{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
for q, w in zip(optimizer.report["questions"], next(iter(optimizer.report["weights"].values()), [])):
    print(f"  {w:.3f}  {q['instructions']}")

out = os.path.join(ROOT, "experiments/opspam/results/user")
os.makedirs(out, exist_ok=True)
json.dump({"report": optimizer.report, "returned": type(program).__name__, "seconds": seconds,
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "test": [{"y": a, "student": s, "program": p} for a, s, p in zip(y, preds["student"], preds["program"])]},
          open(f"{out}/result.json", "w"), indent=1, default=str)
if isinstance(program, SideQuestionsPredict):
    program.save(f"{out}/program.json")

# Cost and latency of one Jev call, student against returned program.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev_cost import measure, report
cost = measure(student, program, test)
report(cost)
json.dump(cost, open(f"{out}/cost.json", "w"), indent=1)
