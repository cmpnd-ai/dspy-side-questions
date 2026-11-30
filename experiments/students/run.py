"""Deceptive hotel reviews with other student models, through LunaRoute.

Usage: run.py <djev|clef-flash|pplx-decider|deepseek> [--fresh]

--fresh skips the DSPy disk cache and writes results to <student>-fresh.json.

Uses the opspam split (folds 1-2 test, 3-4 train, 5 val). Three programs are scored on the test set:
  student   the plain Predict on the student model
  transfer  the side questions saved from the jev-latest run, with a combiner refitted on the
            student's answers to the train set
  compile   one SideQuestions.compile on the student with default settings
Reflection uses openai/gpt-6.1-sol. Results go to experiments/students/results/<student>.json.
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

load_dotenv(os.path.join(ROOT, ".env"))  # API keys; variables already set take precedence

from dspy_side_questions import SideQuestions, SideQuestionsPredict
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import annotation
from dspy_side_questions.fitting import FieldFit
from dspy_side_questions.questions import Question, dump_questions

# The gateway rate-limits at the package default of 8 workers, and LiteLLM's default of 3 retries.
WORKERS = 4
RETRIES = 8
_prober_init = Prober.__init__


def _gateway_prober_init(self, backend, input_keys, workers=WORKERS):
    _prober_init(self, backend, input_keys, workers=workers)


Prober.__init__ = _gateway_prober_init  # the optimizer builds its Prober with the default worker count

GATEWAY = "https://gw.lunaroute.com/"
STUDENTS = {
    "djev": dict(model="typesafe:djev", api_base=GATEWAY),
    "clef-flash": dict(model="typesafe:clef-flash", api_base=GATEWAY),
    "pplx-decider": dict(model="typesafe:pplx-decider-v1.3", api_base=GATEWAY),
    "deepseek": dict(model="openai/deepseek-4.1-flash", api_base=GATEWAY + "v1", reasoning_effort="none"),
}
QUESTION = "Was this hotel review written by someone who did not actually stay at the hotel?"
CRITERIA = {"Deceptive": "Fabricated by someone who did not stay at the hotel.",
            "Truthful": "Written by a real guest about an actual stay."}


def accuracy(example, pred, trace=None):
    return float(pred.verdict.value == example.verdict)


def predict_all(program, examples, workers=WORKERS):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda e: program(**e.inputs()).verdict.value, examples))


def bootstrap_diff(a, b, y, n=2000, seed=0):
    """95% interval of accuracy(a) - accuracy(b)."""
    hit_a, hit_b = np.array(a) == np.array(y), np.array(b) == np.array(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    d = hit_a[idx].mean(1) - hit_b[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


name = sys.argv[1]
fresh = "--fresh" in sys.argv
cfg = STUDENTS[name]
lm = dspy.LM(**cfg, api_key=os.environ["LUNAROUTE_API_KEY"], cache=not fresh, num_retries=RETRIES)
teacher_lm = dspy.LM("openai/gpt-6.1-sol", cache=not fresh)

rows = list(csv.DictReader(open(os.path.join(ROOT, "experiments/data/opspam/reviews.csv"))))
ex = lambda r: dspy.Example(review=r["text"], verdict=r["label"]).with_inputs("review")
test = [ex(r) for r in rows if int(r["fold"]) <= 2]
train = [ex(r) for r in rows if int(r["fold"]) in (3, 4)]
val = [ex(r) for r in rows if int(r["fold"]) == 5]

core = Question("verdict", QUESTION, "choice", CRITERIA)
Review = dspy.Signature({"review": (str, dspy.InputField(desc="A review of a Chicago hotel.")),
                         "verdict": (annotation(core), dspy.OutputField(desc=QUESTION))},
                        "Decide whether an online hotel review is a genuine guest review or a fake one.")
student = dspy.Predict(Review)
student.set_lm(lm)

# Transfer: the jev-latest questions, refitted on this student's train answers.
t0 = time.time()
saved = SideQuestionsPredict(Review)
saved.load(os.path.join(ROOT, "experiments/opspam/results/user/program.json"))
labels = list(CRITERIA)
gold = lambda examples: np.array([[float(e.verdict == label) for label in labels] for e in examples])
fit = FieldFit(Prober(DSPyDecisionBackend(Review, lm), ["review"]), core, gold, train, C=None)
transfer = SideQuestionsPredict(Review, saved.questions, fit.combiner(dump_questions(saved.questions)))
transfer.ask.lm = lm
transfer_seconds = round(time.time() - t0)

# Compile: one SideQuestions run on this student.
t0 = time.time()
optimizer = SideQuestions(accuracy, reflection_lm=teacher_lm, display_progress_bar=False)
compiled = optimizer.compile(student, trainset=train, valset=val)
compile_seconds = round(time.time() - t0)

y = [e.verdict for e in test]
preds = {label: predict_all(prog, test)
         for label, prog in (("student", student), ("transfer", transfer), ("compile", compiled))}
acc = {label: float(np.mean(np.array(p) == np.array(y))) for label, p in preds.items()}

print(f"{name}: train {len(train)}, val {len(val)}, test {len(test)}; "
      f"transfer fit {transfer_seconds}s, compile {compile_seconds}s, {len(teacher_lm.history)} teacher calls")
print(f"  compile returned {type(compiled).__name__}; check: {optimizer.report['check']}")
for label in preds:
    line = f"  {label:<9} test accuracy {acc[label]:.3f}"
    if label != "student":
        lo, hi = bootstrap_diff(preds[label], preds["student"], y)
        line += f"  vs student {acc[label] - acc['student']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(line)

out = os.path.join(ROOT, "experiments/students/results")
os.makedirs(out, exist_ok=True)
json.dump({"student": name, "model": cfg["model"], "accuracy": acc, "report": optimizer.report,
           "returned": type(compiled).__name__, "compile_seconds": compile_seconds,
           "transfer_weights": transfer.combiner.side_weights(),
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "test": [{"y": t, **{k: preds[k][i] for k in preds}} for i, t in enumerate(y)]},
          open(f"{out}/{name}{'-fresh' if fresh else ''}.json", "w"), indent=1, default=str)
