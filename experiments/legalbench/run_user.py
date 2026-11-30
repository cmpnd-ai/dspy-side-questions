"""One LegalBench subtask, benchmarked the way a user would run the optimizer.

Usage: run_user.py <task>
One stratified split: a third of the rows are the test set, and the rest split 2:1 into train and val.
One call to SideQuestions.compile with default settings and accuracy as the metric. The student and
the returned program are then scored on the test set. Results go to experiments/legalbench/results/user/.
"""

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as LB  # task configs, data loading and API keys

import dspy
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from dspy_side_questions import SideQuestions, SideQuestionsPredict
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question


def accuracy(example, pred, trace=None):
    return float(pred.answer.value == example.answer)


def stratified_parts(rows, k, seed):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: rows[i]["answer"])
    part = [0] * len(rows)
    for pos, i in enumerate(order):
        part[i] = pos % k
    return part


task = sys.argv[1]
cfg = LB.TASKS[task]
rows = LB.load(task)
part = stratified_parts(rows, 9, f"{task}-user")  # parts 0-2 test, 3-6 train, 7-8 val
ex = lambda r: dspy.Example(**{cfg["key"]: r[cfg["key"]], "answer": r["answer"]}).with_inputs(cfg["key"])
test = [ex(r) for r, p in zip(rows, part) if p < 3]
train = [ex(r) for r, p in zip(rows, part) if 3 <= p < 7]
val = [ex(r) for r, p in zip(rows, part) if p >= 7]

core = Question("answer", cfg["question"], "choice", cfg.get("criteria", LB.YN))
Task = dspy.Signature({cfg["key"]: (str, dspy.InputField(desc=cfg["input_desc"])),
                       "answer": (annotation(core), dspy.OutputField(desc=cfg["question"]))},
                      cfg["instructions"])
student = dspy.Predict(Task)
student.set_lm(dspy.LM("typesafe:jev-latest"))
teacher_lm = dspy.LM("openai/gpt-6.1-sol")

t0 = time.time()
optimizer = SideQuestions(accuracy, reflection_lm=teacher_lm, display_progress_bar=False)
program = optimizer.compile(student, trainset=train, valset=val)
seconds = round(time.time() - t0)

with ThreadPoolExecutor(8) as pool:
    preds = {name: list(pool.map(lambda e: prog(**e.inputs()).answer.value, test))
             for name, prog in (("student", student), ("program", program))}
y = [e.answer for e in test]
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    diffs.append(np.mean([preds["program"][j] == y[j] for j in i]) - np.mean([preds["student"][j] == y[j] for j in i]))

print(f"{task}: train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s; "
      f"{len(teacher_lm.history)} teacher calls")
print(f"returned: {type(program).__name__}; check: {optimizer.report['check']}")
for name, p in preds.items():
    print(f"  {name:<8} test accuracy {np.mean([a == b for a, b in zip(p, y)]):.3f}  "
          f"balanced {balanced_accuracy_score(y, p):.3f}")
acc = {n: np.mean([a == b for a, b in zip(p, y)]) for n, p in preds.items()}
print(f"  program - student: {acc['program'] - acc['student']:+.3f} "
      f"[{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
for q, w in zip(optimizer.report["questions"], next(iter(optimizer.report["weights"].values()), [])):
    print(f"  {w:.3f}  {q['instructions']}")

out = f"{LB.S}/legalbench/results/user"
os.makedirs(out, exist_ok=True)
json.dump({"task": task, "report": optimizer.report, "returned": type(program).__name__, "seconds": seconds,
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "test": [{"y": a, "student": s, "program": p} for a, s, p in zip(y, preds["student"], preds["program"])]},
          open(f"{out}/{task}.json", "w"), indent=1, default=str)
if isinstance(program, SideQuestionsPredict):
    program.save(f"{out}/{task}_program.json")

# Cost and latency of one Jev call, student against returned program.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev_cost import measure, report
cost = measure(student, program, test)
report(cost)
json.dump(cost, open(f"{out}/{task}_cost.json", "w"), indent=1)
