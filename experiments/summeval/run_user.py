"""SummEval consistency, benchmarked the way a user would run the optimizer.

One split by source article: a third of the articles are the test set, and the rest split 2:1 into
train and val. One call to SideQuestions.compile with default settings, except the minibatch of 30
that keeps a reflection call near 20,000 tokens. The student and the returned program are then
scored on the test set. Results go to experiments/summeval/results/user/.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/Users/dbreunig/Development/cmpnd/dspy-question-decompose")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

import dspy
import numpy as np
from dotenv import dotenv_values
from scipy.stats import kendalltau, spearmanr

env = dotenv_values("/Users/dbreunig/Development/cmpnd/grand-comfort-bench/.env")
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

import run as R  # data loading, instructions and levels
from sideq import DSPyJevBackend, Question, SideQuestion, SideQuestions


def closeness(example, pred, trace=None):
    return 1 - abs(pred.consistency.value - example.consistency) / 4


def spearman(examples, preds):
    return spearmanr([p.consistency.value for p in preds], [e.consistency for e in examples]).statistic


docs, rows = R.load()
split = R.split_docs([d["id"] for d in docs], 6, "summeval-user")  # parts 0-1 test, 2-4 train, 5 val
to_ex = lambda r: dspy.Example(document=r["document"], summary=r["summary"], consistency=r["label"],
                               doc_id=r["doc_id"]).with_inputs("document", "summary")
test = [to_ex(r) for r in rows if split[r["doc_id"]] < 2]
train = [to_ex(r) for r in rows if 2 <= split[r["doc_id"]] < 5]
val = [to_ex(r) for r in rows if split[r["doc_id"]] == 5]

core = Question("consistency", R.QUESTION, "score", R.LEVELS)
Consistency = dspy.Signature({"document": (str, dspy.InputField(desc="The source news article.")),
                              "summary": (str, dspy.InputField(desc="A machine-written summary of the article.")),
                              "consistency": (DSPyJevBackend.annotation(core), dspy.OutputField(desc=R.QUESTION))},
                             R.INSTRUCTIONS)
student = dspy.Predict(Consistency)
student.set_lm(dspy.LM("typesafe:jev-latest"))
teacher_lm = dspy.LM("openai/gpt-6.1-sol")

t0 = time.time()
optimizer = SideQuestions(closeness, reflection_lm=teacher_lm, dataset_metric=spearman,
                          reflection_minibatch_size=30, display_progress_bar=False)
program = optimizer.compile(student, trainset=train, valset=val)
seconds = round(time.time() - t0)


def predict(prog):
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda ex: prog(**ex.inputs()), test))


preds = {"student": predict(student), "program": predict(program)}
y = np.array([ex.consistency for ex in test])
values = {k: np.array([p.consistency.value for p in v]) for k, v in preds.items()}
doc_ids = sorted({ex.doc_id for ex in test})
idx = {d: [i for i, ex in enumerate(test) if ex.doc_id == d] for d in doc_ids}
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    pick = [i for d in rng.choice(doc_ids, len(doc_ids)) for i in idx[d]]
    boot.append({k: spearmanr(v[pick], y[pick]).statistic for k, v in values.items()})

print(f"train {len(train)}, val {len(val)}, test {len(test)} summaries ({len(doc_ids)} test articles); {seconds}s")
print(f"returned: {type(program).__name__}; check: {optimizer.report['check']}")
for k, v in values.items():
    lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5])
    print(f"  {k:<8} spearman {spearmanr(v, y).statistic:.3f} [{lo:.3f}, {hi:.3f}]  "
          f"kendall {kendalltau(v, y).statistic:.3f}  mae {np.abs(v - y).mean():.3f}")
d = np.array([b["program"] - b["student"] for b in boot])
print(f"  program - student: {spearmanr(values['program'], y).statistic - spearmanr(values['student'], y).statistic:+.3f} "
      f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
for q, w in zip(optimizer.report["questions"], optimizer.report["weights"]):
    print(f"  {w:+.3f}  {q['instructions']}")
print(f"teacher calls: {len(teacher_lm.history)}")

os.makedirs(f"{S}/summeval/results/user", exist_ok=True)
json.dump({"report": optimizer.report, "returned": type(program).__name__, "seconds": seconds,
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "rows": [{"doc_id": ex.doc_id, "y": float(yy), "student": float(s), "program": float(p)}
                    for ex, yy, s, p in zip(test, y, values["student"], values["program"])]},
          open(f"{S}/summeval/results/user/result.json", "w"), indent=1, default=str)
if isinstance(program, SideQuestion):
    program.save(f"{S}/summeval/results/user/program.json")

# Cost and latency of one Jev call, student against returned program.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev_cost import measure, report
cost = measure(student, program, test)
report(cost)
json.dump(cost, open(f"{S}/summeval/results/user/cost.json", "w"), indent=1)
