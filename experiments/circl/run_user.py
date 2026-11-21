"""CIRCL vulnerability severity (Score core), benchmarked the way a user would run the optimizer.

Usage: run_user.py
Data: CVE records (source cvelistv5) from the test split of CIRCL/vulnerability-scores on Hugging Face,
labeled by CVSS v3.1 base score: Low (0.1-3.9), Medium (4.0-6.9), High (7.0-8.9), Critical (9.0-10.0).
Descriptions that mention severity, CVSS or a risk level are dropped, and so are VulDB advisories, whose
text states VulDB's own rating, and the 100 items of the earlier probe. 225 items per level, split into
300 test, 400 train and 200 val, each with equal levels.
One call to SideQuestions.compile with default settings. The per-example metric is 1 - (miss / 3)^2, which
penalizes a miss by the square of its distance in levels. The final comparison uses quadratic weighted kappa.
Results go to experiments/circl/results/user/.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import dspy
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

env = dotenv_values(os.path.join(ROOT, "../grand-comfort-bench/.env"))
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

from dspy.experimental import Score
from sideq import SideQuestion, SideQuestions

DATA = os.path.join(ROOT, "experiments/data/circl")
NAMES = ["Low", "Medium", "High", "Critical"]
LEVELS = ("Low: Limited impact that is hard to exploit; CVSS 0.1-3.9.",
          "Medium: Moderate impact or exploitation that needs significant conditions; CVSS 4.0-6.9.",
          "High: Serious impact such as data exposure or code execution with some conditions; CVSS 7.0-8.9.",
          "Critical: Severe impact that is easy to exploit remotely without privileges or user interaction; CVSS 9.0-10.0.")


def build():
    """Balanced sample from the raw test split, written once to severity.csv."""
    path = f"{DATA}/severity.csv"
    if os.path.exists(path):
        return pd.read_csv(path).fillna({"title": ""})
    d = pd.read_parquet(f"{DATA}/raw/test.parquet")
    d = d[d.cvss_v3_1.notna() & d.description.notna() & (d.source == "cvelistv5")]
    d = d[~d.description.str.contains(r"\bseverity\b|\bcvss\b|\b(?:critical|high|medium|moderate|low)[- ]risk\b",
                                      case=False, regex=True)]
    # VulDB advisories state VulDB's own rating ("classified as problematic").
    d = d[~d.description.str.contains(r"(?:classified|declared|rated) as (?:very )?(?:critical|problematic)|\bVDB-\d+",
                                      case=False, regex=True)]
    d = d[d.description.str.len().between(80, 3000)].drop_duplicates("description")
    d = d[~d.id.isin(pd.read_csv(f"{DATA}/probe_100.csv").id)]
    d["level"] = d.cvss_v3_1.map(lambda s: 0 if s < 4 else 1 if s < 7 else 2 if s < 9 else 3)
    parts = []
    for _, g in d.groupby("level"):
        g = g.sample(225, random_state=1)
        g["part"] = ["test"] * 75 + ["train"] * 100 + ["val"] * 50
        parts.append(g)
    out = pd.concat(parts)[["id", "title", "description", "cvss_v3_1", "level", "part"]].fillna({"title": ""})
    out.to_csv(path, index=False)
    return out


def closeness(example, pred, trace=None):
    return 1 - ((pred.severity.level - example.severity) / 3) ** 2


def qwk(examples, preds):
    return cohen_kappa_score([e.severity for e in examples], [p.severity.level for p in preds], weights="quadratic")


rows = build()
ex = lambda r: dspy.Example(title=r.title, description=r.description, severity=int(r.level)).with_inputs("title", "description")
split = {p: [ex(r) for r in rows.itertuples() if r.part == p] for p in ("train", "val", "test")}
train, val, test = split["train"], split["val"], split["test"]

Severity = dspy.Signature({"title": (str, dspy.InputField()),
                           "description": (str, dspy.InputField()),
                           "severity": (Score[LEVELS], dspy.OutputField(desc="What is the severity of this vulnerability?"))},
                          "Rate the severity of a software vulnerability as its CVSS v3.1 base score would.")
student = dspy.Predict(Severity)
student.set_lm(dspy.LM("typesafe:jev-latest"))
teacher_lm = dspy.LM("openai/gpt-6.1-sol")

t0 = time.time()
optimizer = SideQuestions(closeness, reflection_lm=teacher_lm, dataset_metric=qwk, display_progress_bar=False)
program = optimizer.compile(student, trainset=train, valset=val)
seconds = round(time.time() - t0)

with ThreadPoolExecutor(8) as pool:
    preds = {name: list(pool.map(lambda e: prog(**e.inputs()).severity, test))
             for name, prog in (("student", student), ("program", program))}
y = np.array([e.severity for e in test])
level = {n: np.array([p.level for p in v]) for n, v in preds.items()}
value = {n: np.array([p.value for p in v]) for n, v in preds.items()}
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    diffs.append(cohen_kappa_score(y[i], level["program"][i], weights="quadratic")
                 - cohen_kappa_score(y[i], level["student"][i], weights="quadratic"))

print(f"train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s; {len(teacher_lm.history)} teacher calls")
print(f"returned: {type(program).__name__} ({optimizer.report['chosen']}); check: {optimizer.report['check']}")
for n in ("student", "program"):
    print(f"  {n:<8} qwk {cohen_kappa_score(y, level[n], weights='quadratic'):.3f}  mean miss {abs(level[n] - y).mean():.3f}  accuracy {(level[n] == y).mean():.3f}  within one {(abs(level[n] - y) <= 1).mean():.3f}  "
          f"spearman {spearmanr(value[n], y).statistic:.3f}  per level "
          f"{ {NAMES[k]: round(float((level[n][y == k] == k).mean()), 3) for k in range(4)} }")
acc = {n: cohen_kappa_score(y, level[n], weights="quadratic") for n in level}
print(f"  program - student qwk: {acc['program'] - acc['student']:+.3f} "
      f"[{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
for q, w in zip(optimizer.report["questions"], optimizer.report["weights"]):
    print(f"  {w:+.3f}  {q['instructions']}")

out = os.path.join(ROOT, "experiments/circl/results/user")
os.makedirs(out, exist_ok=True)
json.dump({"report": optimizer.report, "returned": type(program).__name__, "seconds": seconds,
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "test": [{"y": int(a), "student": int(s), "program": int(p)} for a, s, p in zip(y, level["student"], level["program"])]},
          open(f"{out}/result.json", "w"), indent=1, default=str)
if isinstance(program, SideQuestion):
    program.save(f"{out}/program.json")

# Cost and latency of one Jev call, student against returned program.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jev_cost import measure, report
cost = measure(student, program, test)
report(cost)
json.dump(cost, open(f"{out}/cost.json", "w"), indent=1)
