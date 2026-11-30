"""CVSS v3.1 base metrics, one SideQuestions.compile per metric, benchmarked the way a user would run it.

Usage: run_user.py [metric ...]    (default: all eight)
Data: CTIBench-VSP (NVD descriptions with NVD v3.1 vectors). Descriptions that mention severity, CVSS or a
risk level are dropped, and so are VulDB advisories and duplicate descriptions. The remaining 810 items are
split at random into 400 train, 200 val and 210 test, the same split for every metric.
Each metric is its own student: the description as input and one Choice field for that metric, worded as in
experiments/probes/probe.py. One call to SideQuestions.compile per metric, with accuracy as the metric.
Results go to experiments/cvss/results/user/<metric>.json.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, EXP)
from probe import CVSS_KEYS, CVSS_QUESTIONS  # also loads API keys

import dspy
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from jev_cost import measure, report
from dspy_side_questions import SideQuestions, SideQuestionsPredict
from dspy_side_questions.decisions import annotation

DATA = os.path.join(EXP, "data/cvss")
QUESTIONS = {q.name: q for q in CVSS_QUESTIONS}
INSTRUCTIONS = "Rate the CVSS v3.1 base metrics of a software vulnerability from its description."


def build():
    """The filtered, split sample, written once to vectors.csv."""
    path = f"{DATA}/vectors.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    d = pd.read_csv(f"{DATA}/raw/cti-vsp.tsv", sep="\t")
    d = d[~d.Description.str.contains(r"\bseverity\b|\bcvss\b|\b(?:critical|high|medium|moderate|low)[- ]risk\b", case=False)]
    d = d[~d.Description.str.contains(r"(?:classified|declared|rated) as (?:very )?(?:critical|problematic)|\bVDB-\d+", case=False)]
    d = d.drop_duplicates("Description").sample(frac=1, random_state=0)
    rows = []
    for r in d.itertuples():
        metrics = dict(part.split(":") for part in r.GT.strip().split("/")[1:])
        rows.append({"id": r.URL.rsplit("/", 1)[-1], "description": r.Description,
                     **{CVSS_KEYS[k]: v for k, v in metrics.items()}})
    out = pd.DataFrame(rows)
    out["part"] = ["train"] * 400 + ["val"] * 200 + ["test"] * (len(out) - 600)
    out.to_csv(path, index=False)
    return out


rows = build()
out_dir = os.path.join(HERE, "results/user")
os.makedirs(out_dir, exist_ok=True)

for name in sys.argv[1:] or list(QUESTIONS):
    q = QUESTIONS[name]
    ex = lambda r: dspy.Example(description=r.description, **{name: getattr(r, name)}).with_inputs("description")
    split = {p: [ex(r) for r in rows.itertuples() if r.part == p] for p in ("train", "val", "test")}
    train, val, test = split["train"], split["val"], split["test"]

    sig = dspy.Signature({"description": (str, dspy.InputField()),
                          name: (annotation(q), dspy.OutputField(desc=q.instructions))}, INSTRUCTIONS)
    student = dspy.Predict(sig)
    student.set_lm(dspy.LM("typesafe:jev-latest"))
    teacher_lm = dspy.LM("openai/gpt-6.1-sol")

    def accuracy(example, pred, trace=None, name=name):
        return float(getattr(pred, name).value == getattr(example, name))

    t0 = time.time()
    optimizer = SideQuestions(accuracy, reflection_lm=teacher_lm, display_progress_bar=False)
    program = optimizer.compile(student, trainset=train, valset=val)
    seconds = round(time.time() - t0)

    with ThreadPoolExecutor(8) as pool:
        preds = {n: [getattr(r, name).value for r in pool.map(lambda e: prog(**e.inputs()), test)]
                 for n, prog in (("student", student), ("program", program))}
    y = np.array([getattr(e, name) for e in test])
    p = {n: np.array(v) for n, v in preds.items()}
    acc = {n: float((v == y).mean()) for n, v in p.items()}
    f1 = {n: float(f1_score(y, v, average="macro")) for n, v in p.items()}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        diffs.append((p["program"][i] == y[i]).mean() - (p["student"][i] == y[i]).mean())
    labels, counts = np.unique([getattr(e, name) for e in train], return_counts=True)

    print(f"{name}: train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s; {len(teacher_lm.history)} teacher calls; "
          f"train labels {dict(zip(labels.tolist(), counts.tolist()))}")
    print(f"  returned: {type(program).__name__} ({optimizer.report['chosen']}); check: {optimizer.report['check']}")
    for n in ("student", "program"):
        print(f"  {n:<8} accuracy {acc[n]:.3f}  macro F1 {f1[n]:.3f}")
    print(f"  program - student accuracy: {acc['program'] - acc['student']:+.3f} "
          f"[{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
    for qq, w in zip(optimizer.report["questions"], optimizer.report["weights"].get(name, [])):
        print(f"    {np.abs(np.array(w)).max():.3f}  {qq['instructions']}")

    result = {"metric": name, "report": optimizer.report, "returned": type(program).__name__, "seconds": seconds,
              "accuracy": acc, "macro_f1": f1, "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
              "teacher_usage": [h.get("usage") for h in teacher_lm.history],
              "test": [{"y": a, "student": s, "program": r} for a, s, r in zip(y.tolist(), p["student"].tolist(), p["program"].tolist())]}
    if isinstance(program, SideQuestionsPredict):
        program.save(f"{out_dir}/{name}_program.json")
        cost = measure(student, program, test)
        report(cost)
        result["cost"] = cost
    json.dump(result, open(f"{out_dir}/{name}.json", "w"), indent=1, default=str)
