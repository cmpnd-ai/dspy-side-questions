"""HelpSteer2: five 0-4 Score fields, plain Jev against ReAnchor and one shared pool of side questions.

Usage: run.py
Data: HelpSteer2's train split, rows whose prompt plus response is at most 6,000 characters. Prompts are
assigned at random to test, train and val, so both responses to a prompt land in the same split; prompts are
added until each split reaches 300, 400 and 200 rows. The sample is written once to data/helpsteer2/sample.csv.
The fields are worded as in experiments/probes/probe.py. The per-example metric is 1 - (miss / 4)^2 on the
level; fields are compared by quadratic weighted kappa.
Arms on the test set, per field:
- plain: Jev's expected level with DSPy's default cuts.
- reanchor: DSPy's ReAnchor on a one-field student, fitted on train.
- side: the shared-pool search (experiments/shared_pool.py); each field then keeps its plain answer, its
  refitted core or its side-question combiner by QWK on the check half of val.
Results go to experiments/helpsteer2/results/.
"""

import gzip
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from probe import HELP_QUESTIONS  # also loads API keys

import dspy
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from dspy.teleprompt.reanchor.reanchor import ReAnchor
from shared_pool import level_of, search
from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend
from dspy_side_questions.decisions import annotation

DATA = os.path.join(EXP, "data/helpsteer2")
INSTRUCTIONS = "Rate an AI assistant's final response in a conversation. The prompt holds the conversation so far."
CORES = list(HELP_QUESTIONS)
NAMES = [q.name for q in CORES]


def build():
    path = f"{DATA}/sample.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    d = pd.DataFrame([json.loads(l) for l in gzip.open(f"{DATA}/raw/train.jsonl.gz")])
    d = d[(d.prompt.str.len() + d.response.str.len()) <= 6000]
    prompts = sorted(d.prompt.unique())
    random.Random(0).shuffle(prompts)
    targets, parts, counts = [("test", 300), ("train", 400), ("val", 200)], {}, {}
    groups = d.groupby("prompt").groups
    k = 0
    for part, n in targets:
        counts[part] = 0
        while counts[part] < n:
            p = prompts[k]
            k += 1
            parts[p] = part
            counts[part] += len(groups[p])
    out = d[d.prompt.isin(parts)].copy()
    out["part"] = out.prompt.map(parts)
    out = out[["prompt", "response", *NAMES, "part"]]
    out.to_csv(path, index=False)
    return out


rows = build()
ex = lambda r: dspy.Example(prompt=r.prompt, response=r.response, **{n: int(getattr(r, n)) for n in NAMES}).with_inputs("prompt", "response")
split = {p: [ex(r) for r in rows.itertuples() if r.part == p] for p in ("train", "val", "test")}
train, val, test = split["train"], split["val"], split["test"]

jev = dspy.LM("typesafe:jev-latest")
teacher_lm = dspy.LM("openai/gpt-6.1-sol")
fields = {"prompt": (str, dspy.InputField()), "response": (str, dspy.InputField())}
for q in CORES:
    fields[q.name] = (annotation(q), dspy.OutputField(desc=q.instructions))
sig = dspy.Signature(fields, INSTRUCTIONS)


def closeness_fn(core):
    def score_fn(examples, pred):
        y = np.array([getattr(e, core.name) for e in examples])
        levels = np.array([level_of(core, v) for v in np.asarray(pred).reshape(-1)])
        return (1 - ((levels - y) / (core.size - 1)) ** 2).tolist()
    return score_fn


def qwk(core, y, levels):
    return float(cohen_kappa_score(y, levels, weights="quadratic", labels=list(range(core.size))))


t0 = time.time()
adapter, prober, best, result, checkset = search(sig, CORES, train, val, {q.name: closeness_fn(q) for q in CORES},
                                                 teacher_lm, jev)
seconds = round(time.time() - t0)
pool = adapter.questions(best)


def levels(name, arm, examples):
    sub = adapter.subs[name]
    core = prober.answers(examples, [sub.core])[0]
    if arm == "plain":
        values = (core * np.arange(core.shape[1])).sum(1) / core.sum(1)
    else:
        cand = {COMPONENT: "[]"} if arm == "refit" else best
        values = sub.combiner(cand).predict(core, prober.side_matrix(examples, adapter.questions(cand)))
    return np.array([level_of(sub.core, v) for v in values])


out = {"seconds": seconds, "teacher_calls": len(teacher_lm.history), "val_scores": result.val_aggregate_scores,
       "pool": [q.to_side_json() for q in pool], "fields": {}}
kept = set()
print(f"helpsteer2: train {len(train)}, val {len(val)}, test {len(test)}; {seconds}s search; {len(teacher_lm.history)} teacher calls; "
      f"val {[round(v, 3) for v in result.val_aggregate_scores]}", flush=True)
for q in CORES:
    y_check = np.array([getattr(e, q.name) for e in checkset])
    check = {a: qwk(q, y_check, levels(q.name, a, checkset)) for a in ("plain", "refit", "side")}
    arm = max(("plain", "refit", "side"), key=lambda a: check[a])  # ties keep the simpler arm
    w = adapter.subs[q.name].combiner(best).side_weights()
    used = [pool[j].name for j in range(len(pool)) if abs(w[j]) > 1e-6] if arm == "side" else []
    kept |= set(used)

    student = dspy.Predict(dspy.Signature({"prompt": (str, dspy.InputField()), "response": (str, dspy.InputField()),
                                           q.name: (annotation(q), dspy.OutputField(desc=q.instructions))},
                                          INSTRUCTIONS))
    student.set_lm(jev)
    metric = lambda e, p, trace=None, n=q.name, k=q.size - 1: 1 - ((getattr(p, n).level - getattr(e, n)) / k) ** 2
    calibrated = ReAnchor(metric, num_threads=8).compile(student, trainset=train)
    with ThreadPoolExecutor(8) as pool_ex:
        re_levels = np.array([getattr(r, q.name).level for r in pool_ex.map(lambda e: calibrated(**e.inputs()), test)])

    y = np.array([getattr(e, q.name) for e in test])
    test_scores = {"plain": qwk(q, y, levels(q.name, "plain", test)), "reanchor": qwk(q, y, re_levels),
                   "side": qwk(q, y, levels(q.name, arm, test))}
    out["fields"][q.name] = {"chosen": arm, "check": check, "test_qwk": test_scores, "questions_used": used,
                             "test_labels": np.bincount(y, minlength=q.size).tolist()}
    print(f"  {q.name:<12} {arm:<6} plain {test_scores['plain']:.3f}  reanchor {test_scores['reanchor']:.3f}  "
          f"side {test_scores['side']:.3f}  ({len(used)} questions)", flush=True)
for q in pool:
    users = [n for n in NAMES if q.name in out["fields"][n]["questions_used"]]
    print(f"  [{', '.join(users) or 'unused'}] {q.instructions}")

# Cost and latency: one call with the five fields, with and without the kept side questions.
base = sig
for name in NAMES[1:]:
    base = base.delete(name)
plain_lm, shared_lm = dspy.LM("typesafe:jev-latest", cache=False), dspy.LM("typesafe:jev-latest", cache=False)
runs = {"plain": (DSPyDecisionBackend(base, plain_lm), CORES, plain_lm),
        "shared": (DSPyDecisionBackend(base, shared_lm), CORES + [q for q in pool if q.name in kept], shared_lm)}
timing = {k: [] for k in runs}
for i, e in enumerate(test[:41]):
    for k in (list(runs) if i % 2 == 0 else list(runs)[::-1]):
        backend, qs, lm = runs[k]
        t = time.perf_counter()
        backend.ask({"prompt": e.prompt, "response": e.response}, qs)
        timing[k].append((time.perf_counter() - t, lm.history[-1].get("cost") or 0.0))
cost = {k: {"questions": len(runs[k][1]), "median_seconds": float(np.median([s for s, _ in v[1:]])),
            "cost_usd": float(np.mean([c for _, c in v[1:]]))} for k, v in timing.items()}
cost["ratio"] = {m: round(cost["shared"][m] / cost["plain"][m], 2) for m in ("median_seconds", "cost_usd")}
out["cost"] = cost
print(f"  one call: plain {cost['plain']['questions']} questions, shared {cost['shared']['questions']} questions; "
      f"{cost['ratio']['cost_usd']}x cost, {cost['ratio']['median_seconds']}x time")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results/shared_max15.json"), "w"), indent=1, default=str)
