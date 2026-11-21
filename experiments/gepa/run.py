"""GEPA on a Jev program two ways, each followed by ReAnchor, recorded on Cmpnd.

Usage: run.py <opspam|cvss> <signature|flex> [--smoke]

Arms:
- signature: dspy.GEPA as shipped, on a dspy.Predict student. The default proposer rewrites the signature's
  instructions.
- flex: dspy.GEPA on a dspy.Flex student. SkilledCodeProposer rewrites the module source with the decision-model
  prompt and skill in decision_flex.py, so it can reword questions, add Noul, Choice and Score questions, and
  combine their answers in Python.

Both arms use the SideQuestions budget: three proposals, a reflection minibatch of 60, and gpt-6.1-sol as the
reflection model. The full val split is GEPA's valset. ReAnchor then calibrates the returned program on train.
Splits and wording match the SideQuestions runs: experiments/opspam/run_user.py (one Choice field) and
experiments/cvss/shared.py (eight Choice fields asked in one call; the score is the mean accuracy over the fields).

Each compile goes through cmpnd.Client.optimize_program under the program name "<benchmark>-gepa-<arm>", and test
calls go through run_program, so traces, the GEPA run and the ReAnchor run land under that name.
Results go to experiments/gepa/results/<benchmark>_<arm>.json.
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, HERE)

from dotenv import dotenv_values

env = dotenv_values(os.path.join(ROOT, "../grand-comfort-bench/.env"))
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

import cmpnd
import dspy
import numpy as np
import pandas as pd
from dspy.experimental import ReAnchor
from gepa.utils.stop_condition import MaxCandidateProposalsStopper
from skilled_proposer import SkilledCodeProposer

from decision_flex import DECISION_FLEX_INSTRUCTIONS, DECISION_SKILL
from sideq import DSPyJevBackend, Question

# Every LM call, from any copy of an LM that GEPA or Cmpnd makes, adds its calls and cost here by model.
import threading
from dspy.clients import base_lm

LEDGER, _ledger_lock, _record_history = {}, threading.Lock(), base_lm.record_history


def _record_and_count(client, entry):
    with _ledger_lock:
        row = LEDGER.setdefault(getattr(client, "model", "?"), {"calls": 0, "cost_usd": 0.0})
        row["calls"] += 1
        row["cost_usd"] += entry.get("cost") or 0.0
    _record_history(client, entry)


base_lm.record_history = _record_and_count


def ledger_since(before):
    return {m: {"calls": r["calls"] - before.get(m, {}).get("calls", 0),
                "cost_usd": r["cost_usd"] - before.get(m, {}).get("cost_usd", 0.0)} for m, r in LEDGER.items()}


def snapshot():
    with _ledger_lock:
        return {m: dict(r) for m, r in LEDGER.items()}


benchmark, arm = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv


def opspam():
    question = "Was this hotel review written by someone who did not actually stay at the hotel?"
    core = Question("verdict", question, "choice", {"Deceptive": "Fabricated by someone who did not stay at the hotel.",
                                                    "Truthful": "Written by a real guest about an actual stay."})
    sig = dspy.Signature({"review": (str, dspy.InputField(desc="A review of a Chicago hotel.")),
                          "verdict": (DSPyJevBackend.annotation(core), dspy.OutputField(desc=question))},
                         "Decide whether an online hotel review is a genuine guest review or a fake one.")
    rows = list(csv.DictReader(open(os.path.join(EXP, "data/opspam/reviews.csv"))))
    ex = lambda r: dspy.Example(review=r["text"], verdict=r["label"]).with_inputs("review")
    split = {"test": [ex(r) for r in rows if int(r["fold"]) <= 2],
             "train": [ex(r) for r in rows if int(r["fold"]) in (3, 4)],
             "val": [ex(r) for r in rows if int(r["fold"]) == 5]}
    return sig, ["verdict"], split


def cvss():
    from probe import CVSS_QUESTIONS

    cores = list(CVSS_QUESTIONS)
    fields = {"description": (str, dspy.InputField())}
    fields.update({q.name: (DSPyJevBackend.annotation(q), dspy.OutputField(desc=q.instructions)) for q in cores})
    sig = dspy.Signature(fields, "Rate the CVSS v3.1 base metrics of a software vulnerability from its description.")
    names = [q.name for q in cores]
    rows = pd.read_csv(os.path.join(EXP, "data/cvss/vectors.csv"))
    ex = lambda r: dspy.Example(description=r.description, **{n: getattr(r, n) for n in names}).with_inputs("description")
    split = {p: [ex(r) for r in rows.itertuples() if r.part == p] for p in ("train", "val", "test")}
    return sig, names, split


sig, names, split = {"opspam": opspam, "cvss": cvss}[benchmark]()
train, val, test = split["train"], split["val"], split["test"]
if smoke:
    train, val, test = train[:20], val[:5], test[:5]


def value(pred, name):
    answer = getattr(pred, name, None)
    return getattr(answer, "value", answer)


def accuracy(example, pred, trace=None):
    return float(np.mean([value(pred, n) == getattr(example, n) for n in names]))


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Mean accuracy over the decision fields, with what each field answered and how sure the model was."""
    lines = []
    for n in names:
        answer, correct = getattr(pred, n, None), getattr(gold, n)
        probs = getattr(answer, "probabilities", None)
        shown = ", ".join(f"{k}: {v:.2f}" for k, v in probs.items()) if probs else str(value(pred, n))
        verdict = "right" if value(pred, n) == correct else "wrong"
        lines.append(f"{n}: answered {value(pred, n)} ({shown}); the correct answer is {correct}, so this is {verdict}.")
    return dspy.Prediction(score=accuracy(gold, pred), feedback="\n".join(lines))


jev = dspy.LM("typesafe:jev-latest")
teacher_lm = dspy.LM("openai/gpt-6.1-sol")


def make_student():
    if arm == "signature":
        student = dspy.Predict(sig)
    else:
        student = dspy.Flex(sig)
    student.set_lm(jev)
    return student


def gepa():
    kwargs = {}
    if arm == "flex":
        kwargs["code_proposer"] = SkilledCodeProposer(skills=[DECISION_SKILL], base_instructions=DECISION_FLEX_INSTRUCTIONS)
    return dspy.GEPA(metric=feedback_metric, reflection_lm=teacher_lm, max_metric_calls=100_000,
                     reflection_minibatch_size=min(60, len(train)), num_threads=8, track_stats=True, seed=0,
                     gepa_kwargs={"stop_callbacks": MaxCandidateProposalsStopper(1 if smoke else 3)}, **kwargs)


def lm_cost(lm, start=0):
    return float(sum(h.get("cost") or 0.0 for h in lm.history[start:]))


def score_test(sdk, program, examples):
    with ThreadPoolExecutor(8) as pool:
        preds = list(pool.map(lambda e: sdk.run_program(program, **e.inputs()), examples))
    per_field = {n: float(np.mean([value(p, n) == getattr(e, n) for p, e in zip(preds, examples)])) for n in names}
    return {"accuracy": float(np.mean([accuracy(e, p) for e, p in zip(examples, preds)])), "per_field": per_field,
            "predictions": [{n: value(p, n) for n in names} for p in preds]}


def inference_cost(module, examples, n=40):
    """One call at a time with the cache off: median seconds and mean Jev cost of one program call."""
    copy = module.deepcopy()
    lm = dspy.LM("typesafe:jev-latest", cache=False)
    copy.set_lm(lm)
    rows = []
    for i, e in enumerate(examples[: n + 1]):
        start, t = len(lm.history), time.perf_counter()
        copy(**e.inputs())
        if i > 0:  # the first call warms up the connection and the sandbox
            rows.append((time.perf_counter() - t, lm_cost(lm, start), len(lm.history) - start))
    return {"calls": len(rows), "median_seconds": float(np.median([r[0] for r in rows])),
            "cost_usd": float(np.mean([r[1] for r in rows])), "jev_calls_per_call": float(np.mean([r[2] for r in rows]))}


name = f"{benchmark}-gepa-{arm}" + ("-smoke" if smoke else "")
out = {"benchmark": benchmark, "arm": arm, "program_name": name, "train": len(train), "val": len(val), "test": len(test)}
with cmpnd.Client(project_tags=["gepa-compare", benchmark, arm]) as sdk:
    student = cmpnd.Program(name, module=make_student(), lm=jev)
    out["plain"] = score_test(sdk, student, test)
    print(f"{name}: plain test accuracy {out['plain']['accuracy']:.3f}", flush=True)

    t0, before = time.time(), snapshot()
    optimized = sdk.optimize_program(student, gepa(), trainset=train, valset=val)
    out["gepa"] = score_test(sdk, optimized, test)
    out["gepa"]["optimization"] = {"seconds": round(time.time() - t0), "lm_calls": ledger_since(before)}
    module = optimized.module
    out["gepa"]["program"] = module.module_src if arm == "flex" else {k: p.signature.instructions
                                                                     for k, p in module.named_predictors()}
    print(f"{name}: GEPA test accuracy {out['gepa']['accuracy']:.3f}  {out['gepa']['optimization']}", flush=True)

    try:
        t0, before = time.time(), snapshot()
        calibrated = sdk.optimize_program(optimized, ReAnchor(metric=accuracy, num_threads=8), trainset=train, valset=val)
        out["gepa_reanchor"] = score_test(sdk, calibrated, test)
        out["gepa_reanchor"]["optimization"] = {"seconds": round(time.time() - t0), "lm_calls": ledger_since(before)}
        print(f"{name}: GEPA + ReAnchor test accuracy {out['gepa_reanchor']['accuracy']:.3f}", flush=True)
    except Exception as e:  # a Flex module holds no host predictors for ReAnchor to fit
        out["gepa_reanchor"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"{name}: ReAnchor failed: {out['gepa_reanchor']['error'][:300]}", flush=True)

out["inference"] = {"plain": inference_cost(make_student(), test), "gepa": inference_cost(module, test)}
print(f"{name}: one call {out['inference']}", flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", f"{name}.json"), "w"), indent=1, default=str)
