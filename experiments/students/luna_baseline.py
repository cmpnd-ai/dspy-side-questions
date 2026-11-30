"""Deceptive hotel reviews answered directly by openai/gpt-6-luna, as a generative-LLM baseline.

Uses the opspam test split (folds 1-2) and the same signature as run.py, with the LM cache off.
Records test accuracy, wall time for the whole set, per-call latency, tokens and cost.
Latency comes from a separate run of 40 calls made one at a time, like experiments/jev_cost.py.
Results go to experiments/students/results/gpt-6-luna.json.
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

from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question

WORKERS = 8
QUESTION = "Was this hotel review written by someone who did not actually stay at the hotel?"
CRITERIA = {"Deceptive": "Fabricated by someone who did not stay at the hotel.",
            "Truthful": "Written by a real guest about an actual stay."}

rows = list(csv.DictReader(open(os.path.join(ROOT, "experiments/data/opspam/reviews.csv"))))
test = [dspy.Example(review=r["text"], verdict=r["label"]).with_inputs("review") for r in rows if int(r["fold"]) <= 2]

core = Question("verdict", QUESTION, "choice", CRITERIA)
Review = dspy.Signature({"review": (str, dspy.InputField(desc="A review of a Chicago hotel.")),
                         "verdict": (annotation(core), dspy.OutputField(desc=QUESTION))},
                        "Decide whether an online hotel review is a genuine guest review or a fake one.")


def run(lm, example):
    program = dspy.Predict(Review)
    program.set_lm(lm)
    start = time.perf_counter()
    try:
        value = program(**example.inputs()).verdict.value
    except Exception as e:  # a parse failure counts as a miss
        value = f"error: {type(e).__name__}"
    return value, time.perf_counter() - start


def reasoning_tokens(u):
    details = u.get("completion_tokens_details") or {}
    return (details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", 0)) or 0


def usage(lm):
    hist = lm.history
    us = [h.get("usage") or {} for h in hist]
    costs = [h["cost"] for h in hist if h.get("cost") is not None]
    return {"calls": len(hist),
            "prompt_tokens": float(np.mean([u.get("prompt_tokens") or 0 for u in us])),
            "completion_tokens": float(np.mean([u.get("completion_tokens") or 0 for u in us])),
            "reasoning_tokens": float(np.mean([reasoning_tokens(u) for u in us])),
            "priced_calls": len(costs),
            "cost_usd_per_call": float(np.mean(costs)) if costs else None,
            "cost_usd_total": float(sum(costs)) if costs else None}


# Full test set, in parallel.
lm = dspy.LM("openai/gpt-6-luna", cache=False)
t0 = time.time()
with ThreadPoolExecutor(WORKERS) as pool:
    results = list(pool.map(lambda e: run(lm, e), test))
wall = time.time() - t0
y = [e.verdict for e in test]
preds = [v for v, _ in results]
acc = float(np.mean(np.array(preds) == np.array(y)))
errors = sum(p.startswith("error") for p in preds)
full = usage(lm)

# Latency, one call at a time.
seq_lm = dspy.LM("openai/gpt-6-luna", cache=False)
run(seq_lm, test[-1])  # warm up the connection
seq_lm.history.clear()
seconds = [run(seq_lm, e)[1] for e in test[:40]]

out = {"model": "openai/gpt-6-luna", "test": len(test), "accuracy": acc, "errors": errors,
       "predicted_deceptive": sum(p == "Deceptive" for p in preds),
       "wall_seconds": round(wall, 1), "workers": WORKERS, "usage": full,
       "latency": {"calls": len(seconds), "median_seconds": round(float(np.median(seconds)), 3),
                   "p90_seconds": round(float(np.percentile(seconds, 90)), 3)},
       "test_predictions": [{"y": t, "pred": p} for t, p in zip(y, preds)]}
print(json.dumps({k: v for k, v in out.items() if k != "test_predictions"}, indent=1))
os.makedirs(os.path.join(ROOT, "experiments/students/results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "experiments/students/results/gpt-6-luna.json"), "w"), indent=1)
