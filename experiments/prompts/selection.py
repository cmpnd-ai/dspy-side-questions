"""Compare a fixed combiner penalty (C=1) with a penalty chosen by cross-validation, on saved question pools.

Usage: selection.py <task>
Reads the pools from results/nominate_<task>.json: the round 1 questions, and round 1 plus each arm's
nominations. Each pool is fitted on the train set and scored on the test set, with each penalty rule.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from one_call import ROOT, TASKS  # also loads API keys

import dspy
import numpy as np

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question
from dspy_side_questions.questions import dump_questions, parse_questions
from dspy_side_questions.reflection import task_context_from_signature
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type

task = sys.argv[1]
sig, train, test = TASKS[task]()
name = list(sig.output_fields)[0]
core = original_question(dspy.Predict(sig), name)
kind = decision_type(sig.output_fields[name])
prober = Prober(DSPyDecisionBackend(sig, dspy.LM("typesafe:jev-latest")), list(sig.input_fields))


def accuracy(examples, corrected):
    raw = prober.answers(examples, [core])[0]
    return [float(decide(kind, core, {}, corrected[i], raw[i]).value == getattr(e, name))
            for i, e in enumerate(examples)]


saved = json.load(open(os.path.join(ROOT, f"experiments/prompts/results/nominate_{task}.json")))
r1 = [{"name": m["name"], "instructions": m["question"], "true": m.get("yes_means", ""), "false": m.get("no_means", "")}
      for m in saved["round1_measurements"]]
pools = {"round1": r1, **{arm: r1 + saved["arms"][arm]["nominated"] for arm in ("plain", "measured")}}
out = {}
for label, items in pools.items():
    candidate = {COMPONENT: dump_questions(parse_questions(json.dumps(items), 30, reserved={core.name}))}
    row = {}
    for mode, C in (("fixed", 1.0), ("cv", None)):
        adapter = LabelFit(prober, core, name, train, None, 30, C, seed=0,
                           task_context=task_context_from_signature(sig), n_folds=5,
                           score_fn=lambda ex, pred: accuracy(ex, pred))
        qs = adapter.questions(candidate)
        t0 = time.time()
        comb = adapter.combiner(candidate)
        train_cv = adapter.train_score(candidate)
        seconds = time.time() - t0
        raw = prober.answers(test, [core])[0]
        acc = float(np.mean(accuracy(test, comb.predict(raw, prober.side_matrix(test, qs)))))
        kept = [q.instructions for q, w in zip(qs, comb.side_weights()) if w > 1e-6]
        row[mode] = {"test": acc, "train_cv": train_cv, "C": adapter.penalty(candidate), "kept": kept,
                     "seconds": round(seconds, 1)}
        print(f"{task} {label:<8} {mode:<6} C={adapter.penalty(candidate):<5} test {acc:.3f}  train cv {train_cv:.3f}  "
              f"{len(kept)}/{len(qs)} questions  {seconds:.0f}s", flush=True)
    out[label] = row
json.dump(out, open(os.path.join(ROOT, f"experiments/prompts/results/selection_{task}.json"), "w"), indent=1)
