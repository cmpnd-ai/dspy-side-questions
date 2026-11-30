"""Shotgun prompt: the default prompt with its one-sentence job replaced by an information-gathering ask.

Usage: shotgun.py <task> [reps]
The only difference between the two arms is the teacher's instructions. Both arms use llm_proposer with
the same inputs: the same 60-example minibatch scored by the refitted core, no questions so far, and
max_questions=10. Both are fitted on the train set with the cross-validated penalty and scored on the test set.
- base: the default twenty-questions prompt.
- shotgun: the default prompt with OLD_JOB replaced by NEW_JOB. Nothing else changes.
Results go to results/shotgun_<task>.json next to this script.
"""

import itertools
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # experiments/prompts
from one_call import BASE, ROOT, TASKS  # also loads API keys

import dspy
import numpy as np

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question
from dspy_side_questions.reflection import llm_proposer, task_context_from_signature
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type

OLD_JOB = """Your job is to write the questions whose answers would tell you the most about the right answer
to their question."""
NEW_JOB = """Your job is to write max_questions yes/no questions, all at once, that together gather as much
information as possible about the right answer to their question."""
assert BASE.count(OLD_JOB) == 1
SHOTGUN = BASE.replace(OLD_JOB, NEW_JOB)
VARIANTS = {"base": BASE, "shotgun": SHOTGUN}

task = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
sig, train, test = TASKS[task]()
name = list(sig.output_fields)[0]
core = original_question(dspy.Predict(sig), name)
kind = decision_type(sig.output_fields[name])
prober = Prober(DSPyDecisionBackend(sig, dspy.LM("typesafe:jev-latest")), list(sig.input_fields))
context = task_context_from_signature(sig)


def accuracy(examples, corrected):
    raw = prober.answers(examples, [core])[0]
    return [float(decide(kind, core, {}, corrected[i], raw[i]).value == getattr(e, name))
            for i, e in enumerate(examples)]


def adapter_for(teacher=None, C=None):
    return LabelFit(prober, core, name, train, teacher, 10, C, seed=0, task_context=context, n_folds=5,
                    score_fn=lambda ex, pred: accuracy(ex, pred))


def evaluate(candidate):
    adapter = adapter_for()
    qs, comb = adapter.questions(candidate), adapter.combiner(candidate)
    raw = prober.answers(test, [core])[0]
    acc = float(np.mean(accuracy(test, comb.predict(raw, prober.side_matrix(test, qs)))))
    side = prober.side_matrix(train, qs)
    corr = np.nan_to_num(np.corrcoef(side.T)) if len(qs) > 1 else np.zeros((1, 1))
    pairs = [abs(corr[i, j]) for i, j in itertools.combinations(range(len(qs)), 2)]
    weights = comb.side_weights()
    return {"test": acc, "C": adapter.penalty(candidate), "n": len(qs), "kept": int(sum(w > 1e-6 for w in weights)),
            "mean_abs_correlation": round(float(np.mean(pairs)), 3) if pairs else None,
            "yes_rate": round(float((side > 0.5).mean()), 3),
            "questions": [{"question": q.instructions, "weight": round(w, 3),
                           "yes_rate": round(float((side[:, j] > 0.5).mean()), 3)}
                          for j, (q, w) in enumerate(zip(qs, weights))]}


seed = {COMPONENT: "[]"}
ref = adapter_for(C=1.0)
out = {"task": task, "shotgun_instructions": SHOTGUN, "runs": []}
for rep in range(reps):
    batch = random.Random(f"{task}-minibatch-{rep}").sample(train, min(60, len(train)))
    reflective = ref.make_reflective_dataset(seed, ref.evaluate(batch, seed, capture_traces=True), [COMPONENT])

    def propose(variant):
        teacher = llm_proposer(dspy.LM("openai/gpt-6.1-sol"), VARIANTS[variant])
        return adapter_for(teacher, C=1.0).propose_new_texts(seed, reflective, [COMPONENT])

    with ThreadPoolExecutor(len(VARIANTS)) as pool:
        sets = dict(zip(VARIANTS, pool.map(propose, VARIANTS)))
    for arm, candidate in sets.items():
        r = {"arm": arm, "rep": rep, **evaluate(candidate)}
        out["runs"].append(r)
        print(f"{task} rep {rep} {arm:<8} test {r['test']:.3f}  C={r['C']:<4} kept {r['kept']}/{r['n']}  "
              f"mean |corr| {r['mean_abs_correlation']}  yes {r['yes_rate']}", flush=True)
    json.dump(out, open(os.path.join(HERE, f"results/shotgun_{task}.json"), "w"), indent=1)
