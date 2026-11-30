"""Ablation: put the found side questions into the prompt instead of asking them.

Usage: prompted.py <task>    (opspam, beemo_model, learned_hands_consumer, ghostbuster, circl)
Uses the split and signature of the task's run_user.py and the questions its returned program kept.
The questions are appended to the signature's instructions; the fields and the core question stay the same.
Arms, all scored on the test set:
- plain: the student, DSPy's default decision.
- plain_refit: the student with its core answer refitted on train (no side questions).
- angles / angles_refit: the questions appended as a list.
- angles_dir / angles_dir_refit: the same list, each question followed by the answer a yes points toward,
  read from the sign of its weight in the returned program.
- program: the returned side-question program.
Cost and time compare one call of each prompted student with the plain student (jev_cost.measure).
Results go to experiments/ablation/results/<task>.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from one_call import ROOT, TASKS  # also loads API keys


import dspy
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import cohen_kappa_score

from jev_cost import measure
from loaders import load_circl, load_ghostbuster
from dspy_side_questions import SideQuestionsPredict
from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type

LOADERS = {"opspam": TASKS["opspam"], "beemo_model": TASKS["beemo_model"],
           "learned_hands_consumer": TASKS["learned_hands_consumer"], "ghostbuster": load_ghostbuster, "circl": load_circl}
PROGRAMS = {"opspam": "opspam/results/user/program.json", "beemo_model": "beemo/results/user/model_program.json",
            "learned_hands_consumer": "legalbench/results/user/learned_hands_consumer_program.json",
            "ghostbuster": "ghostbuster/results/user/program.json", "circl": "circl/results/user/program.json"}

task = sys.argv[1]
sig, train, test = LOADERS[task]()
name = list(sig.output_fields)[0]
core = original_question(dspy.Predict(sig), name)
kind = decision_type(sig.output_fields[name])
ordinal = core.kind == "score"
jev = dspy.LM("typesafe:jev-latest")

program = SideQuestionsPredict(sig)
program.load(os.path.join(EXP, PROGRAMS[task]))
program.ask.lm = jev
comb = program.combiner
coef = np.array(comb.coef)


def toward(j):
    """The answer a yes to side question j points toward, from the sign of its weight."""
    if ordinal:
        return "higher severity" if coef[comb.n_original + j] > 0 else "lower severity"
    w = coef[:, comb.n_original + j]
    return str(core.labels[int(np.argmax(w))])


kept = [(j, q) for j, q in enumerate(program.questions) if (abs(coef[comb.n_original + j]) if ordinal
                                                              else np.abs(coef[:, comb.n_original + j]).max()) > 1e-6]
angles = "\n".join(f"- {q.instructions}" for _, q in kept)
angles_dir = "\n".join(f"- {q.instructions} (A yes points toward {toward(j)}.)" for j, q in kept)
signatures = {"plain": sig,
              "angles": sig.with_instructions(f"{sig.instructions}\n\nConsider these questions about the item when you answer:\n{angles}"),
              "angles_dir": sig.with_instructions(f"{sig.instructions}\n\nConsider these questions about the item when you answer:\n{angles_dir}")}


def predict_fn(prober):
    def predictions(examples, corrected):
        raw = prober.answers(examples, [core])[0]
        return [dspy.Prediction(**{name: decide(kind, core, {}, corrected[i], raw[i])}) for i in range(len(examples))]
    return predictions


def per_example(example, pred):
    if ordinal:
        return 1 - ((getattr(pred, name).level - getattr(example, name)) / 3) ** 2
    return float(getattr(pred, name).value == getattr(example, name))


def dataset_score(examples, preds):
    if ordinal:
        return cohen_kappa_score([getattr(e, name) for e in examples], [getattr(p, name).level for p in preds],
                                 weights="quadratic")
    return float(np.mean([getattr(p, name).value == getattr(e, name) for e, p in zip(examples, preds)]))


arms, students = {}, {}
for label, s in signatures.items():
    student = dspy.Predict(s)
    student.set_lm(jev)
    students[label] = student
    prober = Prober(DSPyDecisionBackend(s, jev), list(s.input_fields))
    preds = predict_fn(prober)
    adapter = LabelFit(prober, core, name, train, None, 10, None, seed=0, n_folds=5,
                       score_fn=lambda ex, c, preds=preds: [per_example(e, p) for e, p in zip(ex, preds(ex, c))])
    refit = SideQuestionsPredict(s, [], adapter.combiner({COMPONENT: "[]"}))
    refit.ask.lm = jev
    arms[label] = student
    arms[f"{label}_refit"] = refit
arms["program"] = program

with ThreadPoolExecutor(8) as pool:
    preds = {label: list(pool.map(lambda e: prog(**e.inputs()), test)) for label, prog in arms.items()}
scores = {label: dataset_score(test, p) for label, p in preds.items()}
rng = np.random.default_rng(0)
boot = {label: [] for label in arms}
for _ in range(1000):
    i = rng.integers(0, len(test), len(test))
    sub = [test[k] for k in i]
    base = dataset_score(sub, [preds["plain"][k] for k in i])
    for label in arms:
        boot[label].append(dataset_score(sub, [preds[label][k] for k in i]) - base)

metric = "QWK" if ordinal else "accuracy"
print(f"{task}: train {len(train)}, test {len(test)}; {len(kept)} questions; metric {metric}")
out = {"task": task, "metric": metric, "questions": [q.instructions for _, q in kept],
       "directions": [toward(j) for j, _ in kept], "arms": {}}
for label in arms:
    lo, hi = np.percentile(boot[label], [2.5, 97.5])
    out["arms"][label] = {"score": scores[label], "vs_plain": scores[label] - scores["plain"], "ci": [lo, hi]}
    print(f"  {label:<17} {scores[label]:.3f}   vs plain {scores[label] - scores['plain']:+.3f} [{lo:+.3f}, {hi:+.3f}]")

out["cost"] = {}
for label, other in (("angles", students["angles"]), ("angles_dir", students["angles_dir"]), ("program", program)):
    c = measure(students["plain"], other, test)
    out["cost"][label] = c
    print(f"  cost {label:<11} {c['program']['questions']:>2} questions  tokens in {c['student']['prompt_tokens']:.0f} -> "
          f"{c['program']['prompt_tokens']:.0f}  {c['ratio']['cost_usd']}x cost  {c['ratio']['median_seconds']}x time")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", f"{task}.json"), "w"), indent=1, default=str)
print(signatures["angles_dir"].instructions)
