"""Ablation: fold the kept side questions into one rewritten core question.

Usage: rewrite_core.py <task>    (opspam, beemo_model, learned_hands_consumer, ghostbuster, circl)
The reflection model sees the task, the core question, and each kept side question with its criteria,
the answer a yes points toward, and its weight in the returned program. It writes one new core question.
Only the core field's description changes; the answer options and inputs stay the same.
Arms, all scored on the test set:
- plain / plain_refit: the original core question, raw and refitted on train.
- rewritten / rewritten_refit: the rewritten core question, raw and refitted on train.
- program: the returned side-question program.
Results go to experiments/ablation/results/rewrite_<task>.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from one_call import TASKS  # also loads API keys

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


class RewriteCore(dspy.Signature):
    """A model answers one core question about each item, and its answer decides the item's label.
    A search added side questions whose answers improved those decisions. Each side question is listed with
    the answer a yes points toward and its weight in the final decision; a larger weight mattered more.
    Write one new core question that asks for the same answer options and folds in the evidence the
    side questions found useful. The new question must stand on its own."""

    task: str = dspy.InputField()
    core_question: str = dspy.InputField()
    side_questions: str = dspy.InputField()
    new_core_question: str = dspy.OutputField()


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


def weight(j):
    return float(coef[comb.n_original + j]) if ordinal else float(np.abs(coef[:, comb.n_original + j]).max())


def toward(j):
    if ordinal:
        return "higher severity" if coef[comb.n_original + j] > 0 else "lower severity"
    return str(core.labels[int(np.argmax(coef[:, comb.n_original + j]))])


kept = sorted([(j, q) for j, q in enumerate(program.questions) if abs(weight(j)) > 1e-6], key=lambda x: -abs(weight(x[0])))
lines = []
for j, q in kept:
    lines.append(f"- {q.instructions} (A yes points toward {toward(j)}; weight {abs(weight(j)):.2f}.)")
    for k, v in (q.criteria or {}).items():
        lines.append(f"    {'Yes' if k == 'true' else 'No'} if: {v}")
core_weight = abs(float(coef[0])) if ordinal else float(np.abs(coef[:, :comb.n_original]).max())
core_text = f"{core.instructions} (weight {core_weight:.2f})"
if core.criteria:
    core_text += f"\nAnswer options: {json.dumps(core.criteria)}"

reflect = dspy.Predict(RewriteCore)
reflect.set_lm(dspy.LM("openai/gpt-6.1-sol"))
new_core = reflect(task=sig.instructions, core_question=core_text, side_questions="\n".join(lines)).new_core_question.strip()
print(f"{task}: rewritten core question:\n{new_core}\n", flush=True)
rewritten = sig.with_updated_fields(name, desc=new_core)


def predict_fn(prober, q):
    def predictions(examples, corrected):
        raw = prober.answers(examples, [q])[0]
        return [dspy.Prediction(**{name: decide(kind, q, {}, corrected[i], raw[i])}) for i in range(len(examples))]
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
for label, s in (("plain", sig), ("rewritten", rewritten)):
    q = original_question(dspy.Predict(s), name)
    student = dspy.Predict(s)
    student.set_lm(jev)
    students[label] = student
    prober = Prober(DSPyDecisionBackend(s, jev), list(s.input_fields))
    preds = predict_fn(prober, q)
    adapter = LabelFit(prober, q, name, train, None, 10, None, seed=0, n_folds=5,
                       score_fn=lambda ex, c, preds=preds: [per_example(e, p) for e, p in zip(ex, preds(ex, c))],
                       target_cuts=None)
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
    base = dataset_score(sub, [preds["plain_refit"][k] for k in i])
    for label in arms:
        boot[label].append(dataset_score(sub, [preds[label][k] for k in i]) - base)

metric = "QWK" if ordinal else "accuracy"
print(f"{task}: train {len(train)}, test {len(test)}; {len(kept)} side questions folded in; metric {metric}")
out = {"task": task, "metric": metric, "core_question": core.instructions, "new_core_question": new_core,
       "side_questions": lines, "arms": {}}
for label in arms:
    lo, hi = np.percentile(boot[label], [2.5, 97.5])
    out["arms"][label] = {"score": scores[label], "vs_plain_refit": scores[label] - scores["plain_refit"], "ci": [lo, hi]}
    print(f"  {label:<16} {scores[label]:.3f}   vs plain_refit {scores[label] - scores['plain_refit']:+.3f} [{lo:+.3f}, {hi:+.3f}]")

c = measure(students["plain"], students["rewritten"], test)
out["cost"] = c
print(f"  cost rewritten  tokens in {c['student']['prompt_tokens']:.0f} -> {c['program']['prompt_tokens']:.0f}  "
      f"{c['ratio']['cost_usd']}x cost  {c['ratio']['median_seconds']}x time")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", f"rewrite_{task}.json"), "w"), indent=1, default=str)
