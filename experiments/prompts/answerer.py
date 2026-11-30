"""Swap the model that answers the side questions, keeping the questions fixed.

Usage: answerer.py <task> [rep] [variant]
Recovers the questions one_call.py proposed for that rep and variant (the teacher call is cached).
Jev always answers the core question. The side questions are answered once by Jev and once by
gpt-6-luna. Each answer set is fitted on the train set and scored on the test set.
Results go to experiments/prompts/results/answerer_<task>.json.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from one_call import ROOT, TASKS, VARIANTS  # also loads API keys

import dspy
import numpy as np

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question
from dspy_side_questions.reflection import llm_proposer, task_context_from_signature
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type


class RoutedBackend:
    """Sends the core question to one backend and the side questions to another."""

    def __init__(self, core_name, core_backend, side_backend):
        self.core_name, self.core_backend, self.side_backend = core_name, core_backend, side_backend

    def ask(self, inputs, questions):
        core = [q for q in questions if q.name == self.core_name]
        side = [q for q in questions if q.name != self.core_name]
        out = self.core_backend.ask(inputs, core) if core else {}
        if side:
            out.update(self.side_backend.ask(inputs, side))
        return out


task = sys.argv[1]
rep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
variant = sys.argv[3] if len(sys.argv) > 3 else "base"
sig, train, test = TASKS[task]()
predict = dspy.Predict(sig)
name = list(sig.output_fields)[0]
core = original_question(predict, name)
kind = decision_type(sig.output_fields[name])
jev = DSPyDecisionBackend(sig, dspy.LM("typesafe:jev-latest"))
luna = DSPyDecisionBackend(sig, dspy.LM("openai/gpt-6-luna"))
inputs = list(sig.input_fields)
probers = {"jev": Prober(jev, inputs), "luna": Prober(RoutedBackend(name, jev, luna), inputs)}


def scorer(prober):
    def accuracy(examples, corrected):
        raw = prober.answers(examples, [core])[0]
        return [float(decide(kind, core, {}, corrected[i], raw[i]).value == getattr(e, name))
                for i, e in enumerate(examples)]
    return accuracy


def adapter_for(prober, teacher):
    acc = scorer(prober)
    return LabelFit(prober, core, name, train, teacher, 10, 1.0, seed=0,
                    task_context=task_context_from_signature(sig), n_folds=5,
                    score_fn=lambda ex, pred: acc(ex, pred))


seed = {COMPONENT: "[]"}
ref = adapter_for(probers["jev"], None)
batch = random.Random(f"{task}-minibatch-{rep}").sample(train, min(60, len(train)))
reflective = ref.make_reflective_dataset(seed, ref.evaluate(batch, seed, capture_traces=True), [COMPONENT])
candidate = adapter_for(probers["jev"], llm_proposer(dspy.LM("openai/gpt-6.1-sol"), VARIANTS[variant])) \
    .propose_new_texts(seed, reflective, [COMPONENT])

out = {"task": task, "rep": rep, "variant": variant, "answerers": {}}
yes = {}
for who, prober in probers.items():
    adapter = adapter_for(prober, None)
    qs, comb = adapter.questions(candidate), adapter.combiner(candidate)
    raw = prober.answers(test, [core])[0]
    test_side = prober.side_matrix(test, qs)
    test_acc = float(np.mean(scorer(prober)(test, comb.predict(raw, test_side))))
    train_side = prober.side_matrix(train, qs)
    yes[who] = train_side > 0.5
    coef = np.array(comb.coef)
    signed = coef[0, comb.n_original:] if coef.ndim == 2 else coef[comb.n_original:]
    out["answerers"][who] = {
        "test": test_acc,
        "questions": [{"question": q.instructions, "yes_rate": round(float((train_side[:, j] > 0.5).mean()), 3),
                       "weight": round(float(w), 3)} for j, (q, w) in enumerate(zip(qs, signed))]}
    print(f"{task} rep {rep} {variant}: {who} answers side questions, test {test_acc:.3f}", flush=True)

out["agreement"] = [round(float(a), 3) for a in (yes["jev"] == yes["luna"]).mean(0)]
for j, q in enumerate(out["answerers"]["jev"]["questions"]):
    l = out["answerers"]["luna"]["questions"][j]
    print(f"  agree {out['agreement'][j]:.2f}  yes jev {q['yes_rate']:.2f} luna {l['yes_rate']:.2f}  weight jev {q['weight']:+.2f} "
          f"luna {l['weight']:+.2f}  {q['question'][:90]}")
json.dump(out, open(os.path.join(ROOT, f"experiments/prompts/results/answerer_{task}.json"), "w"), indent=1)
