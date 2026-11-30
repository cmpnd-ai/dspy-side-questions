"""GEPA over two components: the core question and the side questions.

Usage: core_and_side.py <task> [rounds]    (task as in experiments/ablation; rounds default 3)

A candidate is {"side_questions": <JSON list>, "core_question": <text>}. Each GEPA proposal is one round:
1. side_questions: the usual teacher proposes side questions against the candidate's current core question.
2. core_question: the combiner is fitted on those new side questions, and the reflection model rewrites the
   core question from them and their weights, with the prompt of experiments/ablation/rewrite_core.py.
The proposal returns both components, so the next round's side questions see the rewritten core.
Each candidate is scored by refitting its combiner (core answer plus side questions) on train, as in
LabelFit. GEPA's Pareto selection picks parents and merge crosses components between lineages.
The best candidate is scored on the test set as the core alone (refitted) and the core with its side questions.
Results go to experiments/evolve/results/<task>.json.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from one_call import TASKS  # also loads API keys

import dspy
import gepa
import numpy as np
from gepa.utils.stop_condition import MaxCandidateProposalsStopper
from sklearn.metrics import cohen_kappa_score

from loaders import load_circl, load_ghostbuster
from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question, uncorrected
from dspy_side_questions.questions import Question
from dspy_side_questions.reflection import llm_proposer, task_context_from_signature
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type

LOADERS = {"opspam": TASKS["opspam"], "beemo_model": TASKS["beemo_model"],
           "learned_hands_consumer": TASKS["learned_hands_consumer"], "ghostbuster": load_ghostbuster, "circl": load_circl}
CORE = "core_question"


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


class CoreAndSideAdapter:
    """Delegates each candidate to a LabelFit built for its core question."""

    def __init__(self, base_core: Question, make_adapter, reflection_lm, task: str):
        self.base_core, self.make_adapter, self.task = base_core, make_adapter, task
        self.rewrite = dspy.Predict(RewriteCore)
        self.rewrite.set_lm(reflection_lm)
        self._subs: dict[str, LabelFit] = {}
        self.rewrites: list[dict] = []

    def core(self, candidate) -> Question:
        b = self.base_core
        return Question(b.name, candidate[CORE], b.kind, b.criteria)

    def sub(self, candidate) -> LabelFit:
        text = candidate[CORE]
        if text not in self._subs:
            self._subs[text] = self.make_adapter(self.core(candidate))
        return self._subs[text]

    def evaluate(self, batch, candidate, capture_traces=False):
        return self.sub(candidate).evaluate(batch, {COMPONENT: candidate[COMPONENT]}, capture_traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        traces = self.sub(candidate).make_reflective_dataset({COMPONENT: candidate[COMPONENT]}, eval_batch,
                                                             [COMPONENT])[COMPONENT]
        return {c: traces for c in components_to_update}

    def _rewrite(self, candidate) -> str:
        sub, side = self.sub(candidate), {COMPONENT: candidate[COMPONENT]}
        qs, comb = sub.questions(side), sub.combiner(side)
        coef = np.array(comb.coef)
        core = self.core(candidate)
        ordinal = core.kind == "score"
        weight = lambda j: float(coef[comb.n_original + j]) if ordinal else float(np.abs(coef[:, comb.n_original + j]).max())
        toward = lambda j: (("higher" if coef[comb.n_original + j] > 0 else "lower") + " level" if ordinal
                            else str(core.labels[int(np.argmax(coef[:, comb.n_original + j]))]))
        kept = sorted([j for j in range(len(qs)) if abs(weight(j)) > 1e-6], key=lambda j: -abs(weight(j)))
        if not kept:
            return candidate[CORE]
        lines = []
        for j in kept:
            lines.append(f"- {qs[j].instructions} (A yes points toward {toward(j)}; weight {abs(weight(j)):.2f}.)")
            for k, v in (qs[j].criteria or {}).items():
                lines.append(f"    {'Yes' if k == 'true' else 'No'} if: {v}")
        core_weight = abs(float(coef[0])) if ordinal else float(np.abs(coef[:, :comb.n_original]).max())
        core_text = f"{core.instructions} (weight {core_weight:.2f})"
        if core.criteria:
            core_text += f"\nAnswer options: {json.dumps(core.criteria)}"
        new = self.rewrite(task=self.task, core_question=core_text,
                           side_questions="\n".join(lines)).new_core_question.strip()
        self.rewrites.append({"from": core.instructions, "side_questions": lines, "to": new})
        return new

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        """One round: new side questions against the current core, then a core rewrite from them."""
        side = self.sub(candidate).propose_new_texts({COMPONENT: candidate[COMPONENT]},
                                                     {COMPONENT: reflective_dataset[COMPONENT]}, [COMPONENT])[COMPONENT]
        core = self._rewrite({CORE: candidate[CORE], COMPONENT: side})
        return {COMPONENT: side, CORE: core}


task = sys.argv[1]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sig, train, test = LOADERS[task]()
name = list(sig.output_fields)[0]
base_core = original_question(dspy.Predict(sig), name)
kind = decision_type(sig.output_fields[name])
ordinal = base_core.kind == "score"
jev = dspy.LM("typesafe:jev-latest")
teacher_lm = dspy.LM("openai/gpt-6.1-sol")
prober = Prober(DSPyDecisionBackend(sig, jev), list(sig.input_fields))

# Search on train; GEPA's valset is a held-out quarter of train, so the test set stays untouched.
order = np.random.default_rng(0).permutation(len(train))
n_val = len(train) // 4
searchval, fitset = [train[i] for i in order[:n_val]], [train[i] for i in order[n_val:]]


def per_example(example, pred):
    if ordinal:
        return 1 - ((getattr(pred, name).level - getattr(example, name)) / 3) ** 2
    return float(getattr(pred, name).value == getattr(example, name))


def make_adapter(core):
    def score_fn(examples, corrected):
        raw = prober.answers(examples, [core])[0]
        return [per_example(e, dspy.Prediction(**{name: decide(kind, core, {}, corrected[i], raw[i])}))
                for i, e in enumerate(examples)]
    return LabelFit(prober, core, name, fitset, llm_proposer(teacher_lm), 10, None, seed=0, n_folds=5,
                    score_fn=score_fn, task_context=task_context_from_signature(sig))


adapter = CoreAndSideAdapter(base_core, make_adapter, teacher_lm, sig.instructions)
seed = {COMPONENT: "[]", CORE: base_core.instructions}
t0 = time.time()
result = gepa.optimize(seed_candidate=seed, trainset=fitset, valset=searchval, adapter=adapter,
                       reflection_minibatch_size=min(60, len(fitset)), module_selector="all",
                       use_merge=True, stop_callbacks=MaxCandidateProposalsStopper(rounds), seed=0)
seconds = round(time.time() - t0)


def dataset_score(examples, sub, side_text):
    """Score of a candidate refitted on the fit set, on any examples."""
    qs, comb = sub.questions({COMPONENT: side_text}), sub.combiner({COMPONENT: side_text})
    core = prober.answers(examples, [sub.core])[0]
    corrected = comb.predict(core, prober.side_matrix(examples, qs))
    preds = [dspy.Prediction(**{name: decide(kind, sub.core, {}, corrected[i], core[i])}) for i in range(len(examples))]
    if ordinal:
        return cohen_kappa_score([getattr(e, name) for e in examples], [getattr(p, name).level for p in preds],
                                 weights="quadratic")
    return float(np.mean([getattr(p, name).value == getattr(e, name) for e, p in zip(examples, preds)]))


best = result.best_candidate
base_sub, best_sub = adapter.sub(seed), adapter.sub(best)
raw = prober.answers(test, [base_core])[0]
student = [dspy.Prediction(**{name: decide(kind, base_core, {}, uncorrected(base_core, raw[i]), raw[i])}) for i in range(len(test))]
scores = {
    "student": (cohen_kappa_score([getattr(e, name) for e in test], [getattr(p, name).level for p in student],
                                  weights="quadratic") if ordinal
                else float(np.mean([getattr(p, name).value == getattr(e, name) for e, p in zip(test, student)]))),
    "original_core_refit": dataset_score(test, base_sub, "[]"),
    "best_core_refit": dataset_score(test, best_sub, "[]"),
    "best_core_with_side": dataset_score(test, best_sub, best[COMPONENT]),
}
candidates = [{"core_question": c[CORE], "n_side": len(adapter.sub(c).questions({COMPONENT: c[COMPONENT]})),
               "val": float(v), "parents": p}
              for c, v, p in zip(result.candidates, result.val_aggregate_scores, result.parents)]

print(f"{task}: fit {len(fitset)}, search val {len(searchval)}, test {len(test)}; {rounds} rounds; {seconds}s; "
      f"{len(teacher_lm.history)} reflection calls")
for i, c in enumerate(candidates):
    print(f"  candidate {i}: val {c['val']:.3f}, parents {c['parents']}, {c['n_side']} side questions, "
          f"core {'(original)' if c['core_question'] == base_core.instructions else '(rewritten)'}")
for k, v in scores.items():
    print(f"  test {k:<20} {v:.3f}")
print(f"best core question:\n{best[CORE]}")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({"task": task, "rounds": rounds, "seconds": seconds, "scores": scores, "candidates": candidates,
           "best": best, "rewrites": adapter.rewrites},
          open(os.path.join(HERE, "results", f"{task}.json"), "w"), indent=1, default=str)
