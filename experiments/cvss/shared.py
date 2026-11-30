"""One shared pool of side questions for all eight CVSS metrics.

Usage: shared.py [max_questions] [seed]    (defaults 15 and 0)

seed sets GEPA's minibatch sampling, so reruns with other seeds measure the spread between searches.
The split stays fixed. Seed 0 writes max<n>.json; other seeds write max<n>_seed<seed>.json.

The student asks the eight metric questions in one Jev call. GEPA searches over one list of side questions
asked in the same call. Each metric gets its own combiner: its core answer plus every side question, with the
L1 penalty chosen per metric by cross-validation, so each metric keeps the side questions that help it.
A candidate's score on an example is the mean accuracy over the eight metrics.
The teacher is SideQuestions' default teacher; its "question" input lists all eight metric questions.
Split, wording, metric and GEPA budget match run_user.py: 400 train, 200 val (half search, half check),
210 test, three proposals, minibatch 60. After the search, each metric picks the plain answer, its refitted
core or its side-question combiner by accuracy on the check set, as SideQuestions.compile does for one field.
Results go to experiments/cvss/results/shared/.
"""

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "probes"))
sys.path.insert(0, os.path.join(EXP, "prompts"))
sys.path.insert(0, EXP)
from probe import CVSS_QUESTIONS  # also loads API keys

import dspy
import gepa
import numpy as np
import pandas as pd
from gepa.core.adapter import EvaluationBatch
from gepa.utils.stop_condition import MaxCandidateProposalsStopper
from sklearn.metrics import f1_score

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import dump_questions, parse_questions
from dspy_side_questions.reflection import llm_proposer
from label_fit import LabelFit

INSTRUCTIONS = "Rate the CVSS v3.1 base metrics of a software vulnerability from its description."
CORES = list(CVSS_QUESTIONS)
NAMES = [q.name for q in CORES]


class SharedAdapter:
    """GEPA adapter: one side-question list, one LabelFit per metric for fitting and scoring."""

    def __init__(self, prober, fitset, teacher, max_questions, task_context):
        self.prober, self.teacher, self.max_questions, self.task_context = prober, teacher, max_questions, task_context
        self.subs = {q.name: LabelFit(prober, q, q.name, fitset, None, max_questions, None, seed=0, n_folds=5)
                     for q in CORES}

    def questions(self, candidate):
        return parse_questions(candidate[COMPONENT], self.max_questions, reserved=set(NAMES))

    def evaluate(self, batch, candidate, capture_traces=False):
        per_metric, finals = [], {}
        for name, sub in self.subs.items():
            _, _, core, _, pred = sub.run(batch, candidate)
            y = sub.labels(batch)
            per_metric.append((pred.argmax(1) == y).astype(float))
            finals[name] = (core, pred, y)
        scores = np.mean(per_metric, axis=0)
        traces = None
        if capture_traces:
            qs = self.questions(candidate)
            side = self.prober.side_matrix(batch, qs)
            traces = []
            for i, ex in enumerate(batch):
                rows = {}
                for name, (core, pred, y) in finals.items():
                    labels = self.subs[name].core.labels
                    rows[name] = {"correct_answer": labels[int(y[i])],
                                  "reader_answer": {l: round(float(p), 3) for l, p in zip(labels, core[i])},
                                  "final_answer": labels[int(pred[i].argmax())]}
                traces.append({"item": self.prober.inputs_of(ex), "their_questions": rows,
                               "answers_to_your_questions": {q.name: round(float(side[i, j]), 3) for j, q in enumerate(qs)},
                               "score": round(float(scores[i]), 3)})
        return EvaluationBatch(outputs=[None] * len(batch), scores=scores.tolist(), trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {COMPONENT: sorted(eval_batch.trajectories or [], key=lambda t: t["score"])}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        current = self.questions(candidate)
        weights = np.max([sub.combiner(candidate).side_weights() for sub in self.subs.values()], axis=0).tolist() \
            if current else []
        proposed = self.teacher(SHARED_CORE, current, weights, list(reflective_dataset[COMPONENT]),
                                self.max_questions, task_context=self.task_context)
        return {COMPONENT: dump_questions(parse_questions(json.dumps(proposed), self.max_questions, reserved=set(NAMES)))}


class _SharedCore:
    """What the teacher sees as "their question": the eight metric questions with their options."""
    kind = "choice"
    instructions = ("They ask these questions about each item. Your questions serve all of them: "
                    + " ".join(f"({i + 1}) {q.instructions}" for i, q in enumerate(CORES)))
    criteria = {q.name: {"question": q.instructions, "options": q.criteria} for q in CORES}


SHARED_CORE = _SharedCore()

max_questions = int(sys.argv[1]) if len(sys.argv) > 1 else 15
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rows = pd.read_csv(os.path.join(EXP, "data/cvss/vectors.csv"))
ex = lambda r: dspy.Example(description=r.description, **{n: getattr(r, n) for n in NAMES}).with_inputs("description")
split = {p: [ex(r) for r in rows.itertuples() if r.part == p] for p in ("train", "val", "test")}
train, val, test = split["train"], split["val"], split["test"]
order = list(range(len(val)))
random.Random(0).shuffle(order)
checkset, searchset = [val[i] for i in order[:100]], [val[i] for i in order[100:]]

jev = dspy.LM("typesafe:jev-latest")
sig = dspy.Signature({"description": (str, dspy.InputField()),
                      NAMES[0]: (annotation(CORES[0]), dspy.OutputField(desc=CORES[0].instructions))},
                     INSTRUCTIONS)
prober = Prober(DSPyDecisionBackend(sig, jev), ["description"])
teacher_lm = dspy.LM("openai/gpt-6.1-sol")
task_context = f"Task description: {INSTRUCTIONS}\nInput fields:\n- description"
adapter = SharedAdapter(prober, train, llm_proposer(teacher_lm), max_questions, task_context)

t0 = time.time()
prober.answers(train + val + test, CORES)  # all eight core answers, one call per item
result = gepa.optimize(seed_candidate={COMPONENT: "[]"}, trainset=train, valset=searchset, adapter=adapter,
                       reflection_minibatch_size=60, stop_callbacks=MaxCandidateProposalsStopper(3), seed=seed)
seconds = round(time.time() - t0)

best = result.best_candidate
pool = adapter.questions(best)


def predict(name, choice, examples):
    """Class index per example for one metric under one arm."""
    sub = adapter.subs[name]
    core = prober.answers(examples, [sub.core])[0]
    if choice == "plain":
        return core.argmax(1)
    cand = {COMPONENT: "[]"} if choice == "refit" else best
    qs = adapter.questions(cand)
    return sub.combiner(cand).predict(core, prober.side_matrix(examples, qs)).argmax(1)


chosen, kept = {}, set()
for name, sub in adapter.subs.items():
    y = sub.labels(checkset)
    check = {c: float((predict(name, c, checkset) == y).mean()) for c in ("plain", "refit", "side")}
    chosen[name] = max(("plain", "refit", "side"), key=lambda c: check[c])  # ties keep the simpler arm
    if chosen[name] == "side":
        w = sub.combiner(best).side_weights()
        kept |= {pool[j].name for j in range(len(pool)) if abs(w[j]) > 1e-6}
    chosen[name] = (chosen[name], check)

separate = {n: json.load(open(os.path.join(HERE, f"results/reanchor/{n}.json")))["scores"] for n in NAMES}
print(f"shared pool: max {max_questions}; {len(pool)} proposed, {len(kept)} used by some metric; {seconds}s; "
      f"{len(teacher_lm.history)} teacher calls; val scores {[round(v, 3) for v in result.val_aggregate_scores]}")
out = {"max_questions": max_questions, "seed": seed, "seconds": seconds, "pool": [q.to_side_json() for q in pool],
       "kept": sorted(kept), "metrics": {}}
for name, sub in adapter.subs.items():
    y = sub.labels(test)
    p = predict(name, chosen[name][0], test)
    shared = {"accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro"))}
    w = sub.combiner(best).side_weights()
    used = [pool[j].name for j in range(len(pool)) if abs(w[j]) > 1e-6] if chosen[name][0] == "side" else []
    out["metrics"][name] = {"chosen": chosen[name][0], "check": chosen[name][1], "shared": shared,
                            "separate": separate[name], "questions_used": used}
    s = separate[name]
    print(f"  {name:<20} {chosen[name][0]:<6} plain {s['plain']['accuracy']:.3f}  reanchor {s['reanchor']['accuracy']:.3f}  "
          f"separate {s['side_questions']['accuracy']:.3f}  shared {shared['accuracy']:.3f}  "
          f"(F1 {s['side_questions']['macro_f1']:.3f} -> {shared['macro_f1']:.3f})  {len(used)} questions")
for q in pool:
    users = [n for n in NAMES if q.name in out["metrics"][n]["questions_used"]]
    print(f"  [{', '.join(users) or 'unused'}] {q.instructions}")

# Cost and latency: one call with the eight metrics, with and without the kept side questions.
plain_lm, shared_lm = dspy.LM("typesafe:jev-latest", cache=False), dspy.LM("typesafe:jev-latest", cache=False)
runs = {"plain": (DSPyDecisionBackend(sig, plain_lm), CORES, plain_lm),
        "shared": (DSPyDecisionBackend(sig, shared_lm), CORES + [q for q in pool if q.name in kept], shared_lm)}
timing = {k: [] for k in runs}
for i, e in enumerate(test[:41]):
    for k in (list(runs) if i % 2 == 0 else list(runs)[::-1]):
        backend, qs, lm = runs[k]
        t = time.perf_counter()
        backend.ask({"description": e.description}, qs)
        timing[k].append((time.perf_counter() - t, lm.history[-1].get("cost") or 0.0))
cost = {k: {"questions": len(runs[k][1]), "median_seconds": float(np.median([s for s, _ in v[1:]])),
            "cost_usd": float(np.mean([c for _, c in v[1:]]))} for k, v in timing.items()}
cost["ratio"] = {m: round(cost["shared"][m] / cost["plain"][m], 2) for m in ("median_seconds", "cost_usd")}
out["cost"] = cost
print(f"  one call: plain {cost['plain']['questions']} questions, shared {cost['shared']['questions']} questions; "
      f"{cost['ratio']['cost_usd']}x cost, {cost['ratio']['median_seconds']}x time")
os.makedirs(os.path.join(HERE, "results/shared"), exist_ok=True)
suffix = "" if seed == 0 else f"_seed{seed}"
json.dump(out, open(os.path.join(HERE, f"results/shared/max{max_questions}{suffix}.json"), "w"), indent=1, default=str)
