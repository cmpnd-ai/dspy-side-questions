"""One shared pool of side questions for a student with several decision fields (Choice or Score).

The student's fields are asked in one Jev call. GEPA searches over one list of side questions asked in the
same call. Each field gets its own LabelFit: its core answer plus every side question, with the
L1 penalty chosen per field by cross-validation (and fitted cuts for Score fields). A candidate's score on an
example is the mean of the fields' per-example scores. The teacher is SideQuestions' default teacher; its
question input lists every field's question.

experiments/cvss/shared.py is the Choice-only version this generalizes.
"""

import json
import random

import gepa
import numpy as np
from gepa.core.adapter import EvaluationBatch
from gepa.utils.stop_condition import MaxCandidateProposalsStopper

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.questions import dump_questions, parse_questions
from dspy_side_questions.reflection import llm_proposer
from label_fit import LabelFit


def level_of(core, value):
    """Score field: the level DSPy's default cuts give a continuous value."""
    return int(sum(value >= i + 0.5 for i in range(core.size - 1)))


class _SharedCore:
    """What the teacher sees as "their question": every field's question with its options."""

    def __init__(self, cores):
        self.kind = cores[0].kind
        self.instructions = ("They ask these questions about each item. Your questions serve all of them: "
                             + " ".join(f"({i + 1}) {q.instructions}" for i, q in enumerate(cores)))
        self.criteria = {q.name: {"question": q.instructions, "options": q.criteria} for q in cores}


class SharedAdapter:
    def __init__(self, prober, cores, fitset, teacher, max_questions, task_context, score_fns):
        """score_fns[name](examples, pred) -> per-example scores for that field's combiner output."""
        self.prober, self.cores, self.teacher = prober, cores, teacher
        self.max_questions, self.task_context = max_questions, task_context
        self.names = [q.name for q in cores]
        self.shared_core = _SharedCore(cores)
        self.subs = {q.name: LabelFit(prober, q, q.name, fitset, None, max_questions, None, seed=0, n_folds=5,
                                      score_fn=score_fns[q.name]) for q in cores}

    def questions(self, candidate):
        return parse_questions(candidate[COMPONENT], self.max_questions, reserved=set(self.names))

    def _shown(self, core, vec):
        if core.kind == "choice":
            return {str(l): round(float(p), 3) for l, p in zip(core.labels, vec)}
        return round(float((vec * np.arange(len(vec))).sum() / max(vec.sum(), 1e-9)), 2)

    def _final(self, core, pred_row):
        return str(core.labels[int(np.argmax(pred_row))]) if core.kind == "choice" else round(float(pred_row), 2)

    def evaluate(self, batch, candidate, capture_traces=False):
        per_field, finals = [], {}
        for name, sub in self.subs.items():
            _, _, core, _, pred = sub.run(batch, candidate)
            per_field.append(np.asarray(sub.score_fn(batch, pred), dtype=float))
            finals[name] = (core, pred, sub.labels(batch))
        scores = np.mean(per_field, axis=0)
        traces = None
        if capture_traces:
            qs = self.questions(candidate)
            side = self.prober.side_matrix(batch, qs)
            traces = []
            for i, ex in enumerate(batch):
                rows = {}
                for name, (core, pred, y) in finals.items():
                    q = self.subs[name].core
                    rows[name] = {"correct_answer": q.labels[int(y[i])] if q.kind == "choice" else float(y[i]),
                                  "reader_answer": self._shown(q, core[i]), "final_answer": self._final(q, pred[i])}
                traces.append({"item": self.prober.inputs_of(ex), "their_questions": rows,
                               "answers_to_your_questions": {q.name: round(float(side[i, j]), 3) for j, q in enumerate(qs)},
                               "score": round(float(scores[i]), 3)})
        return EvaluationBatch(outputs=[None] * len(batch), scores=scores.tolist(), trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {COMPONENT: sorted(eval_batch.trajectories or [], key=lambda t: t["score"])}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        current = self.questions(candidate)
        weights = (np.max([np.abs(sub.combiner(candidate).side_weights()) for sub in self.subs.values()], axis=0).tolist()
                   if current else [])
        proposed = self.teacher(self.shared_core, current, weights, list(reflective_dataset[COMPONENT]),
                                self.max_questions, task_context=self.task_context)
        return {COMPONENT: dump_questions(parse_questions(json.dumps(proposed), self.max_questions, reserved=set(self.names)))}


def search(sig, cores, train, val, score_fns, teacher_lm, jev, max_questions=15, proposals=3, minibatch=60, seed=0):
    """Run the shared-pool search. Returns (adapter, prober, best candidate, GEPA result, checkset)."""
    order = list(range(len(val)))
    random.Random(seed).shuffle(order)
    half = len(val) // 2
    checkset, searchset = [val[i] for i in order[:half]], [val[i] for i in order[half:]]
    base = sig
    for name in list(sig.output_fields)[1:]:
        base = base.delete(name)
    prober = Prober(DSPyDecisionBackend(base, jev), list(sig.input_fields))
    lines = [f"Task description: {sig.instructions}", "Input fields:"] + [f"- {k}" for k in sig.input_fields]
    adapter = SharedAdapter(prober, cores, train, llm_proposer(teacher_lm), max_questions, "\n".join(lines), score_fns)
    prober.answers(list(train) + list(val), cores)
    result = gepa.optimize(seed_candidate={COMPONENT: "[]"}, trainset=train, valset=searchset, adapter=adapter,
                           reflection_minibatch_size=min(minibatch, len(train)),
                           stop_callbacks=MaxCandidateProposalsStopper(proposals), seed=seed)
    return adapter, prober, result.best_candidate, result, checkset
