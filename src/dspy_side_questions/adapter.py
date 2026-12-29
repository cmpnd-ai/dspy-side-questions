"""The GEPA adapter: GEPA searches over one shared list of side questions."""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
from gepa.core.adapter import EvaluationBatch

from dspy_side_questions.callbacks import _CallbackList
from dspy_side_questions.fitting import FieldFit
from dspy_side_questions.questions import Question, dump_questions, parse_questions
from dspy_side_questions.reflection import QuestionsProposer, example_record, field_record

COMPONENT = "side_questions"


class SideQuestionsAdapter:
    """A candidate is {"side_questions": <JSON list>}, shared by every output field.

    Each field has its own FieldFit, so each fits its own combiner and penalty over its original answer
    and every side question. judge(examples, preds) scores the joint prediction, where preds maps each
    field name to its combiner output, and returns (scores, feedback) with feedback None or one text per
    example. The original questions and the candidate's side questions are fetched together, one
    request per example.
    """

    def __init__(self, fields: list[FieldFit], judge: Callable, questions_proposer: QuestionsProposer,
                 max_questions: int, task_context: str = "", callbacks: _CallbackList | None = None):
        self.fields = {f.original.name: f for f in fields}
        self.originals = [f.original for f in fields]
        self.judge, self.questions_proposer = judge, questions_proposer
        self.max_questions, self.task_context = max_questions, task_context
        self._callbacks = callbacks if callbacks is not None else _CallbackList()
        self.prober = fields[0].prober
        self.fitset = fields[0].fitset

    def questions(self, candidate) -> list[Question]:
        return next(iter(self.fields.values())).questions(candidate[COMPONENT])

    def combiner(self, name: str, candidate):
        return self.fields[name].combiner(candidate[COMPONENT])

    def prefetch(self, examples, candidate):
        self.prober.answers(examples, self.originals + self.questions(candidate))

    def run(self, examples, candidate):
        """Each field's FieldRun. Fit-set examples get cross-fitted predictions."""
        self.prefetch(list(self.fitset) + list(examples), candidate)
        return {name: f.run(examples, candidate[COMPONENT]) for name, f in self.fields.items()}

    def side_weights(self, candidate) -> list[float]:
        """Per side question, the largest absolute weight any field gives it."""
        weights = [np.abs(f.combiner(candidate[COMPONENT]).side_weights()) for f in self.fields.values()]
        return np.max(weights, axis=0).tolist() if self.questions(candidate) else []

    # --- GEPA protocol ---

    def get_adapter_state(self) -> dict:
        """Saved in GEPA's checkpoint at the start of each round: every decision-model answer so far."""
        return self.prober.snapshot()

    def set_adapter_state(self, state: dict) -> None:
        self.prober.restore(state)

    def evaluate(self, batch, candidate, capture_traces=False):
        runs = self.run(batch, candidate)
        scores, feedback = self.judge(batch, {n: r.prediction for n, r in runs.items()})
        scores = np.asarray(scores, dtype=float)
        feedback = feedback or [None] * len(batch)
        traces = None
        if capture_traces:
            qs = self.questions(candidate)
            side = self.prober.side_matrix(batch, qs, self.originals)
            best = {n: f.labels(batch) for n, f in self.fields.items()}
            traces = []
            for i, ex in enumerate(batch):
                item = self.prober.inputs_of(ex)
                rows = {n: field_record(self.fields[n].original, item, qs, r.original[i], side[i], r.prediction[i],
                                        best[n][i], scores[i], feedback[i])
                        for n, r in runs.items()}
                traces.append(example_record(rows, feedback[i]))
        outputs = [{n: np.asarray(r.prediction[i]).tolist() for n, r in runs.items()} for i in range(len(batch))]
        return EvaluationBatch(outputs=outputs, scores=scores.tolist(), trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        """The whole minibatch, worst first."""
        return {COMPONENT: sorted(eval_batch.trajectories or [], key=lambda t: t["score"])}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        original = self.originals[0] if len(self.originals) == 1 else self.originals
        with self._callbacks.phase("reflection"):
            proposed = self.questions_proposer(original, self.questions(candidate), self.side_weights(candidate),
                                                 list(reflective_dataset[COMPONENT]), self.max_questions,
                                                 task_context=self.task_context)
        questions = parse_questions(json.dumps(proposed), self.max_questions, reserved=set(self.fields))
        return {COMPONENT: dump_questions(questions)}
