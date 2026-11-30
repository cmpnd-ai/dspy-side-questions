"""Asking a decision model any set of questions about an example, with answers cached per question."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Protocol

import dspy
import numpy as np

from dspy_side_questions.decisions import answer_vector, with_questions
from dspy_side_questions.questions import Question


class DecisionBackend(Protocol):
    calls: int

    def ask(self, inputs: dict[str, Any], questions: list[Question]) -> dict[str, list[float]]:
        """Ask every question about one example in one request; return an answer vector per question name."""


class DSPyDecisionBackend:
    """Asks questions through a dspy.Predict, so requests match the optimized program's.

    The student's signature, without its output fields, gives the instructions and inputs. Each
    question becomes one decision output field of a single Predict call. The student's demos go
    with every request.
    """

    def __init__(self, signature, lm, demos=()):
        self.base = signature
        for name in list(signature.output_fields):
            self.base = self.base.delete(name)
        self.lm = lm
        self.demos = list(demos)
        self.calls = 0
        self._lock = threading.Lock()

    def ask(self, inputs, questions):
        predict = dspy.Predict(with_questions(self.base, questions))
        predict.set_lm(self.lm)
        result = predict(demos=self.demos, **inputs)
        with self._lock:
            self.calls += 1
        return {q.name: answer_vector(q, getattr(result, q.name)) for q in questions}


def example_id(inputs: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


class Prober:
    """Caches answers per (example, question).

    Decision models answer each question independently, so a cached answer stays valid when the other
    questions in a candidate change. Only missing answers are requested, one request per example.
    """

    def __init__(self, backend: DecisionBackend, inputs: list[str] | Callable[[Any], dict[str, Any]],
                 workers: int = 8):
        """inputs: the input field names to read from each example, or a function that returns an
        example's inputs."""
        self.backend = backend
        self.inputs = inputs
        self.workers = workers
        self.cache: dict[tuple[str, str], list[float]] = {}

    def inputs_of(self, example) -> dict[str, Any]:
        if callable(self.inputs):
            return self.inputs(example)
        return {k: example[k] for k in self.inputs}

    def answers(self, examples, questions: list[Question]) -> list[np.ndarray]:
        """One (n_examples, q.size) array per question. Missing answers are fetched in parallel."""
        out = [np.zeros((len(examples), q.size)) for q in questions]
        todo = {}
        for ex in examples:
            inputs = self.inputs_of(ex)
            eid = example_id(inputs)
            missing = [q for q in questions if (eid, q.key()) not in self.cache]
            if missing and eid not in todo:
                todo[eid] = (inputs, missing)

        def fetch(item):
            eid, (inputs, missing) = item
            return eid, missing, self.backend.ask(inputs, missing)

        if todo:
            with ThreadPoolExecutor(max(1, self.workers)) as pool:
                for eid, missing, got in pool.map(fetch, todo.items()):
                    for q in missing:
                        self.cache[(eid, q.key())] = list(got[q.name])
        for i, ex in enumerate(examples):
            eid = example_id(self.inputs_of(ex))
            for j, q in enumerate(questions):
                out[j][i] = self.cache[(eid, q.key())]
        return out

    def side_matrix(self, examples, questions: list[Question]) -> np.ndarray:
        if not questions:
            return np.zeros((len(examples), 0))
        return np.column_stack([a[:, 0] for a in self.answers(examples, questions)])
