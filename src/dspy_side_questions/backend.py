"""Asking a decision model any set of questions about an example, with answers cached per request."""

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
    """Caches answers per (example, question list).

    A request asks one list of questions about one example. An answer is reused only for the same list,
    because a general LLM writes every field in one generation and the other questions in the request
    can change its answer. The original questions asked alone are what the student sees; asked with
    side questions, they are what a SideQuestionsPredict sees.
    """

    def __init__(self, backend: DecisionBackend, inputs: list[str] | Callable[[Any], dict[str, Any]],
                 workers: int = 8):
        """inputs: the input field names to read from each example, or a function that returns an
        example's inputs."""
        self.backend = backend
        self.inputs = inputs
        self.workers = workers
        self.cache: dict[tuple[str, tuple[str, ...]], dict[str, list[float]]] = {}

    def inputs_of(self, example) -> dict[str, Any]:
        if callable(self.inputs):
            return self.inputs(example)
        return {k: example[k] for k in self.inputs}

    def answers(self, examples, questions: list[Question]) -> list[np.ndarray]:
        """One (n_examples, q.size) array per question, all asked in one request per example. Missing
        requests are fetched in parallel."""
        key = tuple(q.key() for q in questions)
        ids, todo = [], {}
        for ex in examples:
            inputs = self.inputs_of(ex)
            eid = example_id(inputs)
            ids.append(eid)
            if (eid, key) not in self.cache:
                todo.setdefault(eid, inputs)

        def fetch(item):
            eid, inputs = item
            return eid, self.backend.ask(inputs, questions)

        if todo:
            with ThreadPoolExecutor(max(1, self.workers)) as pool:
                for eid, got in pool.map(fetch, todo.items()):
                    self.cache[(eid, key)] = {q.key(): list(got[q.name]) for q in questions}
        out = [np.zeros((len(examples), q.size)) for q in questions]
        for i, eid in enumerate(ids):
            for j, q in enumerate(questions):
                out[j][i] = self.cache[(eid, key)][q.key()]
        return out

    def side_matrix(self, examples, questions: list[Question], originals: list[Question] = ()) -> np.ndarray:
        """The side questions' answers, asked in one request after the original questions."""
        if not questions:
            return np.zeros((len(examples), 0))
        originals = list(originals)
        asked = self.answers(examples, originals + list(questions))[len(originals):]
        return np.column_stack([a[:, 0] for a in asked])
