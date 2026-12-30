"""Asking a decision model any set of questions about an example, with answers cached per request."""

from __future__ import annotations

import contextvars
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

    def __init__(self, signature, lm, demos=(), on_probe: Callable[[dict[str, Any]], None] | None = None):
        self.base = signature
        for name in list(signature.output_fields):
            self.base = self.base.delete(name)
        self.lm = lm
        self.demos = list(demos)
        self.on_probe = on_probe
        self.calls = 0
        self._lock = threading.Lock()
        self._predicts: dict[tuple, dspy.Predict] = {}

    def _predict(self, questions) -> dspy.Predict:
        """The Predict for a question list, built once per list."""
        key = tuple((q.name, q.key()) for q in questions)
        if key not in self._predicts:
            predict = dspy.Predict(with_questions(self.base, questions))
            predict.set_lm(self.lm)
            self._predicts[key] = predict
        return self._predicts[key]

    def ask(self, inputs, questions):
        result = self._predict(questions)(demos=self.demos, **inputs)
        with self._lock:
            self.calls += 1
        if self.on_probe is not None:
            self.on_probe({
                "example_id": example_id(inputs),
                "question_key": Prober.request_key(questions),
                "inputs": inputs,
                "questions": list(questions),
                "prediction": result,
            })
        return {q.name: answer_vector(q, getattr(result, q.name)) for q in questions}


def map_in_context(fn: Callable, items, workers: int) -> list:
    """fn over items on a thread pool. Each call runs in a copy of the caller's context, so settings
    from dspy.context (callbacks, track_usage, the LM) reach the worker threads."""
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(lambda item: context.copy().run(fn, item), items))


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
        self.log = None
        self._resolved: dict[int, tuple[Any, str, dict[str, Any], str]] = {}

    def snapshot(self) -> dict:
        """The cached answers, grouped by question list so each question's text is stored once per list."""
        grouped: dict[tuple[str, ...], dict[str, list]] = {}
        for (eid, key), answers in list(self.cache.items()):
            grouped.setdefault(key, {})[eid] = [answers[k] for k in key]
        return {"answers": grouped}

    def restore(self, snapshot: dict) -> int:
        """Add the answers in a snapshot to the cache. Returns how many requests it held."""
        n = 0
        for key, by_example in snapshot.get("answers", {}).items():
            for eid, vectors in by_example.items():
                self.cache[(eid, key)] = dict(zip(key, vectors))
                n += 1
        return n

    def resolve(self, examples) -> list[tuple[str, dict[str, Any]]]:
        """(request id, inputs) per example, worked out once per example object. The request id names
        the inputs alone, because the model's answers depend on nothing else. An inputs function runs
        on the thread pool, because it may call the student's forward."""
        missing = list({id(ex): ex for ex in examples if id(ex) not in self._resolved}.values())
        if missing:
            if callable(self.inputs):
                found = map_in_context(self.inputs, missing, self.workers)
            else:
                found = [{k: ex[k] for k in self.inputs} for ex in missing]
            for ex, inputs in zip(missing, found):
                # Holding the example keeps its id() from being reused.
                whole = ex.toDict() if hasattr(ex, "toDict") else {"example": ex}
                self._resolved[id(ex)] = (ex, example_id(inputs), inputs, example_id(whole))
        return [self._resolved[id(ex)][1:3] for ex in examples]

    def ids(self, examples) -> list[str]:
        """An id per example that names all of its fields. Metric scores and cross-fitted predictions
        are keyed by it, so examples with the same inputs and different labels stay apart."""
        self.resolve(examples)
        return [self._resolved[id(ex)][3] for ex in examples]

    @staticmethod
    def request_key(questions: list[Question]) -> tuple[str, ...]:
        """Cache key for one question list, matching the key sent to ``on_probe``."""
        return tuple(q.key() for q in questions)

    def example_id_of(self, example) -> str:
        """Request id for one example's inputs, matching ``example_id`` sent to ``on_probe``."""
        return self.resolve([example])[0][0]

    def inputs_of(self, example) -> dict[str, Any]:
        return self.resolve([example])[0][1]

    def answers(self, examples, questions: list[Question]) -> list[np.ndarray]:
        """One (n_examples, q.size) array per question, all asked in one request per example. Missing
        requests are fetched in parallel. When a request fails, the error is raised and no new requests
        start; every answer that arrived stays cached."""
        key = self.request_key(questions)
        ids, todo = [], {}
        for eid, inputs in self.resolve(examples):
            ids.append(eid)
            if (eid, key) not in self.cache:
                todo.setdefault(eid, inputs)

        def fetch(item):
            eid, inputs = item
            got = self.backend.ask(inputs, questions)
            self.cache[(eid, key)] = {q.key(): [float(v) for v in got[q.name]] for q in questions}

        if todo:
            if self.log is not None:
                self.log.event("ask", f"Asking the decision model {len(todo)} requests of {len(questions)} questions.",
                               requests=len(todo), questions=len(questions))
            map_in_context(fetch, list(todo.items()), self.workers)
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
