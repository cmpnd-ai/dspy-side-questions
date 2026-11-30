"""The optimized program: SideQuestionsPredict, and placing it inside the student."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict
from typing import Any

import dspy
import numpy as np
from dspy.adapters.types.decision import decision_type
from dspy.predict.parameter import Parameter
from dspy.signatures.signature import ensure_signature

from dspy_side_questions.combiner import Combiner
from dspy_side_questions.decisions import (answer_vector, decide, decision_config, decision_fields,
                                           is_decision_signature, original_question, uncorrected,
                                           with_questions)
from dspy_side_questions.questions import Question


class SideQuestionsPredict(dspy.Module, Parameter):
    """A drop-in replacement for a decision Predict with one or more decision output fields.

    One request asks every original question and every side question. Each field with a fitted combiner
    turns its original answer and the side answers into its decision; a field without one keeps the
    model's answer. Decisions come back with the signature's own types. With no questions and no
    combiners it behaves like dspy.Predict(signature). The inner Predict, `ask`, holds the expanded
    signature and each field's decision parameters.

    combiners maps field names to Combiners. A single Combiner is accepted for a one-field signature.
    Like Predict, it is a Parameter, so a module that holds it saves and loads its questions and combiners.
    """

    def __init__(self, signature, questions=(), combiners: dict[str, Combiner | None] | Combiner | None = None):
        super().__init__()
        self.signature = ensure_signature(signature)
        self.fields = decision_fields(self.signature)
        predict = dspy.Predict(self.signature)
        self.originals = {name: original_question(predict, name) for name in self.fields}
        self.questions = list(questions)
        self.combiners = self._as_dict(combiners)
        self._build()

    def _as_dict(self, combiners) -> dict[str, Combiner | None]:
        if isinstance(combiners, Combiner):
            if len(self.fields) != 1:
                raise ValueError("Pass a dict of combiners for a signature with several output fields.")
            combiners = {self.fields[0]: combiners}
        combiners = dict(combiners or {})
        unknown = set(combiners) - set(self.fields)
        if unknown:
            raise ValueError(f"Combiners for unknown fields: {sorted(unknown)}.")
        return {name: combiners.get(name) for name in self.fields}

    @property
    def combiner(self) -> Combiner | None:
        """The combiner of a one-field program."""
        if len(self.fields) != 1:
            raise AttributeError("This program has several fields; use .combiners.")
        return self.combiners[self.fields[0]]

    def _build(self):
        self.ask = dspy.Predict(with_questions(self.signature, self.questions))

    def forward(self, **inputs):
        result = self.ask(**inputs)
        side = np.array([[getattr(result, q.name).probability for q in self.questions]]).reshape(1, -1)
        out = {}
        for name in self.fields:
            original, comb = self.originals[name], self.combiners[name]
            raw = np.array(answer_vector(original, getattr(result, name)))
            if comb is None:
                corrected = uncorrected(original, raw)
            else:
                corrected = comb.predict(raw[None, :], side if comb.n_side else np.zeros((1, 0)))[0]
            kind = decision_type(self.signature.output_fields[name])
            out[name] = decide(kind, original, decision_config(self.ask, name), corrected, raw)
        return dspy.Prediction(**out)

    def dump_state(self, json_mode=True):
        return {"questions": [asdict(q) for q in self.questions],
                "combiners": {n: asdict(c) if c else None for n, c in self.combiners.items()},
                "ask": self.ask.dump_state(json_mode=json_mode)}

    def load_state(self, state, *, allow_unsafe_lm_state=False):
        """Rebuild the expanded Predict from the saved questions, then load its state."""
        self.questions = [Question(**q) for q in state.get("questions", [])]
        if "combiners" in state:
            saved = {n: Combiner.from_dict(c) if c else None for n, c in state["combiners"].items()}
        else:  # files saved by 0.1 hold one "combiner"
            saved = Combiner.from_dict(state["combiner"]) if state.get("combiner") else None
        self.combiners = self._as_dict(saved)
        lm = self.ask.lm
        self._build()
        self.ask.load_state(state["ask"], allow_unsafe_lm_state=allow_unsafe_lm_state)
        self.ask.lm = self.ask.lm or lm
        return self


# --- the student's Predict, found and replaced ---

_PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def set_path(module, path: str, value) -> None:
    """Replace the attribute at a named_parameters path, such as "classify" or "steps[0].classify"."""
    parts = _PATH_PART.findall(path)
    obj = module
    for name, index in parts[:-1]:
        obj = getattr(obj, name) if name else obj[int(index)]
    name, index = parts[-1]
    if name:
        setattr(obj, name, value)
    else:
        obj[int(index)] = value


def find_predict(student) -> tuple[str, Any]:
    """The student's decision Predict and its named_parameters path ("self" for a bare Predict).

    A decision Predict has only Noul, Choice or Score outputs. The student may hold other Predicts,
    which run unchanged."""
    if isinstance(student, dspy.Predict):
        return "self", student
    found = [(path, p) for path, p in student.named_predictors() if is_decision_signature(p.signature)]
    if len(found) != 1:
        raise ValueError(f"Side questions support a program with exactly one decision Predict, whose outputs are "
                         f"all Noul, Choice or Score. This program has {len(found)}.")
    return found[0]


def replace_predict(student, path: str, replacement):
    """A copy of the student with the Predict at `path` replaced; the replacement itself for a bare Predict."""
    if path == "self":
        return replacement
    program = student.deepcopy()
    set_path(program, path, replacement)
    return program


def with_side_questions(student):
    """A copy of `student` with its decision Predict replaced by an empty SideQuestionsPredict.

    Call `load` on the result to restore a program that SideQuestions compiled from the same student.
    """
    path, predict = find_predict(student)
    replacement = SideQuestionsPredict(predict.signature)
    replacement.ask.lm = predict.lm
    return replace_predict(student, path, replacement)


class _FixedPredict:
    """Stands in for the student's Predict while the optimizer scores known predictions."""

    def __init__(self):
        self.local = threading.local()

    def __call__(self, *args, **kwargs):
        return self.local.prediction


class _Captured(BaseException):
    """Carries the Predict's inputs out of the student's forward. A BaseException, so a forward that
    catches Exception does not swallow it."""

    def __init__(self, inputs):
        self.inputs = inputs


class _CapturePredict:
    def __call__(self, *args, **kwargs):
        raise _Captured(kwargs)


class InputCapture:
    """The inputs the student's forward passes to its Predict, for each example.

    Runs the forward on example.inputs() and stops it at the Predict call, so the optimizer asks its
    questions about what the Predict would actually see. Results are cached per example."""

    def __init__(self, student, path: str, input_fields: list[str]):
        self.program = replace_predict(student, path, _CapturePredict())
        self.fields = input_fields
        self.cache: dict[str, dict[str, Any]] = {}

    def __call__(self, example) -> dict[str, Any]:
        from dspy_side_questions.backend import example_id

        key = example_id(example.inputs().toDict())
        if key not in self.cache:
            try:
                self.program(**example.inputs())
            except _Captured as captured:
                missing = [k for k in self.fields if k not in captured.inputs]
                if missing:
                    raise ValueError(f"The student's forward called its Predict without {missing}.") from None
                self.cache[key] = {k: captured.inputs[k] for k in self.fields}
            else:
                raise ValueError("The student's forward returned without calling its Predict.")
        return self.cache[key]


class ProgramRunner:
    """Runs the student's own forward with its Predict's output fixed, so the metric sees what the
    student would return. For a bare Predict, the output is the prediction itself."""

    def __init__(self, student, path: str):
        self.fixed = None
        if path != "self":
            self.fixed = _FixedPredict()
            self.program = replace_predict(student, path, self.fixed)

    def __call__(self, example, prediction):
        if self.fixed is None:
            return prediction
        self.fixed.local.prediction = prediction
        return self.program(**example.inputs())
