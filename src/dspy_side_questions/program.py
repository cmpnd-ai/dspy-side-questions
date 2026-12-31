"""The optimized program: SideQuestionsPredict, and placing it inside the student."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import warnings
from dataclasses import asdict
from typing import Any

import dspy
import numpy as np
from dspy.adapters.decision import resolve_adapter
from dspy.adapters.types.decision import decision_type
from dspy.predict.predict import _get_adapter

from dspy_side_questions.combiner import Combiner
from dspy_side_questions.decisions import (answer_vector, decide, decision_config, decision_fields,
                                           is_decision_signature, original_question, uncorrected,
                                           with_questions)
from dspy_side_questions.questions import Question


class SideQuestionsPredict(dspy.Predict):
    """A drop-in replacement for a decision Predict with one or more decision output fields.

    One request asks every original question and every side question. Each field with a fitted combiner
    turns its original answer and the side answers into its decision; a field without one keeps the
    model's answer. Decisions come back with the signature's own types. With no questions and no
    combiners it behaves like dspy.Predict(signature).

    It is a Predict: `signature` stays the student's signature, and `lm`, `demos`, `config` and `fields`
    (each field's decision parameters) work as they do there. The side questions join the signature
    only for the request.

    combiners maps field names to Combiners. A single Combiner is accepted for a one-field signature.

    fitted_on is the prompt_id() the combiners were fitted on. The program warns when its instructions,
    questions or demos no longer match, because the weights then describe another prompt.
    """

    def __init__(self, signature, questions=(), combiners: dict[str, Combiner | None] | Combiner | None = None,
                 callbacks=None, **config):
        super().__init__(signature, callbacks=callbacks, **config)
        self.questions = list(questions)
        self.combiners = self._as_dict(combiners)
        self.fitted_on: str | None = None
        self._expansion = None

    @property
    def originals(self) -> dict[str, Question]:
        """The original question of each decision field, by field name."""
        return {name: original_question(self, name) for name in decision_fields(self.signature)}

    @property
    def field_names(self) -> list[str]:
        """The decision output fields, in signature order. `fields` holds their decision parameters."""
        return decision_fields(self.signature)

    @property
    def ask(self) -> "SideQuestionsPredict":
        """Deprecated: 0.1 kept the LM, demos and decision parameters on an inner Predict named `ask`."""
        warnings.warn("SideQuestionsPredict.ask is deprecated. The program is itself the Predict: use "
                      "program.lm, program.demos and program.fields.", DeprecationWarning, stacklevel=2)
        return self

    def _as_dict(self, combiners) -> dict[str, Combiner | None]:
        names = self.field_names
        if isinstance(combiners, Combiner):
            if len(names) != 1:
                raise ValueError("Pass a dict of combiners for a signature with several output fields.")
            combiners = {names[0]: combiners}
        combiners = dict(combiners or {})
        unknown = set(combiners) - set(names)
        if unknown:
            raise ValueError(f"Combiners for unknown fields: {sorted(unknown)}.")
        return {name: combiners.get(name) for name in names}

    @property
    def combiner(self) -> Combiner | None:
        """The combiner of a one-field program."""
        if len(self.combiners) != 1:
            raise AttributeError("This program has several fields; use .combiners.")
        return next(iter(self.combiners.values()))

    def expanded_signature(self, signature=None):
        """The signature of the request: the given signature (the program's own by default) with one
        output field per side question."""
        signature = self.signature if signature is None else signature
        questions = tuple(self.questions)
        cached = self._expansion
        if cached is None or cached[0] is not signature or cached[1] != questions:
            cached = self._expansion = (signature, questions, with_questions(signature, self.questions))
        return cached[2]

    def prompt_id(self, signature=None, demos=None) -> str:
        """Names everything the model reads besides the inputs: instructions, input fields, original
        questions, side questions and demos."""
        signature = self.signature if signature is None else signature
        inputs = [[name, (fld.json_schema_extra or {}).get("desc", "")] for name, fld in signature.input_fields.items()]
        questions = [[q.name, q.key()] for q in [*self.originals.values(), *self.questions]]
        demos = [dict(d) for d in (self.demos if demos is None else demos)]
        text = json.dumps([signature.instructions, inputs, questions, demos], sort_keys=True, default=str)
        return hashlib.sha1(text.encode()).hexdigest()

    # DSPy 3.5.0 passes the inputs to these two methods as keywords. DSPy 3.5.1 passes one dict, and its
    # _forward_preprocess also returns the adapter.
    def _forward_preprocess(self, inputs=None, /, **kwargs):
        if inputs is None:
            lm, config, signature, demos, kwargs = super()._forward_preprocess(**kwargs)
            return lm, config, self._request_signature(signature, demos), demos, kwargs
        _, lm, config, signature, demos = super()._forward_preprocess(inputs)
        expanded = self._request_signature(signature, demos)
        # The adapter holds the questions it asks, so it is resolved again with the side questions.
        adapter = resolve_adapter(lm, _get_adapter(), expanded, self.fields, self.signature)
        return adapter, lm, config, expanded, demos

    def _request_signature(self, signature, demos):
        """The expanded signature. Warns when the prompt is not the one the combiners were fitted on."""
        if self.fitted_on and self.prompt_id(signature, demos) != self.fitted_on:
            warnings.warn("This program's prompt changed after its combiners were fitted: the instructions, "
                          "questions or demos differ. Compile again to fit the weights to the new prompt.",
                          UserWarning, stacklevel=3)
        return self.expanded_signature(signature)

    def _forward_postprocess(self, completions, signature, inputs=None, /, **kwargs):
        recorded = dict(kwargs if inputs is None else inputs)
        traced = recorded.pop("_trace", True)
        if inputs is None:
            answers = super()._forward_postprocess(completions, signature, _trace=False, **recorded)
        else:
            answers = super()._forward_postprocess(completions, signature, {**recorded, "_trace": False})
        pred = self._combine(answers)
        # The trace holds the combined prediction, so its outputs match the program's signature.
        if traced and dspy.settings.trace is not None and dspy.settings.max_trace_size > 0:
            trace = dspy.settings.trace
            if len(trace) >= dspy.settings.max_trace_size:
                trace.pop(0)
            trace.append((self, recorded, pred))
        return pred

    def _combine(self, answers) -> dspy.Prediction:
        """Each field's decision from the model's answers to the original and side questions."""
        side = np.array([getattr(answers, q.name).probability for q in self.questions], dtype=float).reshape(1, -1)
        vectors = {n: np.array(answer_vector(q, getattr(answers, n))) for n, q in self.originals.items()}
        return self._combine_vectors(vectors, side)

    def _combine_vectors(self, vectors, side) -> dspy.Prediction:
        """Shared by inference and verification of the pruned request."""
        out = {}
        for name, original in self.originals.items():
            comb = self.combiners[name]
            raw = vectors[name]
            if comb is None:
                corrected = uncorrected(original, raw)
            else:
                corrected = comb.predict(raw[None, :], side if comb.n_side else np.zeros((1, 0)))[0]
            kind = decision_type(self.signature.output_fields[name])
            out[name] = decide(kind, original, decision_config(self, name), corrected, raw)
        return dspy.Prediction(**out)

    def dump_state(self, json_mode=True):
        state = super().dump_state(json_mode=json_mode)
        state["questions"] = [asdict(q) for q in self.questions]
        state["combiners"] = {n: asdict(c) if c else None for n, c in self.combiners.items()}
        state["fitted_on"] = self.fitted_on
        return state

    def load_state(self, state, *, allow_unsafe_lm_state=False):
        state = dict(state)
        questions = [Question(**q) for q in state.pop("questions", [])]
        fitted_on = state.pop("fitted_on", None)
        if "combiners" in state:
            saved = {n: Combiner.from_dict(c) if c else None for n, c in state.pop("combiners").items()}
        else:  # files saved by 0.1 hold one "combiner"
            one = state.pop("combiner", None)
            saved = Combiner.from_dict(one) if one else None
        if "ask" in state:  # older files hold the state of an inner Predict, whose signature has the side questions
            state = state["ask"]
            n_fields = len(self.signature.fields)
            state = {**state, "signature": {**state["signature"], "fields": state["signature"]["fields"][:n_fields]}}
        lm = self.lm
        super().load_state(state, allow_unsafe_lm_state=allow_unsafe_lm_state)
        self.lm = self.lm or lm
        self.questions = questions
        self.combiners = self._as_dict(saved)
        self.fitted_on = fitted_on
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
        found = [("self", student)]
    else:
        found = [(path, p) for path, p in student.named_predictors() if is_decision_signature(p.signature)]
    if any(isinstance(p, SideQuestionsPredict) and p.questions for _, p in found):
        raise ValueError("This program already has side questions. Compile the original student instead.")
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
    replacement = SideQuestionsPredict(predict.signature, **predict.config)
    replacement.lm = predict.lm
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
