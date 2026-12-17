"""Conversions between DSPy decision types (Noul, Choice, Score) and answer arrays.

A decision model's answer to one question is held as an answer vector: [P(True)] for Noul, the option
probabilities in criteria order for Choice, and the level probabilities for Score.
"""

from __future__ import annotations

from typing import Any, get_args

import dspy
import numpy as np
from dspy.experimental import Choice, Noul, Score

from dspy_side_questions.combiner import EPS
from dspy_side_questions.questions import Question

DECISION_PARAMETERS = ("threshold", "weights", "cuts")


def annotation(q: Question):
    """The DSPy decision type for a question."""
    if q.kind == "noul":
        c = q.criteria or {}
        pairs = [(v, c[k]) for v, k in ((True, "true"), (False, "false")) if c.get(k)]
        return Noul[tuple(pairs)] if pairs else Noul
    if q.kind == "choice":
        return Choice[tuple(q.criteria.items())]
    return Score[tuple(q.criteria)]


def with_questions(signature, questions: list[Question]):
    """The signature with one decision output field added per question."""
    for q in questions:
        signature = signature.append(q.name, dspy.OutputField(desc=q.instructions), type_=annotation(q))
    return signature


def original_question(predict, field_name: str) -> Question:
    """Read an original question (kind, instructions, criteria) off a dspy.Predict decision field."""
    fld = predict.signature.output_fields[field_name]
    override = (getattr(predict, "fields", {}) or {}).get(field_name) or {}
    instructions = override.get("instructions") or (fld.json_schema_extra or {}).get("desc", field_name)
    ann = fld.annotation
    criteria = override.get("criteria")
    if criteria is None:
        criteria = ann.criteria() if hasattr(ann, "criteria") else None
    if isinstance(ann, type) and issubclass(ann, Choice):
        kind = "choice"
    elif isinstance(ann, type) and issubclass(ann, Score):
        kind = "score"
    elif isinstance(ann, type) and issubclass(ann, Noul):
        kind = "noul"
    else:
        raise ValueError(f"{field_name!r} must be annotated with Noul[...], Choice[...] or Score[...].")
    if kind == "noul" and isinstance(criteria, dict):
        criteria = {k: v for k, v in criteria.items() if v} or None
    return Question(field_name, str(instructions), kind, criteria)


def decision_fields(signature) -> list[str]:
    """The signature's output fields. Each must be a Noul, Choice or Score; original_question checks."""
    if not signature.output_fields:
        raise ValueError(f"{signature.__name__} has no output fields.")
    return list(signature.output_fields)


def is_decision_signature(signature) -> bool:
    """Whether every output field is a Noul, Choice or Score."""
    fields = signature.output_fields.values()
    return bool(fields) and all(isinstance(f.annotation, type) and issubclass(f.annotation, (Noul, Choice, Score))
                                for f in fields)


def decision_config(predict, name: str) -> dict:
    """The field's decision parameters from Predict.fields: threshold, weights or cuts."""
    return {k: v for k, v in (predict.fields.get(name) or {}).items() if k in DECISION_PARAMETERS}


def answer_vector(q: Question, decision) -> list[float]:
    """A decoded Noul, Choice or Score as its answer vector."""
    if q.kind == "noul":
        return [float(decision.probability)]
    if q.kind == "choice":
        return [float(decision.probabilities[str(label)]) for label in q.labels]
    return [float(decision.probabilities[i]) for i in range(q.size)]


def uncorrected(q: Question, raw: np.ndarray):
    """The model's answer as decide() expects it, before any correction."""
    if q.kind == "score":
        return float((raw * np.arange(len(raw))).sum() / max(raw.sum(), EPS))
    return raw if q.kind == "choice" else raw[0]


def choice_confidence(probs) -> float:
    """Jev's Choice confidence: how far the top probability sits above an even split."""
    p = np.asarray(probs, dtype=float)
    n = len(p)
    return float(np.clip((p.max() - 1 / n) / (1 - 1 / n), 0, 1)) if n > 1 else 1.0


def score_confidence(probs) -> float:
    """Jev's Score confidence: 1 minus the mean distance from the peak level, over that of an even spread."""
    p = np.asarray(probs, dtype=float)
    p = p / max(p.sum(), EPS)
    levels = np.arange(len(p))
    spread = np.abs(levels - (len(p) - 1) / 2).mean()
    if spread == 0:
        return 1.0
    return float(max(0.0, 1 - (p * np.abs(levels - p.argmax())).sum() / spread))


def decide(kind_cls, q: Question, config: dict, corrected, raw) -> Any:
    """The field's decision, in its DSPy type, from corrected probabilities.

    config holds the field's decision parameters from Predict.fields: threshold (Noul), weights
    (Choice) or cuts (Score). Defaults match DSPy's.
    """
    if q.kind == "noul":
        p = float(np.clip(np.asarray(corrected).reshape(-1)[0], 0, 1))
        t = config.get("threshold", 0.5)
        return kind_cls(value=p >= t, probability=p, confidence=abs(p - t) / max(t, 1 - t))
    if q.kind == "choice":
        options = {str(v): v for v in get_args(kind_cls.model_fields["value"].annotation)}
        probs = {str(label): float(p) for label, p in zip(q.labels, corrected)}
        weights = config.get("weights", {})
        winner = max(probs, key=probs.get)
        weighted = {label: p * weights.get(label, 1.0) for label, p in probs.items()}
        selected = max(weighted, key=lambda label: (weighted[label], label == winner))
        return kind_cls(value=options[selected], confidence=choice_confidence(list(probs.values())),
                        probabilities=probs)
    value = float(np.asarray(corrected).reshape(-1)[0])
    cuts = config.get("cuts", [i + 0.5 for i in range(q.size - 1)])
    # The corrected value has no distribution of its own; confidence comes from the model's answer.
    return kind_cls(value=value, level=sum(value >= c for c in cuts), confidence=score_confidence(raw))


def forced_decision(kind_cls, q: Question, answer: int) -> Any:
    """The field's decision with its answer fixed to option index `answer`: False/True for Noul, a label
    for Choice, a level for Score. Used to score every possible answer with the metric."""
    if q.kind == "noul":
        return kind_cls(value=bool(answer), probability=float(bool(answer)), confidence=1.0)
    if q.kind == "choice":
        options = {str(v): v for v in get_args(kind_cls.model_fields["value"].annotation)}
        labels = [str(label) for label in q.labels]
        return kind_cls(value=options[labels[answer]], confidence=1.0,
                        probabilities={label: float(i == answer) for i, label in enumerate(labels)})
    return kind_cls(value=float(answer), level=int(answer), confidence=1.0)
