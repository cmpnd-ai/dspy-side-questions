"""Questions: a program's original decision questions and the side questions added to them."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

Kind = Literal["noul", "choice", "score"]

_NAME_RE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class Question:
    """A question for a decision model.

    criteria by kind:
      noul   -> {"true": ..., "false": ...} (either may be empty)
      choice -> {label: description, ...}  (order = option order)
      score  -> [level0, level1, ...]      (lowest first)
    Side questions are always Noul.
    """

    name: str
    instructions: str
    kind: Kind = "noul"
    criteria: Any = None

    def key(self) -> str:
        # The answer depends on the text and criteria, never on the field name or on the other
        # questions in the request, because decision models answer each question independently.
        return json.dumps([self.kind, self.instructions, self.criteria], sort_keys=True)

    @property
    def labels(self) -> list:
        return list(self.criteria) if self.kind == "choice" else []

    @property
    def size(self) -> int:
        """Length of the answer vector."""
        return {"noul": 1, "choice": len(self.criteria or {}), "score": len(self.criteria or [])}[self.kind]

    @property
    def n_answers(self) -> int:
        """How many answers the question allows: 2 for Noul, the options for Choice, the levels for Score."""
        return 2 if self.kind == "noul" else self.size

    @staticmethod
    def clean_name(name: str) -> str:
        name = _NAME_RE.sub("_", name.lower()).strip("_") or "q"
        return name if name[0].isalpha() else f"q_{name}"

    def to_side_json(self) -> dict:
        c = self.criteria or {}
        return {"name": self.name, "instructions": self.instructions,
                "true": c.get("true", ""), "false": c.get("false", "")}


def side_question(name: str, instructions: str, true: str = "", false: str = "") -> Question:
    crit = {k: v for k, v in (("true", true), ("false", false)) if v} or None
    return Question(name, instructions, "noul", crit)


def parse_questions(text: str, max_questions: int, reserved: set[str] = frozenset()) -> list[Question]:
    """Parse a JSON list of side questions, drop duplicates, and enforce the cap."""
    try:
        raw = json.loads(text) if text.strip() else []
    except json.JSONDecodeError:
        return []
    out, names, keys = [], set(reserved), set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not str(item.get("instructions", "")).strip():
            continue
        q = side_question(Question.clean_name(str(item.get("name") or item["instructions"])[:40]),
                          str(item["instructions"]).strip(), str(item.get("true") or ""), str(item.get("false") or ""))
        if q.key() in keys:
            continue
        base, i = q.name, 2
        while q.name in names:
            q = Question(f"{base}_{i}", q.instructions, q.kind, q.criteria)
            i += 1
        names.add(q.name)
        keys.add(q.key())
        out.append(q)
        if len(out) >= max_questions:
            break
    return out


def dump_questions(questions: list[Question]) -> str:
    return json.dumps([q.to_side_json() for q in questions], indent=2)
