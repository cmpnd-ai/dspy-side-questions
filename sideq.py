"""Side-question optimizer for decision models (prototype).

A teacher LLM proposes yes/no (Noul) side questions that might predict when the
core question is wrong. Every side question is asked in the same System One call
as the core question, so the state is billed once. A fixed function with fitted
L1 weights combines the core answer with the side-question probabilities, and
GEPA searches over the list of side questions.

The core question can be a Noul, a Choice, or a Score:
  Noul   -> logistic regression on [logit(p_core), side probs]
  Choice -> multinomial logistic regression on [log p_core per option, side probs]
  Score  -> linear regression on [expected level, side probs], clipped to the scale
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Protocol

import dspy
import numpy as np
import pydantic

# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"[^a-z0-9_]+")
Kind = Literal["noul", "choice", "score"]


@dataclass(frozen=True)
class Question:
    """A System One question.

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
        # The answer depends on the text and criteria, never on the field name or on
        # the other questions in the request (TypeSafe: answers are independent).
        return json.dumps([self.kind, self.instructions, self.criteria], sort_keys=True)

    @property
    def labels(self) -> list:
        return list(self.criteria) if self.kind == "choice" else []

    @property
    def size(self) -> int:
        """Length of the answer vector."""
        return {"noul": 1, "choice": len(self.criteria or {}), "score": len(self.criteria or [])}[self.kind]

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
    """Parse a candidate's JSON list of side questions, drop duplicates, and enforce the cap."""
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


# ---------------------------------------------------------------------------
# Backends: one call per example, any number of questions
# ---------------------------------------------------------------------------


class DecisionBackend(Protocol):
    calls: int
    state_tokens: int
    question_tokens: int

    def ask(self, inputs: dict[str, Any], questions: list[Question]) -> dict[str, list[float]]:
        """Ask every question against one state in one request.

        Returns an answer vector per question name: [P(True)] for Noul, option
        probabilities in criteria order for Choice, level probabilities for Score.
        """


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class DSPyJevBackend:
    """Asks questions through DSPy's DecisionAdapter, so requests match production exactly.

    The state (signature instructions, input fields, inputs) comes from the student's
    signature; each question becomes one decision output field in a single Predict call.
    """

    def __init__(self, signature, lm, retries: int = 4):
        import threading

        import dspy

        self._dspy = dspy
        self.retries = retries
        self._lock = threading.Lock()
        if len(signature.output_fields) != 1:
            raise ValueError(
                f"This prototype supports signatures with exactly one output field; "
                f"{signature.__name__} has {list(signature.output_fields)}."
            )
        self.base = signature
        for name in list(signature.output_fields):
            self.base = self.base.delete(name)
        self.lm = lm
        self.calls = self.state_tokens = self.question_tokens = 0

    @staticmethod
    def annotation(q: Question):
        from dspy.experimental import Choice, Noul, Score

        if q.kind == "noul":
            c = q.criteria or {}
            pairs = [(v, c[k]) for v, k in ((True, "true"), (False, "false")) if c.get(k)]
            return Noul[tuple(pairs)] if pairs else Noul
        if q.kind == "choice":
            return Choice[tuple(q.criteria.items())]
        return Score[tuple(q.criteria)]

    def ask(self, inputs, questions):
        dspy = self._dspy
        sig = self.base
        for q in questions:
            sig = sig.append(q.name, dspy.OutputField(desc=q.instructions), type_=self.annotation(q))
        pred = dspy.Predict(sig)
        pred.set_lm(self.lm)
        for attempt in range(self.retries + 1):
            try:
                result = pred(demos=[], **inputs)
                break
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
        with self._lock:
            self.calls += 1
            self.state_tokens += _approx_tokens(json.dumps(inputs, default=str))
            self.question_tokens += sum(_approx_tokens(q.key()) for q in questions)
        return {q.name: answer_vector(q, getattr(result, q.name)) for q in questions}


def answer_vector(q: Question, decision) -> list[float]:
    """A decoded Noul, Choice or Score as [P(True)], option probabilities, or level probabilities."""
    if q.kind == "noul":
        return [float(decision.probability)]
    if q.kind == "choice":
        return [float(decision.probabilities[str(label)]) for label in q.labels]
    return [float(decision.probabilities[i]) for i in range(q.size)]


# ---------------------------------------------------------------------------
# Per-question answer cache
# ---------------------------------------------------------------------------


def _example_id(inputs: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


class Prober:
    """Caches answers per (example, question).

    Because System One answers are independent, a cached answer stays valid when
    the other questions in a candidate change. Only missing answers are requested,
    batched into one call per example.
    """

    def __init__(self, backend: DecisionBackend, input_keys: list[str], workers: int = 8):
        self.backend = backend
        self.input_keys = input_keys
        self.workers = workers
        self.cache: dict[tuple[str, str], list[float]] = {}

    def inputs_of(self, example) -> dict[str, Any]:
        return {k: example[k] for k in self.input_keys}

    def answers(self, examples, questions: list[Question]) -> list[np.ndarray]:
        """One (n_examples, q.size) array per question. Missing answers are fetched in parallel."""
        out = [np.zeros((len(examples), q.size)) for q in questions]
        todo = {}
        for ex in examples:
            inputs = self.inputs_of(ex)
            eid = _example_id(inputs)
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
            eid = _example_id(self.inputs_of(ex))
            for j, q in enumerate(questions):
                out[j][i] = self.cache[(eid, q.key())]
        return out

    def side_matrix(self, examples, questions: list[Question]) -> np.ndarray:
        if not questions:
            return np.zeros((len(examples), 0))
        return np.column_stack([a[:, 0] for a in self.answers(examples, questions)])


# ---------------------------------------------------------------------------
# Combiners: fixed function per core kind, fitted L1 weights
# ---------------------------------------------------------------------------

_EPS = 1e-4


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def choice_confidence(probs) -> float:
    """Jev's Choice confidence: how far the top probability sits above an even split."""
    p = np.asarray(probs, dtype=float)
    n = len(p)
    return float(np.clip((p.max() - 1 / n) / (1 - 1 / n), 0, 1)) if n > 1 else 1.0


def score_confidence(probs) -> float:
    """Jev's Score confidence: 1 minus the mean distance from the peak level, over that of an even spread."""
    p = np.asarray(probs, dtype=float)
    p = p / max(p.sum(), _EPS)
    levels = np.arange(len(p))
    spread = np.abs(levels - (len(p) - 1) / 2).mean()
    if spread == 0:
        return 1.0
    return float(max(0.0, 1 - (p * np.abs(levels - p.argmax())).sum() / spread))


def _l1_logistic(C: float, multinomial: bool = False, class_weight=None):
    import sklearn
    from sklearn.linear_model import LogisticRegression

    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    l1 = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}  # 1.8 deprecated penalty=
    solver = "saga" if multinomial else "liblinear"
    return LogisticRegression(solver=solver, C=C, max_iter=5000, class_weight=class_weight, **l1)


@dataclass
class Combiner:
    """Base: features = [core features, side probs]; starts as the identity on the core answer."""

    kind: Kind = "noul"
    coef: list = field(default_factory=list)   # noul/score: [w_core..., w_side...]; choice: K rows
    intercept: list = field(default_factory=list)
    n_core: int = 1
    n_side: int = 0
    n_levels: int = 0  # score only
    knots: list = field(default_factory=list)  # score only: [[fitted cut, target cut], ...]

    # --- features ---
    def core_features(self, core: np.ndarray) -> np.ndarray:
        if self.kind == "noul":
            return _logit(core[:, :1])
        if self.kind == "choice":
            return np.log(np.clip(core, _EPS, 1))
        return (core * np.arange(core.shape[1])).sum(1, keepdims=True) / np.clip(core.sum(1, keepdims=True), _EPS, None)

    def features(self, core, side):
        return np.column_stack([self.core_features(core), side]) if side.size else self.core_features(core)

    @classmethod
    def identity(cls, kind: Kind, core_size: int, n_side: int) -> "Combiner":
        if kind == "choice":
            k = core_size
            coef = [[1.0 if j == i else 0.0 for j in range(k)] + [0.0] * n_side for i in range(k)]
            return cls(kind, coef, [0.0] * k, k, n_side)
        return cls(kind, [1.0] + [0.0] * n_side, [0.0], 1, n_side, core_size if kind == "score" else 0)

    # --- inference ---
    def predict(self, core: np.ndarray, side: np.ndarray) -> np.ndarray:
        """noul: P(True) (n,); choice: probabilities (n, K); score: continuous level (n,)."""
        X = self.features(core, side)
        if self.kind == "choice":
            z = X @ np.array(self.coef).T + np.array(self.intercept)
            z -= z.max(1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(1, keepdims=True)
        z = X @ np.array(self.coef) + self.intercept[0]
        if self.kind == "noul":
            return 1 / (1 + np.exp(-z))
        return self.apply_knots(np.clip(z, 0, self.n_levels - 1))

    def apply_knots(self, z: np.ndarray) -> np.ndarray:
        """Score only: move each fitted cut onto its target cut, linearly between cuts."""
        if not self.knots:
            return z
        xs, ts = np.array(self.knots, dtype=float).T
        out = np.interp(z, xs, ts)
        out = np.where(z < xs[0], ts[0] + z - xs[0], out)
        out = np.where(z > xs[-1], ts[-1] + z - xs[-1], out)
        return np.clip(out, 0, self.n_levels - 1)

    def side_weights(self) -> list[float]:
        """Importance of each side question (max |weight| across classes for Choice)."""
        if self.kind == "choice":
            m = np.abs(np.array(self.coef)[:, self.n_core:]) if self.n_side else np.zeros((1, 0))
            return m.max(0).tolist()
        return list(self.coef[self.n_core:])

    def drop_side(self, keep: list[int]) -> "Combiner":
        idx = list(range(self.n_core)) + [self.n_core + i for i in keep]
        if self.kind == "choice":
            coef = [[row[i] for i in idx] for row in self.coef]
        else:
            coef = [self.coef[i] for i in idx]
        return Combiner(self.kind, coef, list(self.intercept), self.n_core, len(keep), self.n_levels, list(self.knots))

    # --- fitting ---
    @classmethod
    def fit(cls, kind: Kind, core: np.ndarray, side: np.ndarray, y: np.ndarray, C: float = 1.0,
            class_weight=None) -> "Combiner":
        """class_weight: None or "balanced" (Noul/Choice only), for rare positives such as AGB-DE."""
        n_side = side.shape[1]
        base = cls.identity(kind, core.shape[1], n_side)
        X = base.features(core, side)
        if kind == "score":
            from sklearn.linear_model import Lasso

            # alpha ~ 1/(C * n) mirrors the logistic C convention; small alpha = weak penalty.
            model = Lasso(alpha=1.0 / (C * max(len(y), 1)), max_iter=10000).fit(X, y.astype(float))
            return cls(kind, model.coef_.tolist(), [float(model.intercept_)], 1, n_side, core.shape[1])
        y_idx = y.astype(int)
        present = sorted(set(y_idx.tolist()))
        if len(present) < 2:
            return base
        model = _l1_logistic(C, multinomial=(kind == "choice"), class_weight=class_weight).fit(X, y_idx)
        if kind == "noul":
            return cls(kind, model.coef_[0].tolist(), [float(model.intercept_[0])], 1, n_side)
        # Choice: map fitted classes back to the full option list; absent options get a very low logit.
        k = core.shape[1]
        coef = [[0.0] * X.shape[1] for _ in range(k)]
        intercept = [-1e3] * k
        rows = model.coef_ if len(model.classes_) > 2 else np.vstack([-model.coef_[0] / 2, model.coef_[0] / 2])
        icpt = model.intercept_ if len(model.classes_) > 2 else np.array([-model.intercept_[0] / 2, model.intercept_[0] / 2])
        for r, c in enumerate(model.classes_):
            coef[int(c)] = rows[r].tolist()
            intercept[int(c)] = float(icpt[r])
        return cls(kind, coef, intercept, k, n_side)


# ---------------------------------------------------------------------------
# Labels and per-example scores (GEPA needs one score per example)
# ---------------------------------------------------------------------------


_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def _noul_label(value) -> int:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return 1
        if v in _FALSE:
            return 0
        raise ValueError(f"Cannot read {value!r} as a yes/no label.")
    return int(bool(value))


def encode_labels(core: Question, examples, label_key: str) -> np.ndarray:
    if core.kind == "noul":
        return np.array([_noul_label(ex[label_key]) for ex in examples])
    if core.kind == "choice":
        index = {str(label): i for i, label in enumerate(core.labels)}
        return np.array([index[str(ex[label_key])] for ex in examples])
    return np.array([float(ex[label_key]) for ex in examples])  # score: level index, may be fractional


def per_example_scores(core: Question, pred: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """noul/choice: 1 if correct. score: 1 - |error| / (levels - 1)."""
    if core.kind == "noul":
        return ((pred >= threshold).astype(int) == y).astype(float)
    if core.kind == "choice":
        return (pred.argmax(1) == y).astype(float)
    return 1 - np.abs(pred - y) / (core.size - 1)


# ---------------------------------------------------------------------------
# Teachers: propose a new list of side questions from failures
# ---------------------------------------------------------------------------

Teacher = Callable[..., list[dict]]
"""teacher(core, current, weights, examples, max_questions, task_context="") -> list of question dicts."""


def task_context_from_signature(signature) -> str:
    """The part of the state that is the same for every example: task instructions and input fields."""
    lines = [f"Task description: {signature.instructions}".strip(), "Input fields:"]
    for name, fld in signature.input_fields.items():
        desc = (fld.json_schema_extra or {}).get("desc", "")
        lines.append(f"- {name}: {desc}" if desc and desc != f"${{{name}}}" else f"- {name}")
    return "\n".join(lines)


class ProposedQuestion(pydantic.BaseModel):
    """One of your yes/no questions."""

    name: str = pydantic.Field(description="Short snake_case identifier.")
    question: str = pydantic.Field(description="The yes/no question, asked about the item.")
    yes_means: str = pydantic.Field(default="", description="Optional: what a yes answer means, if not obvious.")
    no_means: str = pydantic.Field(default="", description="Optional: what a no answer means, if not obvious.")
    targets: str = pydantic.Field(description="Which factor this question covers, and what its answer reveals about their question.")


def default_teacher_instructions() -> str:
    """The default teacher prompt, for building variants."""
    import inspect

    return inspect.cleandoc(_teacher_signature().__doc__)


def _teacher_signature():
    import dspy

    class ProposeAdditionalQuestions(dspy.Signature):
        """Write yes/no questions whose answers help answer someone's question about many items.

        THE PROBLEM
        Someone needs one question answered for each of many items, such as forum posts, contract
        clauses or news summaries. They wrote a task description (task) and their question (question).
        A reader goes through the items one at a time. For each item, the reader sees the task
        description and the item, reads them once, and answers yes/no questions about what they read.
        The reader understands language and has good common sense. The reader cannot look anything up,
        take notes, or work through a problem step by step.

        The reader answers their question for every item and often gets it wrong. You cannot change
        their question. You can give the reader more yes/no questions to answer about each item. The
        reader answers each of your questions separately and never sees the answer to any other
        question. The answers to your questions, together with the reader's answer to their question,
        then decide the final answer.

        Your job is to write the questions whose answers would tell you the most about the right answer
        to their question.

        THINK OF IT AS TWENTY QUESTIONS
        Imagine playing twenty questions with one change: you must write down all your questions before
        any are answered. You cannot use one answer to choose the next question. A good list therefore
        covers the space. Each question splits the possible items in a different direction, and together
        the answers narrow down what kind of item this is. A question that almost every item answers the
        same way tells you nothing. A question that repeats another question tells you nothing new. A
        question about one unusual detail helps only in the rare game where that detail appears.

        Aim for:
        - Coverage. Every question should apply to nearly every item, and a sizable share of items should
          get a yes. A question that is yes for only a few items rarely helps.
        - Information. Each question should split the items along a dimension that matters for their
          question: an element of a rule in the task description, the topic, the parties, the setting,
          the kind of document or statement.
        - Supplement. Each question should reveal something that their question and your other questions
          do not. The reader already answers their question. Rewording it adds nothing, because the
          reader makes the same mistakes in the new wording.

        For example, suppose their question is "Is the will valid?" and the task description says a will
        is valid when the person making it signs it, two witnesses sign it, and the person is of sound
        mind. A good list asks about each part of that rule separately: "Did the person making the will
        sign it?", "Does the text say that witnesses signed the will?", "Does the text suggest the person
        was confused or seriously ill when signing?" It adds questions that describe the situation: "Is
        the will handwritten?", "Was the will changed after it was signed?", "Is a family member
        challenging the will?" Each of these applies to most items. A poor list asks narrow checks drawn
        from single mistakes, such as "Was the will written on a napkin?"

        HOW TO WORK
        1. Before reading the examples, list the factors that decide the answer to their question. Use
           the task description, their question and its answer options. Include the elements of any rule
           or definition, and the ways items commonly differ.
        2. Read the examples. Compare the items with poor scores with the items with good scores. Note
           which factors the reader seems to get wrong, and which kinds of item the reader handles badly.
        3. Write the list. Cover the factors from step 1, and give more questions to the factors behind
           the mistakes from step 2. Write each question so the reader can answer it from the item alone.
        4. Review the questions asked so far. Each comes with a weight that shows how strongly its answers
           moved the final answer. A weight near zero means its answers did not help, so replace it with a
           question about a different factor. Keep questions with large weights unless the examples show
           they mislead.

        HOW TO WRITE EACH QUESTION
        The reader takes each question literally and answers the question as written. The reader is good
        at common-sense judgments about meaning: the topic, the tone, who is involved, what is described.
        Write each question so the reader can make that judgment well:
        - Ask one judgment per question. If a question joins two conditions with "and", or asks "does X,
          and if so does Y", split it into two questions. The answers are combined afterward.
        - A short list of alternatives is fine when its items are examples of one idea, as in "Does the
          post mention rent, a lease, or a security deposit?" Split the list when its items are separate
          judgments.
        - Phrase the question so that yes means the property is present. Avoid negations such as "free
          of" or "does not", and never use a double negative.
        - Ask about the item directly, and name the item's field in backticks, such as `text`. Avoid
          questions about a property of a property, and questions that need several steps of reasoning.
        - Make the boundary between yes and no clear. A word such as "any" leaves no middle ground.
        - Ask whether something holds. The reader gives the probability of yes, and that probability
          does not measure how much of something there is.
        - Fill in yes_means and no_means only when the boundary is subtle. Put boundary cases,
          contrasts and exclusions there, and make them agree with the question. Leave them empty
          otherwise.
        - Keep counting, arithmetic, numeric comparisons and date ordering out of the questions. The
          reader does these unreliably.
        - Write every question in your own words. Do not quote or closely paraphrase any one item.

        Return at most max_questions questions. If the questions asked so far are already the best you
        can do, return them unchanged.
        """

        task: str = dspy.InputField(desc="The task description and the item fields the reader sees.")
        question: str = dspy.InputField(desc="Their question, its answer type, and its answer options.")
        questions_so_far: str = dspy.InputField(
            desc="Your questions asked so far, each with a weight that shows how strongly its answers moved the "
                 "final answer. A weight near zero means no effect."
        )
        examples: str = dspy.InputField(
            desc="Items with known correct answers, worst first. Each shows the item, its correct_answer, the "
                 "reader_answer to their question, the reader's probability of yes for each of your questions "
                 "(answers_to_your_questions), the final_answer, and a score for the final answer (higher is better)."
        )
        max_questions: int = dspy.InputField()
        factors: str = dspy.OutputField(desc="The factors that decide the answer to their question, one per line, written before reading the examples.")
        mistakes: str = dspy.OutputField(desc="The factors and kinds of item the reader seems to get wrong, one per line.")
        questions: list[ProposedQuestion] = dspy.OutputField()

    return ProposeAdditionalQuestions


def llm_teacher(reflection_lm, instructions: str | None = None) -> Teacher:
    """Teacher backed by a generative LM through DSPy. instructions replaces the default prompt."""
    import dspy

    ProposeAdditionalQuestions = _teacher_signature()
    sig = ProposeAdditionalQuestions.with_instructions(instructions or default_teacher_instructions())
    propose = dspy.Predict(sig)

    def teacher(core, current, weights, examples, max_questions, task_context=""):
        current_json = json.dumps(
            [{"name": q.name, "question": q.instructions, **({"yes_means": q.criteria["true"]} if (q.criteria or {}).get("true") else {}),
              **({"no_means": q.criteria["false"]} if (q.criteria or {}).get("false") else {}), "weight": round(w, 3)}
             for q, w in zip(current, weights)], indent=1
        ) if current else "None yet."
        options = {"noul": "yes/no", "choice": "pick one option", "score": "position on an ordered scale, lowest first"}
        with dspy.context(lm=reflection_lm):
            out = propose(
                task=task_context or "Not provided.",
                question=json.dumps({"question": core.instructions, "answer_type": options[core.kind],
                                     "answer_options": core.criteria}, indent=1),
                questions_so_far=current_json,
                examples=json.dumps(examples, default=str, indent=1),
                max_questions=max_questions,
            )
        return [{"name": q.name, "instructions": q.question, "true": q.yes_means, "false": q.no_means}
                for q in out.questions]

    return teacher


# ---------------------------------------------------------------------------
# GEPA adapter
# ---------------------------------------------------------------------------

COMPONENT = "side_questions"
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


class SideQuestionAdapter:
    """GEPA adapter. A candidate is {"side_questions": <JSON list>}.

    evaluate(): fit the combiner on the fit set (cached per candidate), then score the batch.
    With C=None, the combiner's penalty is chosen per candidate by cross-fitted loss.
    Fit-set examples are scored with cross-fitted predictions (weights fitted on the other
    folds), so minibatch scores and the failures shown to the teacher are held-out errors.
    Other examples, such as the valset, are scored with the full-fit combiner.
    """

    def __init__(self, prober: Prober, core: Question, label_key: str, fitset, teacher: Teacher,
                 max_questions: int = 10, C: float | None = 1.0, threshold: float = 0.5,
                 max_failures: int | None = None, seed: int = 0, class_weight=None, task_context: str = "",
                 n_folds: int = 5, score_fn: Callable | None = None, target_cuts: list[float] | None = None):
        """score_fn(examples, predictions) -> per-example scores; defaults to per_example_scores.

        target_cuts: Score only, the cuts the program's decision applies (DSPy's default: halfway between levels).
        """
        self.prober, self.core, self.label_key = prober, core, label_key
        self.score_fn = score_fn or (lambda examples, pred: per_example_scores(
            self.core, pred, self.labels(examples), self.threshold))
        self.fitset, self.teacher = fitset, teacher
        self.max_questions, self.C, self.threshold = max_questions, C, threshold
        self.max_failures = max_failures
        self.class_weight = class_weight
        self.task_context = task_context
        self.rng = random.Random(seed)
        self._fits: dict[str, Combiner] = {}
        self._oof_preds: dict[str, dict[str, np.ndarray]] = {}
        self._penalties: dict[str, float] = {}
        self.target_cuts = list(target_cuts) if target_cuts else [i + 0.5 for i in range(core.size - 1)]
        self.folds = self._assign_folds(n_folds, seed)

    def _assign_folds(self, n_folds: int, seed: int) -> np.ndarray | None:
        """Stratified fold index per fit-set example; None disables cross-fitting."""
        n = len(self.fitset)
        k = min(n_folds, n)
        if k < 2:
            return None
        order = list(range(n))
        random.Random(seed).shuffle(order)
        y = self.labels(self.fitset)
        order.sort(key=lambda i: float(y[i]))  # stable: shuffled within each label
        folds = np.empty(n, dtype=int)
        for pos, i in enumerate(order):
            folds[i] = pos % k
        return folds

    def labels(self, examples) -> np.ndarray:
        return encode_labels(self.core, examples, self.label_key)

    def questions(self, candidate) -> list[Question]:
        return parse_questions(candidate[COMPONENT], self.max_questions, reserved={self.core.name})

    def core_answers(self, examples) -> np.ndarray:
        return self.prober.answers(examples, [self.core])[0]

    def _cross_fit(self, core, side, y, C: float) -> np.ndarray:
        """Prediction for every fit-set example from a combiner fitted on the other folds."""
        pred = None
        for k in range(int(self.folds.max()) + 1):
            held, fit = self.folds == k, self.folds != k
            comb = Combiner.fit(self.core.kind, core[fit], side[fit], y[fit], C, self.class_weight)
            p = comb.predict(core[held], side[held])
            if pred is None:
                pred = np.zeros((len(y), *p.shape[1:]))
            pred[held] = p
        return pred

    def _fit_loss(self, pred, y) -> float:
        """Cross-entropy of the correct answer (Noul, Choice) or squared error (Score)."""
        if self.core.kind == "choice":
            return float(-np.log(np.clip(pred[np.arange(len(y)), y.astype(int)], _EPS, 1)).mean())
        if self.core.kind == "noul":
            p = np.clip(pred, _EPS, 1 - _EPS)
            return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        return float(((pred - y) ** 2).mean())

    def penalty(self, candidate) -> float:
        """The combiner's C for this candidate, cached per candidate.

        A fixed C is used as given. With C=None, each C in C_GRID is scored by the cross-fitted loss on
        the fit set, and the lowest loss wins, preferring the stronger penalty on ties. The penalty
        decides how many questions keep a nonzero weight.
        """
        if self.C is not None:
            return self.C
        text = candidate[COMPONENT]
        if text not in self._penalties:
            qs = self.questions(candidate)
            if self.folds is None or not qs:
                self._penalties[text] = 1.0
            else:
                core, side, y = self.core_answers(self.fitset), self.prober.side_matrix(self.fitset, qs), self.labels(self.fitset)
                self._penalties[text] = min(C_GRID, key=lambda C: (round(self._fit_loss(self._cross_fit(core, side, y, C), y), 6), C))
        return self._penalties[text]

    def combiner(self, candidate) -> Combiner:
        text = candidate[COMPONENT]
        if text not in self._fits:
            qs = self.questions(candidate)
            core, side, y = self.core_answers(self.fitset), self.prober.side_matrix(self.fitset, qs), self.labels(self.fitset)
            comb = Combiner.fit(self.core.kind, core, side, y, self.penalty(candidate), self.class_weight)
            if self.core.kind == "score" and self.folds is not None:
                comb.knots = self._fit_knots(self._cross_fit(core, side, y, self.penalty(candidate)))
            self._fits[text] = comb
        return self._fits[text]

    def _fit_knots(self, values: np.ndarray) -> list:
        """Score only: cuts on the cross-fitted values that maximize the metric over the fit set.

        A regression pulls its predictions toward the middle level, so the default cuts send most items
        to the middle. Coordinate search moves one cut at a time over quantiles of the values, starting
        from the target cuts, and keeps a move only when the mean score rises. Returns [] when the
        target cuts are already best.
        """
        target = self.target_cuts
        knots = lambda cuts: [[c, t] for c, t in zip(cuts, target)]
        score = lambda cuts: float(np.mean(self.score_fn(self.fitset, Combiner(
            "score", [], [], 1, 0, self.core.size, knots(cuts)).apply_knots(values))))
        grid = sorted(set(np.quantile(values, np.linspace(0.01, 0.99, 49)).round(4)) | set(target))
        cuts, best = list(target), score(target)
        for _ in range(3):
            improved = False
            for j in range(len(cuts)):
                lo = cuts[j - 1] if j else -np.inf
                hi = cuts[j + 1] if j + 1 < len(cuts) else np.inf
                for g in grid:
                    if lo < g < hi and g != cuts[j]:
                        trial = cuts[:j] + [float(g)] + cuts[j + 1:]
                        s = score(trial)
                        if s > best + 1e-12:
                            cuts, best, improved = trial, s, True
            if not improved:
                break
        return [] if cuts == list(target) else knots(cuts)

    def oof_predictions(self, candidate) -> dict[str, np.ndarray]:
        """Cross-fitted prediction per fit-set example id, cached per candidate."""
        text = candidate[COMPONENT]
        if text not in self._oof_preds:
            qs = self.questions(candidate)
            pred = self._cross_fit(self.core_answers(self.fitset), self.prober.side_matrix(self.fitset, qs),
                                   self.labels(self.fitset), self.penalty(candidate))
            if self.core.kind == "score":
                pred = self.combiner(candidate).apply_knots(pred)
            ids = [_example_id(self.prober.inputs_of(ex)) for ex in self.fitset]
            self._oof_preds[text] = dict(zip(ids, pred))
        return self._oof_preds[text]

    def train_score(self, candidate) -> float:
        """Mean per-example score on the whole fit set, cross-fitted when folds are enabled."""
        _, _, _, _, pred = self.run(self.fitset, candidate)
        return float(np.mean(self.score_fn(self.fitset, pred)))

    def run(self, examples, candidate):
        qs = self.questions(candidate)
        comb = self.combiner(candidate)
        core = self.core_answers(examples)
        side = self.prober.side_matrix(examples, qs)
        pred = comb.predict(core, side)
        if self.folds is not None:
            oof = self.oof_predictions(candidate)
            for i, ex in enumerate(examples):
                eid = _example_id(self.prober.inputs_of(ex))
                if eid in oof:
                    pred[i] = oof[eid]
        return qs, comb, core, side, pred

    def _describe(self, core_vec, pred_row):
        if self.core.kind == "noul":
            return round(float(core_vec[0]), 3), round(float(pred_row), 3)
        if self.core.kind == "choice":
            fmt = lambda v: {str(l): round(float(p), 3) for l, p in zip(self.core.labels, v)}
            return fmt(core_vec), fmt(pred_row)
        expected = float((core_vec * np.arange(len(core_vec))).sum() / max(core_vec.sum(), _EPS))
        return round(expected, 2), round(float(pred_row), 2)

    def _label_repr(self, y_i):
        return self.core.labels[int(y_i)] if self.core.kind == "choice" else (bool(y_i) if self.core.kind == "noul" else float(y_i))

    # --- GEPA protocol ---

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch

        qs, comb, core, side, pred = self.run(batch, candidate)
        y = self.labels(batch)
        scores = np.asarray(self.score_fn(batch, pred), dtype=float)
        outputs = [p.tolist() if hasattr(p, "tolist") else p for p in pred]
        traces = None
        if capture_traces:
            traces = []
            for i, ex in enumerate(batch):
                core_desc, corrected = self._describe(core[i], pred[i])
                traces.append({
                    "item": self.prober.inputs_of(ex),
                    "correct_answer": self._label_repr(y[i]),
                    "reader_answer": core_desc,
                    "answers_to_your_questions": {q.name: round(float(side[i, j]), 3) for j, q in enumerate(qs)},
                    "final_answer": corrected,
                    "score": round(float(scores[i]), 3),
                })
        return EvaluationBatch(outputs=outputs, scores=scores.tolist(), trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        """The whole minibatch, worst first. max_failures, when set, keeps only that many failures."""
        traces = sorted(eval_batch.trajectories or [], key=lambda t: t["score"])
        if self.max_failures is None:
            return {COMPONENT: traces}
        failures = [t for t in traces if t["score"] < 1.0]
        successes = [t for t in traces if t["score"] >= 1.0]
        return {COMPONENT: failures[: self.max_failures] + successes}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        current = self.questions(candidate)
        weights = self.combiner(candidate).side_weights()
        proposed = self.teacher(self.core, current, weights, list(reflective_dataset[COMPONENT]), self.max_questions,
                                task_context=self.task_context)
        questions = parse_questions(json.dumps(proposed), self.max_questions, reserved={self.core.name})
        return {COMPONENT: dump_questions(questions)}


# ---------------------------------------------------------------------------
# Reading the core question off a Predict
# ---------------------------------------------------------------------------


def core_question_from_predict(predict, field_name: str) -> Question:
    """Read the core question (kind, instructions, criteria) off a dspy.Predict decision field."""
    from dspy.experimental import Choice, Noul, Score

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


# ---------------------------------------------------------------------------
# DSPy interface: the SideQuestion module and the SideQuestions optimizer
# ---------------------------------------------------------------------------

DECISION_PARAMETERS = ("threshold", "weights", "cuts")


def _single_output(signature) -> str:
    if len(signature.output_fields) != 1:
        raise ValueError(f"Side questions support one output field; {signature.__name__} has "
                         f"{list(signature.output_fields)}.")
    return next(iter(signature.output_fields))


def decide(kind_cls, core: Question, config: dict, corrected, raw_core) -> Any:
    """The core field's native decision from corrected probabilities.

    config holds the field's decision parameters from Predict.fields: threshold (Noul), weights
    (Choice) or cuts (Score). Defaults match DSPy's.
    """
    from typing import get_args

    if core.kind == "noul":
        p = float(np.clip(np.asarray(corrected).reshape(-1)[0], 0, 1))
        t = config.get("threshold", 0.5)
        return kind_cls(value=p >= t, probability=p, confidence=abs(p - t) / max(t, 1 - t))
    if core.kind == "choice":
        options = {str(v): v for v in get_args(kind_cls.model_fields["value"].annotation)}
        probs = {str(label): float(p) for label, p in zip(core.labels, corrected)}
        weights = config.get("weights", {})
        winner = max(probs, key=probs.get)
        weighted = {label: p * weights.get(label, 1.0) for label, p in probs.items()}
        selected = max(weighted, key=lambda label: (weighted[label], label == winner))
        return kind_cls(value=options[selected], confidence=choice_confidence(list(probs.values())),
                        probabilities=probs)
    value = float(np.asarray(corrected).reshape(-1)[0])
    cuts = config.get("cuts", [i + 0.5 for i in range(core.size - 1)])
    # The corrected value has no distribution of its own; confidence comes from Jev's core answer.
    return kind_cls(value=value, level=sum(value >= c for c in cuts), confidence=score_confidence(raw_core))


def _uncorrected(core: Question, raw: np.ndarray):
    """The core answer as decide() expects it, before any correction."""
    if core.kind == "score":
        return float((raw * np.arange(len(raw))).sum() / max(raw.sum(), _EPS))
    return raw if core.kind == "choice" else raw[0]


def _decision_config(predict, name: str) -> dict:
    return {k: v for k, v in (predict.fields.get(name) or {}).items() if k in DECISION_PARAMETERS}


class SideQuestion(dspy.Module):
    """A drop-in replacement for a single-output decision Predict.

    One request asks the core question and every side question. A fitted linear combiner turns
    the answers into the core field's decision, returned with the signature's own type. With no
    questions and no combiner it behaves like dspy.Predict(signature). The inner Predict, `ask`,
    holds the expanded signature and the core field's decision parameters.
    """

    def __init__(self, signature, questions=(), combiner: Combiner | None = None):
        import dspy
        from dspy.signatures.signature import ensure_signature

        super().__init__()
        self.signature = ensure_signature(signature)
        self.field = _single_output(self.signature)
        self.core = core_question_from_predict(dspy.Predict(self.signature), self.field)
        self.questions = list(questions)
        self.combiner = combiner
        self._build()

    def _build(self):
        import dspy

        sig = self.signature
        for q in self.questions:
            sig = sig.append(q.name, dspy.OutputField(desc=q.instructions), type_=DSPyJevBackend.annotation(q))
        self.ask = dspy.Predict(sig)

    def forward(self, **inputs):
        import dspy
        from dspy.adapters.types.decision import decision_type

        result = self.ask(**inputs)
        raw = np.array(answer_vector(self.core, getattr(result, self.field)))
        if self.combiner is None:
            corrected = _uncorrected(self.core, raw)
        else:
            side = np.array([[getattr(result, q.name).probability for q in self.questions]]).reshape(1, -1)
            corrected = self.combiner.predict(raw[None, :], side)[0]
        kind = decision_type(self.signature.output_fields[self.field])
        decision = decide(kind, self.core, _decision_config(self.ask, self.field), corrected, raw)
        return dspy.Prediction(**{self.field: decision})

    def dump_state(self, json_mode=True):
        return {"questions": [asdict(q) for q in self.questions],
                "combiner": asdict(self.combiner) if self.combiner else None,
                "ask": self.ask.dump_state(json_mode=json_mode)}

    def load_state(self, state, *, allow_unsafe_lm_state=False):
        """Rebuild the expanded Predict from the saved questions, then load its state."""
        self.questions = [Question(**q) for q in state.get("questions", [])]
        self.combiner = Combiner(**state["combiner"]) if state.get("combiner") else None
        self._build()
        self.ask.load_state(state["ask"], allow_unsafe_lm_state=allow_unsafe_lm_state)
        return self


def _metric_value(metric, example, prediction) -> float:
    verdict = metric(example, prediction)
    return float(verdict.score if hasattr(verdict, "score") else verdict)


class SideQuestions:
    """Optimizer: do additional yes/no questions improve a decision program on the user's metric?

    GEPA searches over lists of side questions proposed by the reflection model; the metric scores
    every candidate. After the search, three programs are compared on a check set the search never
    saw: the student, the student with its core answer refitted, and the best side-question candidate.
    compile() returns the best of the three, preferring the simpler program on ties. The refitted core
    and the side questions come back as a SideQuestion module, the student as an unchanged copy.
    `report` records the comparison.

    Args:
        metric: Per-example metric, as in dspy.Evaluate: metric(example, prediction) -> number.
        reflection_lm: The LM that proposes questions.
        dataset_metric: Optional dataset-level metric, dataset_metric(examples, predictions) -> number,
            used for the final comparison instead of the mean of `metric` (Spearman, F1, QWK).
        max_questions: Side questions per candidate.
        max_proposals: GEPA iterations, each with at most one reflection call.
        reflection_minibatch_size: Training examples per GEPA minibatch, capped at the trainset size.
        check_fraction: Share of the valset held out from the search for the final comparison.
            Zero compares on the same valset GEPA used to select, which favors the side questions.
        C, class_weight, n_folds: Combiner penalty, class weighting, and cross-fitting folds. C=None
            chooses the penalty for each candidate by cross-validation on the trainset.
    """

    def __init__(self, metric, reflection_lm=None, *, teacher: Teacher | None = None, dataset_metric=None,
                 max_questions: int = 10, max_proposals: int = 3, reflection_minibatch_size: int = 60,
                 check_fraction: float = 0.5, C: float | None = None, class_weight=None, n_folds: int = 5,
                 seed: int = 0, **gepa_kwargs):
        if teacher is None and reflection_lm is None:
            raise ValueError("Pass a reflection_lm or a teacher.")
        self.metric, self.dataset_metric = metric, dataset_metric
        self.teacher = teacher or llm_teacher(reflection_lm)
        self.max_questions, self.max_proposals = max_questions, max_proposals
        self.minibatch, self.check_fraction = reflection_minibatch_size, check_fraction
        self.C, self.class_weight, self.n_folds, self.seed = C, class_weight, n_folds, seed
        self.gepa_kwargs = gepa_kwargs
        self.report: dict[str, Any] = {}

    def _score(self, examples, predictions) -> float:
        if self.dataset_metric is not None:
            return float(self.dataset_metric(examples, predictions))
        return float(np.mean([_metric_value(self.metric, ex, p) for ex, p in zip(examples, predictions)]))

    def compile(self, student, *, trainset, valset, checkset=None):
        """checkset: examples for the final comparison. When given, the whole valset goes to the search
        and check_fraction is ignored. Pass it when examples come in groups that must not straddle the split.
        """
        import dspy
        import gepa
        from dspy.adapters.types.decision import decision_type
        from gepa.utils.stop_condition import MaxCandidateProposalsStopper

        predict = student if isinstance(student, dspy.Predict) else None
        if predict is None:
            found = [p for _, p in student.named_predictors()]
            if len(found) != 1:
                raise ValueError("Side questions support a program with exactly one Predict.")
            predict = found[0]
        signature = predict.signature
        name = _single_output(signature)
        lm = predict.lm or dspy.settings.lm
        if lm is None:
            raise ValueError("The student needs a decision LM, bound with set_lm or dspy.configure.")
        core = core_question_from_predict(predict, name)
        kind = decision_type(signature.output_fields[name])
        config = _decision_config(predict, name)
        prober = Prober(DSPyJevBackend(signature, lm), list(signature.input_fields))

        valset = list(valset)
        if checkset is not None:
            checkset, searchset = list(checkset), valset
        else:
            order = list(range(len(valset)))
            random.Random(self.seed).shuffle(order)
            n_check = int(round(self.check_fraction * len(valset)))
            checkset = [valset[i] for i in order[:n_check]] if n_check else valset
            searchset = [valset[i] for i in order[n_check:]] if n_check else valset

        def predictions(examples, corrected):
            raw = prober.answers(examples, [core])[0]
            return [dspy.Prediction(**{name: decide(kind, core, config, corrected[i], raw[i])})
                    for i in range(len(examples))]

        def score_fn(examples, corrected):
            return [_metric_value(self.metric, ex, p) for ex, p in zip(examples, predictions(examples, corrected))]

        trainset = list(trainset)
        adapter = SideQuestionAdapter(prober, core, name, trainset, self.teacher, self.max_questions, self.C,
                                      seed=self.seed, class_weight=self.class_weight,
                                      task_context=task_context_from_signature(signature),
                                      n_folds=self.n_folds, score_fn=score_fn, target_cuts=config.get("cuts"))
        kwargs = {"stop_callbacks": MaxCandidateProposalsStopper(self.max_proposals), **self.gepa_kwargs}
        result = gepa.optimize(
            seed_candidate={COMPONENT: "[]"}, trainset=trainset, valset=searchset, adapter=adapter,
            max_metric_calls=None, reflection_minibatch_size=min(self.minibatch, len(trainset)),
            seed=self.seed, **kwargs,
        )

        best = result.best_candidate
        qs, comb = adapter.questions(best), adapter.combiner(best)
        keep = [i for i, w in enumerate(comb.side_weights()) if abs(w) > 1e-6]
        kept, comb = [qs[i] for i in keep], comb.drop_side(keep)

        raw_check = prober.answers(checkset, [core])[0]
        student_score = self._score(checkset, predictions(
            checkset, [_uncorrected(core, r) for r in raw_check]))
        refit = adapter.combiner({COMPONENT: "[]"})
        refit_score = self._score(checkset, predictions(
            checkset, refit.predict(raw_check, np.zeros((len(checkset), 0)))))
        side_score = (self._score(checkset, predictions(
            checkset, comb.predict(raw_check, prober.side_matrix(checkset, kept)))) if kept else None)
        # Prefer the simpler program on ties: student, then refitted core, then side questions.
        options = [("student", student_score), ("refit_core_only", refit_score)]
        if side_score is not None:
            options.append(("side_questions", side_score))
        chosen = max(options, key=lambda o: o[1])[0]

        self.report = {
            "chosen": chosen,
            "check": {"examples": len(checkset), "student": student_score, "refit_core_only": refit_score,
                      "side_questions": side_score,
                      "metric": "dataset_metric" if self.dataset_metric else "mean of metric"},
            "questions": [q.to_side_json() for q in kept] if chosen == "side_questions" else [],
            "weights": comb.side_weights() if chosen == "side_questions" else [],
            "accepted_candidates": len(result.candidates) - 1, "val_scores": result.val_aggregate_scores,
            "decision_calls": prober.backend.calls,
        }
        if chosen == "student":
            return student.deepcopy()
        program = SideQuestion(signature, kept, comb) if chosen == "side_questions" else SideQuestion(signature, [], refit)
        program.ask.lm = lm
        if config:
            program.ask.fields[name] = dict(config)
        return program
