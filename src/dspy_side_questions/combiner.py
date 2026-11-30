"""Combiners: one regression per output field over its original answer and the side-question answers.

  Noul   -> L1 logistic regression on [logit P(True), side probabilities]
  Choice -> multinomial L1 logistic regression on [log probability per option, side probabilities]
  Score  -> L1 linear regression on [expected level, side probabilities], clipped to the scale
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from dspy_side_questions.decisions import EPS
from dspy_side_questions.questions import Kind


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _l1_logistic(C: float, multinomial: bool = False, class_weight=None):
    import sklearn
    from sklearn.linear_model import LogisticRegression

    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    l1 = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}  # 1.8 deprecated penalty=
    solver = "saga" if multinomial else "liblinear"
    return LogisticRegression(solver=solver, C=C, max_iter=5000, class_weight=class_weight, random_state=0, **l1)


@dataclass
class Combiner:
    """Features = [original-answer features, side probabilities]; starts as the identity on the original answer."""

    kind: Kind = "noul"
    coef: list = field(default_factory=list)   # noul/score: [w_original..., w_side...]; choice: K rows
    intercept: list = field(default_factory=list)
    n_original: int = 1
    n_side: int = 0
    n_levels: int = 0  # score only
    knots: list = field(default_factory=list)  # score only: [[fitted cut, target cut], ...]

    @classmethod
    def from_dict(cls, d: dict) -> "Combiner":
        """Rebuild a saved combiner. Files from 0.1 name n_original "n_core"."""
        d = dict(d)
        if "n_core" in d:
            d["n_original"] = d.pop("n_core")
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    # --- features ---
    def original_features(self, original: np.ndarray) -> np.ndarray:
        if self.kind == "noul":
            return _logit(original[:, :1])
        if self.kind == "choice":
            return np.log(np.clip(original, EPS, 1))
        return ((original * np.arange(original.shape[1])).sum(1, keepdims=True)
                / np.clip(original.sum(1, keepdims=True), EPS, None))

    def features(self, original, side):
        return np.column_stack([self.original_features(original), side]) if side.size else self.original_features(original)

    @classmethod
    def identity(cls, kind: Kind, original_size: int, n_side: int) -> "Combiner":
        if kind == "choice":
            k = original_size
            coef = [[1.0 if j == i else 0.0 for j in range(k)] + [0.0] * n_side for i in range(k)]
            return cls(kind, coef, [0.0] * k, k, n_side)
        return cls(kind, [1.0] + [0.0] * n_side, [0.0], 1, n_side, original_size if kind == "score" else 0)

    # --- inference ---
    def predict(self, original: np.ndarray, side: np.ndarray) -> np.ndarray:
        """noul: P(True) (n,); choice: probabilities (n, K); score: continuous level (n,)."""
        X = self.features(original, side)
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
            m = np.abs(np.array(self.coef)[:, self.n_original:]) if self.n_side else np.zeros((1, 0))
            return m.max(0).tolist()
        return list(self.coef[self.n_original:])

    def drop_side(self, keep: list[int]) -> "Combiner":
        idx = list(range(self.n_original)) + [self.n_original + i for i in keep]
        if self.kind == "choice":
            coef = [[row[i] for i in idx] for row in self.coef]
        else:
            coef = [self.coef[i] for i in idx]
        return Combiner(self.kind, coef, list(self.intercept), self.n_original, len(keep), self.n_levels, list(self.knots))

    # --- fitting ---
    @classmethod
    def fit(cls, kind: Kind, original: np.ndarray, side: np.ndarray, y: np.ndarray, C: float = 1.0,
            class_weight=None, sample_weight: np.ndarray | None = None) -> "Combiner":
        """class_weight: None or "balanced" (Noul/Choice only), for rare positives.
        sample_weight: one weight per row, as built by metric_targets."""
        n_side = side.shape[1]
        base = cls.identity(kind, original.shape[1], n_side)
        X = base.features(original, side)
        if kind == "score":
            from sklearn.linear_model import Lasso

            # alpha ~ 1/(C * n) mirrors the logistic C convention; small alpha = weak penalty.
            model = Lasso(alpha=1.0 / (C * max(len(y), 1)), max_iter=10000).fit(X, y.astype(float),
                                                                                sample_weight=sample_weight)
            return cls(kind, model.coef_.tolist(), [float(model.intercept_)], 1, n_side, original.shape[1])
        y_idx = y.astype(int)
        present = sorted(set(y_idx.tolist()))
        if len(present) < 2:
            return base
        model = _l1_logistic(C, multinomial=(kind == "choice"), class_weight=class_weight).fit(
            X, y_idx, sample_weight=sample_weight)
        if kind == "noul":
            return cls(kind, model.coef_[0].tolist(), [float(model.intercept_[0])], 1, n_side)
        # Choice: map fitted classes back to the full option list; absent options get a very low logit.
        k = original.shape[1]
        coef = [[0.0] * X.shape[1] for _ in range(k)]
        intercept = [-1e3] * k
        rows = model.coef_ if len(model.classes_) > 2 else np.vstack([-model.coef_[0] / 2, model.coef_[0] / 2])
        icpt = model.intercept_ if len(model.classes_) > 2 else np.array([-model.intercept_[0] / 2, model.intercept_[0] / 2])
        for r, c in enumerate(model.classes_):
            coef[int(c)] = rows[r].tolist()
            intercept[int(c)] = float(icpt[r])
        return cls(kind, coef, intercept, k, n_side)


def metric_targets(kind: Kind, scores: np.ndarray):
    """Fit rows from metric scores. scores[i, a] is the metric's score when example i gets answer a.

    Noul and Choice: one row per (example, answer) that beats the example's worst answer, weighted by
    the margin. Score: one row per example at its best level (the mean of tied levels), weighted by the
    spread between its best and worst answers. Examples whose answers all score the same carry no
    signal and are left out. Weights are scaled to a mean of 1, so the metric's scale does not change
    the combiner's penalty. A 0/1 metric over gold labels gives one row per example, at the gold answer,
    with weight 1. Returns (example index, target, weight) arrays.
    """
    scores = np.asarray(scores, dtype=float)
    worst = scores.min(1, keepdims=True)
    if kind == "score":
        spread = scores.max(1) - worst[:, 0]
        rows = np.flatnonzero(spread > 1e-12)
        targets, weights = best_answers(kind, scores[rows]), spread[rows]
    else:
        margin = scores - worst
        rows, targets = np.nonzero(margin > 1e-12)
        weights = margin[rows, targets]
    return rows, targets, weights / weights.mean() if len(weights) else weights


def best_answers(kind: Kind, scores: np.ndarray) -> np.ndarray:
    """The best-scoring answer index per example. Score: the mean of tied best levels."""
    scores = np.asarray(scores, dtype=float)
    if kind == "score":
        return np.array([np.flatnonzero(np.isclose(r, r.max())).mean() for r in scores])
    return scores.argmax(1)
