"""Combiners: one regression per output field over its original answer and the side-question answers.

  Noul   -> L1 logistic regression on [logit P(True), side probabilities]
  Choice -> multinomial L1 logistic regression on [log probability per option, side probabilities]
  Score  -> L1 linear regression on [expected level, side probabilities], clipped to the scale
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from dspy_side_questions.questions import Kind

EPS = 1e-4


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _regression(X, y, weights, C, kind):
    """Weighted sum of half squared errors or negative log likelihoods plus ||coef||₁/C.

    Accelerated proximal gradient with adaptive restart. Only Noul penalizes the intercept
    (liblinear's synthetic feature). Center the other designs and scale the penalty along
    with each column so preconditioning leaves the objective unchanged.
    """
    if not np.isfinite(C) or C <= 0:
        raise ValueError('C must be finite and positive')
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('expected nonnegative weights with positive total')
    center = np.zeros(X.shape[1]) if kind == 'noul' else np.average(X, axis=0, weights=weights)
    design = np.column_stack([X - center, np.ones(len(X))])
    scale = np.sqrt(np.average(design ** 2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1
    design /= scale
    penalty = 1 / (C * scale[:, None])
    if kind != 'noul':
        penalty[-1] = 0
    # Bound the Hessian by the weighted Gram matrix times the loss curvature.
    gram = design.T @ (weights[:, None] * design)
    curvature = 1 if kind == 'score' else (.25 if y.shape[1] == 1 else .5)
    step = 1 / (curvature * np.abs(gram).sum(axis=1).max())

    def gradient(point):
        pred = design @ point
        if kind != 'score':
            if y.shape[1] == 1:
                pred = .5 + .5 * np.tanh(pred / 2)
            else:
                pred = np.exp(pred - pred.max(1, keepdims=True))
                pred /= pred.sum(1, keepdims=True)
        return design.T @ (weights[:, None] * (pred - y))

    coef = point = np.zeros((design.shape[1], y.shape[1]))
    momentum = 1.
    for _ in range(5000):
        grad = gradient(point)
        # Separable labels flatten the logistic loss as confidence grows. Try a longer
        # step, then backtrack until the gradient change fits the quadratic bound.
        if kind != 'score':
            step *= 1.1
        for _backtrack in range(40):
            z = point - step * grad
            updated = np.sign(z) * np.maximum(np.abs(z) - step * penalty, 0)
            change = updated - point
            if kind == 'score' or step * np.sum((gradient(updated) - grad) * change) <= np.sum(change ** 2):
                break
            step /= 2
        else:
            raise RuntimeError('combiner line search failed')
        # The proximal gradient mapping vanishes at an optimum.
        if np.max(np.abs(change)) <= step * weights.sum() * 1e-8:
            coef = updated
            break
        delta = updated - coef
        if np.sum((point - updated) * delta) > 0:
            momentum = 1.
        next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
        point = updated + ((momentum - 1) / next_momentum) * delta
        momentum, coef = next_momentum, updated
    else:
        raise RuntimeError('combiner fit did not converge')
    slopes = coef[:-1].T / scale[:-1]
    return slopes, coef[-1] - slopes @ center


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
        if not len(y):
            return base
        X = base.features(original, side)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if kind == "score":
            rows, icpt = _regression(X, y[:, None], w / w.mean(), C, kind)
            return cls(kind, rows[0].tolist(), icpt.tolist(), 1, n_side, original.shape[1])
        present, index = np.unique(y.astype(int), return_inverse=True)
        if len(present) < 2:
            return base
        if class_weight == 'balanced':
            totals = np.bincount(index, weights=w)
            w = w * (w.sum() / (len(present) * totals[index]))
        elif isinstance(class_weight, dict):
            w = w * np.array([class_weight.get(c, 1.) for c in present])[index]
        elif class_weight is not None:
            raise ValueError('expected balanced or a class weight mapping')
        target = index[:, None] if len(present) == 2 else np.eye(len(present))[index]
        rows, icpt = _regression(X, target, w, C, kind)
        if kind == "noul":
            return cls(kind, rows[0].tolist(), icpt.tolist(), 1, n_side)
        # Choice: map fitted classes back to the full option list; absent options get a very low logit.
        k = original.shape[1]
        coef = [[0.0] * X.shape[1] for _ in range(k)]
        intercept = [-1e3] * k
        if len(present) == 2:
            rows = np.vstack([-rows[0] / 2, rows[0] / 2])
            icpt = np.array([-icpt[0] / 2, icpt[0] / 2])
        for r, c in enumerate(present):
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
