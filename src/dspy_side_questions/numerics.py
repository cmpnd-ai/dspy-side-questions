"""Stateless candidate fitting. Only NumPy and the standard library are required."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import numpy as np

from dspy_side_questions.combiner import EPS, Combiner, best_answers, metric_targets

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def fit_candidate(*, fields, side, C=None, seed=0, class_weight=None, n_folds=5):
    """Fit every field of one candidate in one JSON-compatible call.

    Rows are in fit-set order. side is an n × questions matrix (n empty rows for the seed).
    Each named field supplies kind, original (n × probabilities), scores (n × possible
    answers), and ordered labels for Choice or optional target_cuts for Score. Noul has
    one probability and two scores, false then true. Only the seed supplies reanchoring.
    """
    side = np.asarray(side, dtype=float)
    if side.ndim != 2 or not len(side) or not np.isfinite(side).all():
        raise ValueError('expected a nonempty matrix of side answers')
    if isinstance(class_weight, dict):
        class_weight = {int(k): v for k, v in class_weight.items()}
    results = {}
    for name, field in fields.items():
        fit = FieldData(**field, class_weight=class_weight, n_folds=n_folds, seed=seed)
        if len(fit.original) != len(side):
            raise ValueError(f'{name}: side and original rows must match')
        result = fit.fit(side, C)
        results[name] = dict(combiner=asdict(result.combiner), C=result.C, reanchor=result.reanchor,
                             oof=None if result.oof is None else result.oof.tolist())
    return results


@dataclass
class FitResult:
    combiner: Combiner
    C: float
    oof: np.ndarray | None
    reanchor: dict | None


class FieldData:
    def __init__(self, *, kind, original, scores, labels=(), target_cuts=None, class_weight=None,
                 n_folds=5, seed=0):
        self.original = np.asarray(original, dtype=float)
        self.scores = np.asarray(scores, dtype=float)
        self.kind, self.labels, self.class_weight = kind, labels, class_weight
        if self.original.ndim != 2 or kind not in ('noul', 'choice', 'score'):
            raise ValueError('expected a matrix of Noul, Choice or Score answers')
        n, self.size = self.original.shape
        if (self.scores.shape != (n, 2 if kind == 'noul' else self.size)
                or (kind == 'noul' and self.size != 1) or (kind != 'noul' and self.size < 2)
                or (kind == 'choice' and len(labels) != self.size)
                or not np.isfinite(self.original).all() or not np.isfinite(self.scores).all()):
            raise ValueError('inconsistent field answers, scores or labels')
        self.target_cuts = target_cuts or [i + .5 for i in range(self.size - 1)]
        if kind == 'score' and len(self.target_cuts) != self.size - 1:
            raise ValueError('expected one cut between each pair of levels')
        self.folds = self._assign_folds(n_folds, seed)

    def fit(self, side, C, score_fn=None):
        inputs = self.original, side, self.scores
        oof = None
        if C is None and self.folds is not None and side.shape[1]:
            # The ascending grid breaks ties in favor of stronger regularization.
            best = np.inf
            for penalty in C_GRID:
                pred = self._cross_fit(*inputs, penalty)
                loss = round(self._fit_loss(pred, self.scores), 6)
                if loss < best:
                    best, C, oof = loss, penalty, pred
        else:
            C = 1.0 if C is None else C
            if self.folds is not None:
                oof = self._cross_fit(*inputs, C)
        comb = self._fit(*inputs, C)
        if self.kind == 'score' and oof is not None:
            comb.knots = self._fit_knots(oof, score_fn or self._level_score)
            oof = comb.apply_knots(oof)
        return FitResult(comb, C, oof, self.reanchor(comb) if not side.shape[1] else None)

    def _assign_folds(self, n_folds: int, seed: int) -> np.ndarray | None:
        """Stratified fold index per fit-set example; None disables cross-fitting."""
        n = len(self.scores)
        k = min(n_folds, n)
        if k < 2:
            return None
        order = list(range(n))
        random.Random(seed).shuffle(order)
        y = best_answers(self.kind, self.scores)
        order.sort(key=lambda i: float(y[i]))  # stable: shuffled within each label
        folds = np.empty(n, dtype=int)
        for pos, i in enumerate(order):
            folds[i] = pos % k
        return folds

    def _level_score(self, levels):
        decided = (np.asarray(levels, dtype=float)[:, None] >= np.array(self.target_cuts)[None, :]).sum(1)
        return self.scores[np.arange(len(levels)), decided]

    def _fit(self, original, side, scores, C: float) -> Combiner:
        rows, y, w = metric_targets(self.kind, scores)
        return Combiner.fit(self.kind, original[rows], side[rows], y, C, self.class_weight, w)

    def _cross_fit(self, original, side, scores, C: float) -> np.ndarray:
        """Prediction for every fit-set example from a combiner fitted on the other folds."""
        pred = None
        for k in range(int(self.folds.max()) + 1):
            held, fit = self.folds == k, self.folds != k
            comb = self._fit(original[fit], side[fit], scores[fit], C)
            p = comb.predict(original[held], side[held])
            if pred is None:
                pred = np.zeros((len(scores), *p.shape[1:]))
            pred[held] = p
        return pred

    def _fit_loss(self, pred, scores) -> float:
        """Weighted cross-entropy of the target answers (Noul, Choice) or squared error (Score)."""
        rows, y, w = metric_targets(self.kind, scores)
        if not len(rows):
            return 0.0
        if self.kind == "choice":
            loss = -np.log(np.clip(pred[rows, y.astype(int)], EPS, 1))
        elif self.kind == "noul":
            p = np.clip(pred[rows], EPS, 1 - EPS)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        else:
            loss = (pred[rows] - y) ** 2
        return float((w * loss).sum() / w.sum())

    def _fit_knots(self, values: np.ndarray, score_fn) -> list:
        """Score only: cuts on the cross-fitted values that maximize the metric over the fit set.

        A regression pulls its predictions toward the middle level, so the default cuts send most items
        to the middle. Coordinate search moves one cut at a time over quantiles of the values, starting
        from the target cuts, and keeps a move only when the mean score rises. Returns [] when the
        target cuts are already best.
        """
        target = self.target_cuts

        def knots(cuts):
            return [[c, t] for c, t in zip(cuts, target)]

        def score(cuts):
            return float(np.mean(score_fn(Combiner(
                "score", [], [], 1, 0, self.size, knots(cuts)).apply_knots(values))))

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

    def reanchor(self, comb) -> dict | None:
        """The field's reanchored decision parameters, in DSPy's Predict.fields form: a threshold (Noul),
        cuts on the mean level index (Score) or a weight per option (Choice). None when the fit reverses
        the model's answer, which no decision parameter can express.

        Noul and Score convert the combiner with no side questions exactly. Choice fits a restricted
        combiner, one scale on the log probabilities plus a bias per option, which converts exactly
        into weights."""
        if self.kind == 'choice':
            return _choice_weights(self.original, self.scores, [str(label) for label in self.labels])
        slope, bias = float(comb.coef[0]), float(comb.intercept[0])
        if slope < 0:
            return None
        if self.kind == 'noul':
            p = .5 - .5 * np.tanh(bias / (2 * slope)) if slope > 0 else (0.0 if bias >= 0 else 1.0)
            return {'threshold': float(p)}
        return {'cuts': _invert_cuts(comb, self.target_cuts, self.size)}


def _invert_cuts(comb: Combiner, target_cuts: list[float], n_levels: int) -> list[float]:
    """Cuts on the raw mean level index that make the same decisions as the combiner's value against
    target_cuts. The combiner's value never falls as the raw index rises, so bisection finds each cut.
    DSPy needs ordered cuts strictly inside the index range."""
    top = n_levels - 1

    def value(x):
        return float(comb.predict(_level_vector(x, n_levels), np.zeros((1, 0)))[0])

    cuts = []
    for c in target_cuts:
        lo, hi = 0.0, float(top)
        if value(lo) >= c:
            x = 0.0
        elif value(hi) < c:
            x = float(top)
        else:
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if value(mid) >= c else (mid, hi)
            x = hi
        cuts.append(x)
    # Cut i stays in [(i + 1) eps, top - (n - i) eps], so cuts piled at either end stay ordered and inside.
    eps, n = 1e-6, len(cuts)
    out = []
    for i, x in enumerate(cuts):
        x = min(max(x, (i + 1) * eps), top - (n - i) * eps)
        if out and x <= out[-1]:
            x = out[-1] + eps
        out.append(x)
    return out


def _level_vector(x: float, n_levels: int) -> np.ndarray:
    """A probability vector over the levels whose mean index is x."""
    v = np.zeros((1, n_levels))
    lo = int(np.floor(x))
    if lo >= n_levels - 1:
        v[0, -1] = 1.0
    else:
        v[0, lo], v[0, lo + 1] = 1 - (x - lo), x - lo
    return v


def _choice_weights(original: np.ndarray, scores: np.ndarray, labels: list[str]) -> dict | None:
    """Fit softmax(scale * log p + bias) to the metric's best answers; weight = exp(bias / scale).

    Scaling every log probability by the same positive number keeps the winner, so the decision is the
    option with the highest p * weight, which is how DSPy applies Choice weights."""
    rows, y, w = metric_targets("choice", scores)
    if not len(rows):
        return None
    L = np.log(np.clip(original[rows], EPS, 1))
    y = y.astype(int)
    v = w / w.sum()
    at = np.arange(len(y))
    k = L.shape[1]
    ridge = 1e-3

    def loss(theta):
        z = theta[0] * L + theta[1:]
        z -= z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        p = np.exp(logp)
        d = p.copy()
        d[at, y] -= 1
        d *= v[:, None]
        grad = np.concatenate([[(d * L).sum()], d.sum(0) + 2 * ridge * theta[1:]])
        return -(v * logp[at, y]).sum() + ridge * (theta[1:] ** 2).sum(), grad, p

    # Newton's method with a backtracking line search. The loss is convex.
    theta = np.concatenate([[1.0], np.zeros(k)])
    value, grad, p = loss(theta)
    for _ in range(100):
        mean = (p * L).sum(1)
        H = np.zeros((k + 1, k + 1))
        H[0, 0] = (v * ((p * L * L).sum(1) - mean ** 2)).sum()
        H[0, 1:] = H[1:, 0] = (v[:, None] * p * (L - mean[:, None])).sum(0)
        H[1:, 1:] = np.diag((v[:, None] * p).sum(0)) - (p * v[:, None]).T @ p + 2 * ridge * np.eye(k)
        step = np.linalg.solve(H + 1e-9 * np.eye(k + 1), grad)
        t = 1.0
        while t > 1e-10:
            trial = loss(theta - t * step)
            if trial[0] <= value - 1e-4 * t * (grad @ step):
                break
            t /= 2
        else:
            break
        gain = value - trial[0]
        theta, (value, grad, p) = theta - t * step, trial
        if gain < 1e-12:
            break
    scale, bias = float(theta[0]), theta[1:]
    if scale <= 1e-6:
        return None
    logw = bias / scale
    weights = np.exp(logw - logw.max())
    return {"weights": {label: float(v) for label, v in zip(labels, weights)}}
