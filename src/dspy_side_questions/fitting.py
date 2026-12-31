"""Fitting one output field's combiner for a list of side questions."""

from __future__ import annotations

import random
from typing import Callable, NamedTuple

import numpy as np

from dspy_side_questions.backend import Prober
from dspy_side_questions.combiner import Combiner, best_answers, metric_targets
from dspy_side_questions.decisions import EPS
from dspy_side_questions.questions import Question, parse_questions

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


class FieldRun(NamedTuple):
    """One field's combiner applied to a batch of examples."""

    questions: list[Question]
    combiner: Combiner
    original: np.ndarray
    side: np.ndarray
    prediction: np.ndarray


class FieldFit:
    """One output field's combiner for each list of side questions, fitted on the fit set.

    A list of side questions arrives as its JSON text, which also keys the caches. With C=None, the
    combiner's penalty is chosen per list by cross-fitted loss. Fit-set examples are scored with
    cross-fitted predictions (weights fitted on the other folds), so search scores on the fit set
    are held-out scores. Other examples, such as the valset, are scored with the full-fit combiner.

    targets(examples) returns an (n, answers) array: the metric's score for each possible answer to
    the original question on each example. The combiner is fitted on these scores (see metric_targets).
    score_fn(examples, levels) scores a Score field's decided levels when fitting its cut points; it
    defaults to looking the levels up in targets. originals lists every original question in the
    program, because they always travel together in a request; it defaults to this field's own.
    """

    def __init__(self, prober: Prober, original: Question, targets: Callable, fitset, max_questions: int = 10,
                 C: float | None = 1.0, seed: int = 0, class_weight=None, n_folds: int = 5,
                 score_fn: Callable | None = None, target_cuts: list[float] | None = None,
                 originals: list[Question] | None = None, folds: np.ndarray | None = None):
        self.prober, self.original, self.targets = prober, original, targets
        self.fitset, self.max_questions, self.C = fitset, max_questions, C
        self.class_weight = class_weight
        self.target_cuts = list(target_cuts) if target_cuts else [i + 0.5 for i in range(original.size - 1)]
        self.score_fn = score_fn or self._level_score
        self.originals = list(originals) if originals else [original]
        self.reserved = {q.name for q in self.originals}
        self._fits: dict[str, Combiner] = {}
        self._oof_preds: dict[str, dict[str, np.ndarray]] = {}
        self._cross_fits: dict[tuple[str, float], np.ndarray] = {}
        self._penalties: dict[str, float] = {}
        self._reanchor: dict | None | bool = False
        self.folds = self._assign_folds(n_folds, seed) if folds is None else folds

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
        """The best answer per example by the metric."""
        return best_answers(self.original.kind, self.targets(examples))

    def _level_score(self, examples, levels):
        decided = (np.asarray(levels, dtype=float)[:, None] >= np.array(self.target_cuts)[None, :]).sum(1)
        return self.targets(examples)[np.arange(len(examples)), decided]

    def questions(self, text: str) -> list[Question]:
        return parse_questions(text, self.max_questions, reserved=self.reserved)

    def original_answers(self, examples, questions: list[Question] = ()) -> np.ndarray:
        """The original question's answers, from a request with the original questions and `questions`."""
        asked = self.prober.answers(examples, self.originals + list(questions))
        return asked[[q.name for q in self.originals].index(self.original.name)]

    def _fit(self, original, side, scores, C: float) -> Combiner:
        rows, y, w = metric_targets(self.original.kind, scores)
        return Combiner.fit(self.original.kind, original[rows], side[rows], y, C, self.class_weight, w)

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

    def _cross_fitted(self, text: str, C: float, inputs=None) -> np.ndarray:
        """The cross-fitted predictions for a list at one penalty, cached. Callers must not modify them."""
        if (text, C) not in self._cross_fits:
            self._cross_fits[(text, C)] = self._cross_fit(*(inputs or self._fit_inputs(text)), C)
        return self._cross_fits[(text, C)]

    def _fit_loss(self, pred, scores) -> float:
        """Weighted cross-entropy of the target answers (Noul, Choice) or squared error (Score)."""
        rows, y, w = metric_targets(self.original.kind, scores)
        if not len(rows):
            return 0.0
        if self.original.kind == "choice":
            loss = -np.log(np.clip(pred[rows, y.astype(int)], EPS, 1))
        elif self.original.kind == "noul":
            p = np.clip(pred[rows], EPS, 1 - EPS)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        else:
            loss = (pred[rows] - y) ** 2
        return float((w * loss).sum() / w.sum())

    def _fit_inputs(self, text: str):
        qs = self.questions(text)
        return (self.original_answers(self.fitset, qs), self.prober.side_matrix(self.fitset, qs, self.originals),
                self.targets(self.fitset))

    def penalty(self, text: str) -> float:
        """The combiner's C for this list, cached per list.

        A fixed C is used as given. With C=None, each C in C_GRID is scored by the cross-fitted loss on
        the fit set, and the lowest loss wins, preferring the stronger penalty on ties. The penalty
        decides how many questions keep a nonzero weight.
        """
        if self.C is not None:
            return self.C
        if text not in self._penalties:
            if self.folds is None or not self.questions(text):
                self._penalties[text] = 1.0
            else:
                inputs = self._fit_inputs(text)
                self._penalties[text] = min(C_GRID, key=lambda C: (
                    round(self._fit_loss(self._cross_fitted(text, C, inputs), inputs[2]), 6), C))
        return self._penalties[text]

    def combiner(self, text: str) -> Combiner:
        if text not in self._fits:
            original, side, m = self._fit_inputs(text)
            comb = self._fit(original, side, m, self.penalty(text))
            if self.original.kind == "score" and self.folds is not None:
                comb.knots = self._fit_knots(self._cross_fitted(text, self.penalty(text), (original, side, m)))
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

        def knots(cuts):
            return [[c, t] for c, t in zip(cuts, target)]

        def score(cuts):
            return float(np.mean(self.score_fn(self.fitset, Combiner(
                "score", [], [], 1, 0, self.original.size, knots(cuts)).apply_knots(values))))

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

    def reanchor(self) -> dict | None:
        """The field's reanchored decision parameters, in DSPy's Predict.fields form: a threshold (Noul),
        cuts on the mean level index (Score) or a weight per option (Choice). None when the fit reverses
        the model's answer, which no decision parameter can express.

        Noul and Score convert the combiner with no side questions exactly. Choice fits a restricted
        combiner, one scale on the log probabilities plus a bias per option, which converts exactly
        into weights."""
        if self._reanchor is False:
            kind = self.original.kind
            if kind == "choice":
                original, m = self.original_answers(self.fitset), self.targets(self.fitset)
                self._reanchor = _choice_weights(original, m, [str(label) for label in self.original.labels])
            else:
                comb = self.combiner("[]")
                slope, bias = float(comb.coef[0]), float(comb.intercept[0])
                if slope < 0:
                    self._reanchor = None
                elif kind == "noul":
                    p = 1 / (1 + np.exp(bias / slope)) if slope > 0 else (0.0 if bias >= 0 else 1.0)
                    self._reanchor = {"threshold": float(p)}
                else:
                    self._reanchor = {"cuts": _invert_cuts(comb, self.target_cuts, self.original.size)}
        return self._reanchor

    def oof_predictions(self, text: str) -> dict[str, np.ndarray]:
        """Cross-fitted prediction per fit-set example id, cached per list."""
        if text not in self._oof_preds:
            pred = self._cross_fitted(text, self.penalty(text))
            if self.original.kind == "score":
                pred = self.combiner(text).apply_knots(pred)
            self._oof_preds[text] = dict(zip(self.prober.ids(self.fitset), pred))
        return self._oof_preds[text]

    def run(self, examples, text: str) -> FieldRun:
        """The list's combiner applied to the examples. Fit-set examples get cross-fitted predictions."""
        qs = self.questions(text)
        comb = self.combiner(text)
        original = self.original_answers(examples, qs)
        side = self.prober.side_matrix(examples, qs, self.originals)
        pred = comb.predict(original, side)
        if self.folds is not None:
            oof = self.oof_predictions(text)
            for i, eid in enumerate(self.prober.ids(examples)):
                if eid in oof:
                    pred[i] = oof[eid]
        return FieldRun(qs, comb, original, side, pred)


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
