"""Fitting one output field's combiner for a list of side questions."""

from __future__ import annotations

import random
from typing import Callable

import numpy as np

from dspy_side_questions.backend import Prober, example_id
from dspy_side_questions.combiner import Combiner, best_answers, metric_targets
from dspy_side_questions.decisions import EPS
from dspy_side_questions.questions import Question, parse_questions

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


class FieldFit:
    """One output field's combiner for each list of side questions, fitted on the fit set.

    A list of side questions arrives as its JSON text, which also keys the caches. With C=None, the
    combiner's penalty is chosen per list by cross-fitted loss. Fit-set examples are scored with
    cross-fitted predictions (weights fitted on the other folds), so search scores on the fit set
    are held-out scores. Other examples, such as the valset, are scored with the full-fit combiner.

    targets(examples) returns an (n, answers) array: the metric's score for each possible answer to
    the original question on each example. The combiner is fitted on these scores (see metric_targets).
    score_fn(examples, levels) scores a Score field's decided levels when fitting its cut points; it
    defaults to looking the levels up in targets.
    """

    def __init__(self, prober: Prober, original: Question, targets: Callable, fitset, max_questions: int = 10,
                 C: float | None = 1.0, seed: int = 0, class_weight=None, n_folds: int = 5,
                 score_fn: Callable | None = None, target_cuts: list[float] | None = None):
        self.prober, self.original, self.targets = prober, original, targets
        self.fitset, self.max_questions, self.C = fitset, max_questions, C
        self.class_weight = class_weight
        self.target_cuts = list(target_cuts) if target_cuts else [i + 0.5 for i in range(original.size - 1)]
        self.score_fn = score_fn or self._level_score
        self.reserved = {original.name}
        self._fits: dict[str, Combiner] = {}
        self._oof_preds: dict[str, dict[str, np.ndarray]] = {}
        self._penalties: dict[str, float] = {}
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
        """The best answer per example by the metric."""
        return best_answers(self.original.kind, self.targets(examples))

    def _level_score(self, examples, levels):
        decided = (np.asarray(levels, dtype=float)[:, None] >= np.array(self.target_cuts)[None, :]).sum(1)
        return self.targets(examples)[np.arange(len(examples)), decided]

    def questions(self, text: str) -> list[Question]:
        return parse_questions(text, self.max_questions, reserved=self.reserved)

    def original_answers(self, examples) -> np.ndarray:
        return self.prober.answers(examples, [self.original])[0]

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
        return (self.original_answers(self.fitset), self.prober.side_matrix(self.fitset, self.questions(text)),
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
                original, side, m = self._fit_inputs(text)
                self._penalties[text] = min(
                    C_GRID, key=lambda C: (round(self._fit_loss(self._cross_fit(original, side, m, C), m), 6), C))
        return self._penalties[text]

    def combiner(self, text: str) -> Combiner:
        if text not in self._fits:
            original, side, m = self._fit_inputs(text)
            comb = self._fit(original, side, m, self.penalty(text))
            if self.original.kind == "score" and self.folds is not None:
                comb.knots = self._fit_knots(self._cross_fit(original, side, m, self.penalty(text)))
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

    def oof_predictions(self, text: str) -> dict[str, np.ndarray]:
        """Cross-fitted prediction per fit-set example id, cached per list."""
        if text not in self._oof_preds:
            original, side, m = self._fit_inputs(text)
            pred = self._cross_fit(original, side, m, self.penalty(text))
            if self.original.kind == "score":
                pred = self.combiner(text).apply_knots(pred)
            ids = [example_id(self.prober.inputs_of(ex)) for ex in self.fitset]
            self._oof_preds[text] = dict(zip(ids, pred))
        return self._oof_preds[text]

    def run(self, examples, text: str):
        """(questions, combiner, original answers, side answers, prediction) for the examples.
        Fit-set examples get cross-fitted predictions."""
        qs = self.questions(text)
        comb = self.combiner(text)
        original = self.original_answers(examples)
        side = self.prober.side_matrix(examples, qs)
        pred = comb.predict(original, side)
        if self.folds is not None:
            oof = self.oof_predictions(text)
            for i, ex in enumerate(examples):
                eid = example_id(self.prober.inputs_of(ex))
                if eid in oof:
                    pred[i] = oof[eid]
        return qs, comb, original, side, pred
