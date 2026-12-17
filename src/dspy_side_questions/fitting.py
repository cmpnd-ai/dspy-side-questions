"""Fitting one output field's combiner for a list of side questions."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import numpy as np

from dspy_side_questions.backend import Prober
from dspy_side_questions.combiner import Combiner, best_answers
from dspy_side_questions.numerics import FieldData, FitResult
from dspy_side_questions.questions import Question, parse_questions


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
                 originals: list[Question] | None = None):
        self.prober, self.original, self.targets = prober, original, targets
        self.fitset, self.max_questions, self.C = fitset, max_questions, C
        self.class_weight = class_weight
        self.target_cuts = list(target_cuts) if target_cuts else [i + 0.5 for i in range(original.size - 1)]
        self.score_fn = partial(score_fn, fitset) if score_fn else None
        self.originals = list(originals) if originals else [original]
        self.reserved = {q.name for q in self.originals}
        self.n_folds, self.seed = n_folds, seed
        self._fits: dict[str, FitResult] = {}
        self._oof_preds: dict[str, dict] = {}

    def _result(self, text: str) -> FitResult:
        if text not in self._fits:
            qs = self.questions(text)
            data = FieldData(kind=self.original.kind, original=self.original_answers(self.fitset, qs),
                             scores=self.targets(self.fitset), labels=self.original.labels,
                             target_cuts=self.target_cuts, class_weight=self.class_weight,
                             n_folds=self.n_folds, seed=self.seed)
            side = self.prober.side_matrix(self.fitset, qs, self.originals)
            self._fits[text] = data.fit(side, self.C, self.score_fn)
        return self._fits[text]

    def penalty(self, text: str) -> float:
        return self._result(text).C

    def combiner(self, text: str) -> Combiner:
        return self._result(text).combiner

    def reanchor(self) -> dict | None:
        return self._result('[]').reanchor

    def labels(self, examples) -> np.ndarray:
        """The best answer per example by the metric."""
        return best_answers(self.original.kind, self.targets(examples))

    def questions(self, text: str) -> list[Question]:
        return parse_questions(text, self.max_questions, reserved=self.reserved)

    def original_answers(self, examples, questions: list[Question] = ()) -> np.ndarray:
        """The original question's answers, from a request with the original questions and `questions`."""
        asked = self.prober.answers(examples, self.originals + list(questions))
        return asked[[q.name for q in self.originals].index(self.original.name)]

    def run(self, examples, text: str) -> FieldRun:
        """The list's combiner applied to the examples. Fit-set examples get cross-fitted predictions."""
        qs = self.questions(text)
        comb = self.combiner(text)
        original = self.original_answers(examples, qs)
        side = self.prober.side_matrix(examples, qs, self.originals)
        pred = comb.predict(original, side)
        predictions = self._result(text).oof
        if predictions is not None:
            if text not in self._oof_preds:
                self._oof_preds[text] = dict(zip(self.prober.ids(self.fitset), predictions))
            oof = self._oof_preds[text]
            for i, eid in enumerate(self.prober.ids(examples)):
                if eid in oof:
                    pred[i] = oof[eid]
        return FieldRun(qs, comb, original, side, pred)
