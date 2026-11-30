"""Fitting one field's combiner to gold labels, on the dspy_side_questions package.

SideQuestions fits combiners to a metric. Several experiments here fit to gold labels instead. LabelFit
gives the package's FieldFit one-hot targets from a label field, so the fit is the package's own:
cross-fitting, the penalty chosen by cross-validation, and fitted cuts for Score fields. It also runs
the package's GEPA adapter with a per-example score function. Methods take a GEPA candidate,
{COMPONENT: <JSON list of side questions>}.
"""

import numpy as np

from dspy_side_questions.adapter import COMPONENT, SideQuestionsAdapter
from dspy_side_questions.fitting import FieldFit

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


def encode_labels(core, examples, label_key: str) -> np.ndarray:
    """Noul: 0 or 1. Choice: the option index. Score: the level index."""
    if core.kind == "noul":
        return np.array([_noul_label(ex[label_key]) for ex in examples])
    if core.kind == "choice":
        index = {str(label): i for i, label in enumerate(core.labels)}
        return np.array([index[str(ex[label_key])] for ex in examples])
    return np.array([float(ex[label_key]) for ex in examples])


def label_scores(core, pred: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Per-example score of combiner output. Noul and Choice: 1 if correct. Score: 1 - |error| / (levels - 1)."""
    if core.kind == "noul":
        return ((pred >= threshold).astype(int) == y).astype(float)
    if core.kind == "choice":
        return (pred.argmax(1) == y).astype(float)
    return 1 - np.abs(pred - y) / (core.size - 1)


def one_hot_targets(core, label_key: str):
    """FieldFit targets: score 1 for the gold answer and 0 for the others."""
    def targets(examples):
        y = encode_labels(core, examples, label_key)
        if not np.allclose(y, np.round(y)):
            raise ValueError(f"{core.name}: Score labels must be whole levels to fit to gold labels.")
        out = np.zeros((len(examples), core.n_answers))
        out[np.arange(len(examples)), np.round(y).astype(int)] = 1.0
        return out

    return targets


class LabelFit:
    """One field's combiner fitted to the gold labels in example[label_key].

    score_fn(examples, pred) scores combiner output per example. It scores GEPA candidates and, for a
    Score field, fits the cuts. It defaults to label_scores.
    """

    def __init__(self, prober, core, label_key: str, fitset, proposer=None, max_questions: int = 10,
                 C: float | None = 1.0, seed: int = 0, class_weight=None, task_context: str = "",
                 n_folds: int = 5, score_fn=None, target_cuts=None):
        self.prober, self.core, self.label_key, self.fitset = prober, core, label_key, fitset
        self.score_fn = score_fn or (lambda examples, pred: label_scores(core, pred, self.labels(examples)))
        self.fit = FieldFit(prober, core, one_hot_targets(core, label_key), fitset, max_questions, C, seed,
                            class_weight, n_folds, score_fn=self.score_fn, target_cuts=target_cuts)
        self.adapter = SideQuestionsAdapter([self.fit], self._judge, proposer, max_questions, task_context)

    def _judge(self, examples, preds):
        return self.score_fn(examples, preds[self.core.name]), None

    def labels(self, examples) -> np.ndarray:
        return encode_labels(self.core, examples, self.label_key)

    def questions(self, candidate):
        return self.fit.questions(candidate[COMPONENT])

    def combiner(self, candidate):
        return self.fit.combiner(candidate[COMPONENT])

    def penalty(self, candidate) -> float:
        return self.fit.penalty(candidate[COMPONENT])

    def core_answers(self, examples) -> np.ndarray:
        return self.fit.original_answers(examples)

    def run(self, examples, candidate):
        """(questions, combiner, original answers, side answers, prediction). Fit-set examples get
        cross-fitted predictions."""
        return self.fit.run(examples, candidate[COMPONENT])

    def train_score(self, candidate) -> float:
        """Mean score on the fit set, cross-fitted when folds are enabled."""
        return float(np.mean(self.score_fn(self.fitset, self.run(self.fitset, candidate)[4])))

    # --- GEPA protocol, from the package's adapter ---

    def evaluate(self, batch, candidate, capture_traces=False):
        return self.adapter.evaluate(batch, candidate, capture_traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return self.adapter.make_reflective_dataset(candidate, eval_batch, components_to_update)

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        return self.adapter.propose_new_texts(candidate, reflective_dataset, components_to_update)
