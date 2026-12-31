"""Compare joint programs on check examples and optional nested fit predictions."""

from __future__ import annotations

import dspy
import numpy as np

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.decisions import decide, uncorrected
from dspy_side_questions.fitting import FieldFit


def nested_decisions(run, adapter, best, options):
    """Refit each available method without the held fold, including penalty and calibration.

    Questions are frozen after search. This measures fit generalization conditional on
    those questions. The proposer has already seen training examples.
    """
    examples = adapter.fitset
    raw = run.raw_answers(examples)
    questions = adapter.questions(best)
    side = run.prober.side_matrix(examples, questions, adapter.originals)
    result = {}
    for name, field in adapter.fields.items():
        original = field.original
        asked = field.original_answers(examples, questions)
        base = [uncorrected(original, r) for r in raw[name]]
        choices = result[name] = {option: [None] * len(examples) for option in options[name]}
        for k in np.unique(field.folds):
            held = np.flatnonzero(field.folds == k)
            train = np.flatnonzero(field.folds != k)
            # Renumber the remaining folds without moving any example or splitting a group.
            inner = np.unique(field.folds[train], return_inverse=True)[1]
            fit = FieldFit(
                field.prober,
                original,
                field.targets,
                [examples[i] for i in train],
                field.max_questions,
                field.C,
                class_weight=field.class_weight,
                target_cuts=field.target_cuts,
                originals=field.originals,
                folds=inner,
            )
            configs = {"student": run.configs[name], "side_questions": run.configs[name]}
            if "reanchor_only" in choices:
                configs["reanchor_only"] = fit.reanchor() or run.configs[name]
            if "side_questions" in choices:
                corrected = fit.combiner(best[COMPONENT]).predict(asked[held], side[held])
            for option, values in choices.items():
                for j, i in enumerate(held):
                    value = corrected[j] if option == "side_questions" else base[i]
                    values[i] = decide(run.kinds[name], original, configs[option], value, raw[name][i])
    return result


def reward(run, dataset_metric, examples, preds):
    if dataset_metric is not None:
        outputs = run.outputs(examples, preds)
        with run._callbacks.phase("metric"):
            return float(dataset_metric(examples, outputs))
    return float(np.mean(run.scores(examples, preds)))


class Selection:
    """Compare one field at a time while scoring the student's complete forward pass."""

    def __init__(self, run, options, checkset, dataset_metric, fitset, nested):
        self.run, self.options, self.checkset = run, options, checkset
        self.dataset_metric, self.fitset, self.nested = dataset_metric, fitset, nested
        self._check = {}
        self._fit = {}

    def predictions(self, choice):
        return self.run.predictions(
            self.checkset,
            {n: self.options[n][c].answers for n, c in choice.items()},
            {n: self.options[n][c].config for n, c in choice.items()},
        )

    def check(self, choice):
        key = tuple(choice[n] for n in self.run.names)
        if key not in self._check:
            self._check[key] = reward(self.run, self.dataset_metric, self.checkset, self.predictions(choice))
        return self._check[key]

    def evidence(self, choice, check=None):
        if check is None:
            check = self.check(choice)
        if self.nested is None:
            return dict(check=check, score=check)
        key = tuple(choice[n] for n in self.run.names)
        if key not in self._fit:
            preds = [
                dspy.Prediction(**{n: self.nested[n][c][i] for n, c in choice.items()}) for i in range(len(self.fitset))
            ]
            self._fit[key] = reward(self.run, self.dataset_metric, self.fitset, preds)
        fit = self._fit[key]
        return dict(check=check, cross_fitted=fit, score=(check + fit) / 2)

    def select(self, evaluate=None):
        """Two sweeps, keeping the incumbent on ties. Options are in student-first order."""
        evaluate = evaluate or self.evidence
        chosen = {n: "student" for n in self.run.names}
        best = evaluate(chosen)
        for _ in range(2):
            changed = False
            for n in self.run.names:
                for option in self.options[n]:
                    if option != chosen[n]:
                        trial = {**chosen, n: option}
                        scores = evaluate(trial)
                        if scores["score"] > best["score"] + 1e-12:
                            chosen, best, changed = trial, scores, True
            if not changed:
                break
        return chosen, best

    def diagnostics(self, chosen, option_order, proposed, retained, assembled_preds):
        """Change one field of the final mix at a time. Count changes on the per-item metric."""
        best = self.evidence(chosen)["score"]
        fields = {}
        for name, winner in chosen.items():
            alternatives = {}
            gaps = []
            for option in option_order:
                if option not in self.options[name]:
                    if option == "reanchor_only":
                        reason = "no_valid_reanchor"
                    else:
                        reason = "no_active_weights" if proposed else "empty_list"
                    alternatives[option] = dict(reason=reason)
                    continue
                evidence = self.evidence({**chosen, name: option})
                gap = best - evidence["score"]
                if option == winner:
                    reason = "selected"
                else:
                    gaps.append(gap)
                    if abs(gap) <= 1e-12:
                        reason = "tie"
                    else:
                        # Two coordinate sweeps can stop short of a local optimum.
                        reason = "lower_score" if gap > 0 else "sweep_limit"
                alternatives[option] = dict(reason=reason, gap=gap, **evidence)
            fields[name] = dict(winner=winner, margin=min(gaps, default=None), options=alternatives)

        student = self.predictions({n: "student" for n in chosen})
        before = np.asarray(self.run.scores(self.checkset, student))
        after = assembled_preds if assembled_preds is not None else self.predictions(chosen)
        delta = self.run.scores(self.checkset, after) - before
        changes = dict(
            improved=int(np.sum(delta > 1e-12)),
            regressed=int(np.sum(delta < -1e-12)),
            unchanged=int(np.sum(np.abs(delta) <= 1e-12)),
            comparison="assembled" if assembled_preds is not None else "selected",
        )
        return dict(fields=fields, proposed=proposed, retained=retained, check_changes=changes)

    def stability(self, chosen):
        """Leave out one check unit. Freeze all fits, questions and nested evidence."""
        grouped = self.run.groups is not None
        groups = self.run.groups[2] if grouped else range(len(self.checkset))
        ids, codes = np.unique(groups, return_inverse=True)
        counts = np.bincount(codes)
        cached = {}
        changed = 0
        evaluated = 0
        fields = {n: 0 for n in chosen}

        def evaluate(choice):
            key = tuple(choice[n] for n in self.run.names)
            if key not in cached:
                preds = self.predictions(choice)
                if self.dataset_metric is None:
                    # Compute every leave-one-out mean in linear time for this choice.
                    scores = self.run.scores(self.checkset, preds)
                    totals = np.bincount(codes, weights=scores)
                    cached[key] = (sum(scores) - totals) / (len(scores) - counts)
                else:
                    cached[key] = self.run.outputs(self.checkset, preds)
            if self.dataset_metric is None:
                check = float(cached[key][omit])
            else:
                try:
                    with self.run._callbacks.phase("metric"):
                        check = float(self.dataset_metric(subset, [cached[key][i] for i in keep]))
                except (ValueError, ZeroDivisionError) as exc:
                    raise UndefinedSubset from exc
            evidence = self.evidence(choice, check)
            if not np.isfinite(evidence["score"]):
                raise UndefinedSubset
            return evidence

        for omit in range(len(ids)) if len(ids) > 1 else ():
            if self.dataset_metric is not None:
                keep = np.flatnonzero(codes != omit)
                subset = [self.checkset[i] for i in keep]
            try:
                trial, _ = self.select(evaluate)
            except UndefinedSubset:
                continue
            evaluated += 1
            changed += trial != chosen
            for n in fields:
                fields[n] += trial[n] != chosen[n]
        return dict(
            unit="group" if grouped else "row",
            units=len(ids),
            evaluated=evaluated,
            skipped=len(ids) - evaluated,
            changed=changed,
            by_field=fields,
            change_rate=changed / evaluated if evaluated else None,
        )


class UndefinedSubset(Exception):
    """A check subset does not support the supplied metric."""
