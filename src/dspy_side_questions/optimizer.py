"""SideQuestions: the DSPy optimizer."""

from __future__ import annotations

import copy
from functools import wraps
import random
import warnings
from typing import Any, Callable, NamedTuple

import dspy
import gepa
import numpy as np
from dspy.adapters.types.decision import decision_type
from dspy.teleprompt.teleprompt import Teleprompter
from gepa.utils.stop_condition import MaxCandidateProposalsStopper

from dspy_side_questions.adapter import COMPONENT, SideQuestionsAdapter
from dspy_side_questions.backend import DSPyDecisionBackend, Prober, example_id, map_in_context
from dspy_side_questions.callbacks import _CallbackList
from dspy_side_questions.combiner import Combiner
from dspy_side_questions.decisions import (decide, decision_config, decision_fields, forced_decision,
                                           original_question, uncorrected)
from dspy_side_questions.fitting import FieldFit
from dspy_side_questions.groups import group_folds, grouped_split
from dspy_side_questions.program import (InputCapture, ProgramRunner, SideQuestionsPredict, find_predict,
                                         replace_predict)
from dspy_side_questions.reflection import QuestionsProposer, llm_proposer, task_context_from_signature
from dspy_side_questions.selection import Selection, nested_decisions, reward
from dspy_side_questions.run_log import GEPAEvents, GEPALogger, RunLog


def _metric_result(metric, example, prediction) -> tuple[float, str | None]:
    """The metric's score, and its feedback text when it returns a dspy.Prediction with `feedback`."""
    verdict = metric(example, prediction)
    if hasattr(verdict, "score"):
        return float(verdict.score), getattr(verdict, "feedback", None) or None
    return float(verdict), None


class _Option(NamedTuple):
    """One way to decide a field on the check set."""

    combiner: Combiner | None
    config: dict           # decision parameters, in Predict.fields form
    answers: Any           # corrected answers, one per check example


class _Run:
    """One compile: the student's decision fields, the answer cache, and the path from a field-level
    prediction through the student's forward to the metric."""

    def __init__(self, student, metric, map_fn, callbacks: _CallbackList | None = None):
        self.path, predict = find_predict(student)
        self.predict, self.signature = predict, predict.signature
        self.names = decision_fields(self.signature)
        lm = predict.lm or dspy.settings.lm
        if lm is None:
            raise ValueError("The student needs a decision LM, bound with set_lm or dspy.configure.")
        self.lm = lm
        self.originals = {n: original_question(predict, n) for n in self.names}
        self.kinds = {n: decision_type(self.signature.output_fields[n]) for n in self.names}
        self.configs = {n: decision_config(predict, n) for n in self.names}
        self._callbacks = callbacks if callbacks is not None else _CallbackList()
        fields = list(self.signature.input_fields)
        # A wrapper may transform its inputs, so its forward supplies what the Predict sees.
        if self.path == "self":
            inputs = fields
        else:
            capture = InputCapture(student, self.path, fields)

            def captured_inputs(example):
                with self._callbacks.phase("capture"):
                    return capture(example)

            inputs = captured_inputs
        backend = DSPyDecisionBackend(self.signature, lm, predict.demos)
        if hasattr(backend, "on_probe"):
            backend.on_probe = lambda event: self._callbacks.emit("on_probe", event)
        self.prober = Prober(backend, inputs)
        self.runner = ProgramRunner(student, self.path)
        self.metric, self.map = metric, map_fn
        self.groups = None
        self._answer_scores = {n: {} for n in self.names}
        self._outputs: dict[tuple, tuple] = {}
        self._results: dict[tuple, tuple] = {}

    def raw_answers(self, examples) -> dict[str, np.ndarray]:
        return dict(zip(self.names, self.prober.answers(examples, list(self.originals.values()))))

    def predictions(self, examples, corrected: dict, configs: dict | None = None) -> list:
        """The Predict-level prediction for each example, from each field's corrected answers and its
        decision parameters (the student's own by default)."""
        raw = self.raw_answers(examples)
        configs = configs or self.configs
        return [dspy.Prediction(**{n: decide(self.kinds[n], self.originals[n], configs[n], corrected[n][i],
                                             raw[n][i]) for n in self.names}) for i in range(len(examples))]

    def _key(self, example, pred) -> tuple:
        return (id(example), *(pred[n].model_dump_json() for n in self.names))

    def output(self, example, pred):
        """What the student's forward returns for a prediction. The forward runs once per example and
        prediction; the same pair is scored many times while options are compared."""
        key = self._key(example, pred)
        if key not in self._outputs:
            # Holding the example keeps its id() from being reused.
            if self.runner.fixed is not None:
                with self._callbacks.phase("replay"):
                    out = self.runner(example, pred)
            else:
                out = self.runner(example, pred)
            self._outputs[key] = (example, out)
        return self._outputs[key][1]

    def result(self, example, pred) -> tuple[float, str | None]:
        """The metric's (score, feedback) for a prediction, through the student's forward. The metric
        runs once per example and prediction."""
        key = self._key(example, pred)
        if key not in self._results:
            out = self.output(example, pred)
            with self._callbacks.phase("metric"):
                self._results[key] = _metric_result(self.metric, example, out)
        return self._results[key]

    def outputs(self, examples, preds) -> list:
        return self.map(lambda pair: self.output(*pair), list(zip(examples, preds)))

    def scores(self, examples, preds) -> list[float]:
        return [r[0] for r in self.map(lambda pair: self.result(*pair), list(zip(examples, preds)))]

    def judge(self, examples, corrected: dict):
        """(scores, feedback) for the joint prediction, through the student's forward."""
        preds = self.predictions(examples, corrected)
        results = self.map(lambda pair: self.result(*pair), list(zip(examples, preds)))
        return [r[0] for r in results], [r[1] for r in results]

    def student_decisions(self, examples) -> list[dict]:
        raw = self.raw_answers(examples)
        return [{n: decide(self.kinds[n], self.originals[n], self.configs[n], uncorrected(self.originals[n], raw[n][i]),
                           raw[n][i]) for n in self.names} for i in range(len(examples))]

    def answer_scores(self, name: str):
        """targets(examples) for one field: the metric's score for each possible answer, cached per example.
        The other fields stay at the student's answers."""
        original, cache = self.originals[name], self._answer_scores[name]

        def targets(examples):
            ids = self.prober.ids(examples)
            todo = list({eid: ex for eid, ex in zip(ids, examples) if eid not in cache}.items())
            if todo:
                base = self.student_decisions([ex for _, ex in todo]) if len(self.names) > 1 else [{} for _ in todo]

                def score(job):
                    j, a = job
                    pred = dspy.Prediction(**{**base[j], name: forced_decision(self.kinds[name], original, a)})
                    return self.result(todo[j][1], pred)[0]

                jobs = [(j, a) for j in range(len(todo)) for a in range(original.n_answers)]
                for (j, a), value in zip(jobs, self.map(score, jobs)):
                    cache.setdefault(todo[j][0], np.zeros(original.n_answers))[a] = value
            return np.array([cache[eid] for eid in ids])

        return targets


def _legacy_fold_keyword(init):
    """Catch duplicate names before Python supplies the default fold count."""

    @wraps(init)
    def wrapped(*args, **kwargs):
        if "n_folds" in kwargs:
            if "cross_validation_folds" in kwargs:
                raise TypeError("Specify only one of cross_validation_folds and n_folds.")
            warnings.warn("n_folds is deprecated. Pass cross_validation_folds.", DeprecationWarning, stacklevel=2)
            kwargs["cross_validation_folds"] = kwargs.pop("n_folds")
        return init(*args, **kwargs)

    return wrapped


class SideQuestions(Teleprompter):
    """Optimizer: do additional yes/no questions improve a decision program on the user's metric?

    The program's Predict may have one or more decision output fields (Noul, Choice or Score). GEPA
    searches over one shared list of side questions, proposed by the reflection LM; every field gets
    its own combiner, and the metric scores every candidate's joint prediction. The metric is the only
    supervision. To fit a field's combiner, the metric scores every possible answer to that field on
    each training example, with the program's other fields at the student's answers. After the search,
    each field picks one of three options on a check set the search never saw: the student's answer,
    its answer reanchored (DSPy's threshold, cuts or weights, refitted on the metric), or its
    side-question combiner. Fields are chosen one at a time to maximize the metric, preferring the
    simpler option on ties. compile() returns a copy of the student. A reanchored field gets new
    decision parameters on the student's Predict; the Predict becomes a SideQuestionsPredict only when
    a field uses side questions. `report` records the comparison.

    Args:
        metric: Per-example metric, as in dspy.Evaluate: metric(example, prediction) -> a number, or a
            dspy.Prediction with `score` and optional `feedback`. Feedback text reaches the reflection LM.
            With several fields, it scores the whole prediction.
        reflection_lm: The LM that proposes side questions.
        questions_proposer: Replaces the default proposer (see reflection.QuestionsProposer). With
            one, reflection_lm is optional.
        dataset_metric: Optional dataset-level metric, dataset_metric(examples, predictions) -> number,
            used for the final comparison instead of the mean of `metric` (Spearman, F1, QWK).
        max_questions: Side questions per candidate. None means 10 for one field and 15 for several.
        max_proposals: GEPA iterations, each with at most one reflection call.
        reflection_minibatch_size: Training examples per GEPA minibatch, capped at the trainset size.
        check_fraction: Share of the valset held out from the search for the final comparison.
            Zero compares on the same valset GEPA used to select, which favors the side questions.
        C: Inverse regularization strength. None selects it by cross-validation for each field and candidate.
        class_weight: Class weighting for Noul and Choice outputs.
        cross_validation_folds: Number of training folds. Each fold is scored using weights fitted
            on the other folds. Defaults to 5. Blended selection requires at least 3.
        num_threads: Concurrent metric calls.
        group_by: Example field name or callable returning a group ID. Keep groups together
            across partitions and use shared, group-disjoint fit folds for every output.
        selection: "check" uses check reward. "blended" gives equal weight to check and
            nested cross-fitted training reward after the question list is frozen.
        verify_assembled: Score the pruned request on check examples after selection.
            May need one more decision call per check example. Does not change the choice.
        diagnostics: Report per-field margins, alternatives and per-example check changes.
        report_stability: Repeat selection omitting one check group (or row) at a time.
        log_dir: A folder for the run's progress, checkpoints and result (see run_log). Calling compile
            again with the same log_dir and the same student, data and settings resumes the run from
            GEPA's last checkpoint, written at the start of each round with the decision model's answers.
            Raising max_proposals continues a finished search.
            Progress also goes to the "dspy.side_questions" logger.
    """

    OPTIONS = ("student", "reanchor_only", "side_questions")

    @_legacy_fold_keyword
    def __init__(self, metric, reflection_lm=None, *, questions_proposer: QuestionsProposer | None = None,
                 dataset_metric=None, max_questions: int | None = None, max_proposals: int = 3,
                 reflection_minibatch_size: int = 60, check_fraction: float = 0.5, C: float | None = None,
                 class_weight=None, cross_validation_folds: int = 5, num_threads: int = 8, seed: int = 0,
                 log_dir: str | None = None, observers=(), group_by: str | Callable | None = None,
                 selection: str = "check", verify_assembled: bool = False,
                 diagnostics: bool = False, report_stability: bool = False, **gepa_kwargs):
        super().__init__()
        if "instruction_proposer" in gepa_kwargs:  # the argument's name in 0.1
            warnings.warn("instruction_proposer is deprecated. Pass questions_proposer.", DeprecationWarning,
                          stacklevel=3)
            questions_proposer = questions_proposer or gepa_kwargs.pop("instruction_proposer")
        if questions_proposer is None and reflection_lm is None:
            raise ValueError("Pass a reflection_lm or an questions_proposer.")
        if "run_dir" in gepa_kwargs:
            raise ValueError("Pass log_dir instead of run_dir. GEPA's checkpoint goes in log_dir.")
        self.metric, self.dataset_metric = metric, dataset_metric
        self.reflection_lm = reflection_lm
        self.questions_proposer = questions_proposer or llm_proposer(reflection_lm)
        self.max_questions, self.max_proposals = max_questions, max_proposals
        self.minibatch, self.check_fraction = reflection_minibatch_size, check_fraction
        self.C, self.class_weight, self.seed = C, class_weight, seed
        self.cross_validation_folds = cross_validation_folds
        self.num_threads, self.log_dir = num_threads, log_dir
        if selection not in ("check", "blended"):
            raise ValueError("selection must be 'check' or 'blended'.")
        self.selection = selection
        self.verify_assembled = verify_assembled
        self.diagnostics = diagnostics
        self.report_stability = report_stability
        self.group_by = group_by
        self.observers = list(observers)
        self.gepa_kwargs = gepa_kwargs
        self.report: dict[str, Any] = {}

    def _map(self, fn, items) -> list:
        return map_in_context(fn, items, self.num_threads)

    def compile(self, student, *, trainset, teacher=None, valset=None, checkset=None):
        """Return an optimized copy of the student; the student is unchanged.

        valset: examples for the search and the final comparison. Without one, a third of the trainset
            is held out as the valset.
        checkset: examples for the final comparison. When given, the whole valset goes to the search
            and check_fraction is ignored. With group_by, the sets must have disjoint groups.
        teacher: not supported. SideQuestions takes no teacher program.
        """
        if teacher is not None:
            raise ValueError("SideQuestions takes no teacher program. To change how questions are proposed, "
                             "pass questions_proposer= to SideQuestions().")
        cb = _CallbackList(self.observers)
        run = _Run(student, self.metric, self._map, callbacks=cb)
        if self.group_by is None:
            trainset, searchset, checkset = self._split(trainset, valset, checkset)
        else:
            (trainset, searchset, checkset), run.groups = grouped_split(
                trainset, valset, checkset, self.group_by, self.check_fraction, self.cross_validation_folds, self.seed,
                blended=self.selection == "blended")
        fit_units = len(set(run.groups[0])) if run.groups is not None else len(trainset)
        if self.selection == "blended" and min(self.cross_validation_folds, fit_units) < 3:
            raise ValueError("Blended selection requires at least three training groups and three folds.")
        log = RunLog(self.log_dir)
        log.check_run(self._run_record(run, trainset, searchset, checkset))
        resuming = log.resuming
        run.prober.log = log
        if resuming:
            # GEPA restores its adapter's state once the search starts; the combiners need the answers sooner.
            requests = run.prober.restore(log.checkpoint_adapter_state())
            log.event("restore", f"Restored {requests} decision-model requests from GEPA's checkpoint.",
                      requests=requests)
        log.event("split", f"{'Resuming' if resuming else 'Starting'}: {len(trainset)} fit, {len(searchset)} search "
                  f"and {len(checkset)} check examples.", resume=resuming, fit=len(trainset),
                  search=len(searchset), check=len(checkset))
        cb.emit("on_split", {"trainset": trainset, "searchset": searchset, "checkset": checkset, "run": run})
        adapter, result = self._search(run, trainset, searchset, log, cb)
        search_calls = run.prober.backend.calls
        best = result.best_candidate
        questions, options = self._options(run, adapter, best, checkset)
        nested = nested_decisions(run, adapter, best, options) if self.selection == "blended" else None
        selector = Selection(run, options, checkset, self.dataset_metric, trainset, nested)
        chosen, evidence = selector.select()
        selected = evidence["check"]
        log.event("selected", "Chose " + ", ".join(f"{n}: {c}" for n, c in chosen.items())
                  + f"; check score {selected:.3f}.", chosen=chosen, score=selected)
        kept, combiners, configs = self._keep(run, questions, options, chosen)

        def uniform(option):
            return selector.check({n: option if option in options[n] else "student" for n in run.names})

        student_score = uniform("student")
        side_fields = [n for n in run.names if chosen[n] == "side_questions"]
        self.report = {
            "chosen": chosen,
            "check": {"examples": len(checkset), "student": student_score,
                      "reanchor_only": uniform("reanchor_only"),
                      "side_questions": uniform("side_questions") if any("side_questions" in o for o in options.values()) else None,
                      "selected": selected, "metric": "dataset_metric" if self.dataset_metric else "mean of metric"},
            "questions": [q.to_side_json() for q in kept],
            "weights": {n: combiners[n].side_weights() for n in side_fields},
            "reanchored": {n: configs[n] for n in run.names if chosen[n] == "reanchor_only"},
            "accepted_candidates": len(result.candidates) - 1, "val_scores": result.val_aggregate_scores,
            "decision_calls": run.prober.backend.calls,
        }
        if nested is not None:
            self.report["selection"] = dict(method=self.selection, **evidence)
        if run.groups is not None:
            self.report["groups"] = dict(zip(("fit", "search", "check"), [len(set(g)) for g in run.groups]))
        kept_keys = {q.key() for q in kept}
        cb.emit("on_check_complete", {
            "run": run,
            "adapter": adapter,
            "search_result": result,
            "best_candidate": best,
            "checkset": checkset,
            "questions": questions,
            "kept": kept,
            "unused": [q for q in questions if q.key() not in kept_keys],
            "options": options,
            "chosen": chosen,
            "combiners": combiners,
            "configs": configs,
            "student_score": student_score,
            "selected_score": selected,
            "prober": run.prober,
        })
        program = self._build(run, student, kept, combiners, configs, chosen)
        before = run.prober.backend.calls
        assembled_preds = None
        if self.verify_assembled:
            if kept:
                assembled_preds = self._assembled_predictions(run, program, checkset, kept)
                assembled = reward(run, self.dataset_metric, checkset, assembled_preds)
            else:
                assembled_preds = selector.predictions(chosen)
                assembled = selected
            self.report["decision_calls"] = run.prober.backend.calls
            self.report["assembled"] = dict(score=assembled, delta_from_selected=assembled - selected,
                                            decision_calls=run.prober.backend.calls - before)
            log.event("assembled", f"Assembled check score {assembled:.3f}.", **self.report["assembled"])
        if self.diagnostics:
            details = selector.diagnostics(chosen, self.OPTIONS, len(questions), len(kept), assembled_preds)
            details["decision_calls"] = dict(search=search_calls, selection=before - search_calls,
                                             verification=run.prober.backend.calls - before)
            self.report["diagnostics"] = details
            log.event("diagnostics", f"Kept {len(kept)} of {len(questions)} questions.", **details)
        if self.report_stability:
            stability = selector.stability(chosen)
            self.report["stability"] = stability
            log.event("stability", f"Selection changed in {stability['changed']} of {stability['evaluated']} "
                      "valid omissions.", **stability)
        program._compiled = True
        if log.dir is not None:
            log.write_json("report.json", self.report)
            program.save(log.path("program.json"))
        log.event("done", f"Done: {len(kept)} side questions kept, {run.prober.backend.calls} decision-model "
                  "requests in this call.", questions=len(kept), decision_calls=run.prober.backend.calls)
        return program

    def _run_record(self, run: _Run, trainset, searchset, checkset) -> dict:
        """What a run's checkpoint depends on. A resume must match it."""
        def ids(examples):
            return [example_id(ex.toDict()) for ex in examples]

        return {
            **({"report_stability": True} if self.report_stability else {}),
            **({"diagnostics": True} if self.diagnostics else {}),
            **({"verify_assembled": True} if self.verify_assembled else {}),
            **({"selection": self.selection} if self.selection != "check" else {}),
            **({"groups": run.groups} if run.groups is not None else {}),
            "decision_lm": getattr(run.lm, "model", type(run.lm).__name__),
            "signature": {"instructions": run.signature.instructions, "inputs": list(run.signature.input_fields),
                          "questions": [q.key() for q in run.originals.values()]},
            "decision_parameters": run.configs,
            "demos": example_id({"demos": [d.toDict() if hasattr(d, "toDict") else dict(d) for d in run.predict.demos]}),
            "examples": {"fit": example_id({"ids": ids(trainset)}), "search": example_id({"ids": ids(searchset)}),
                         "check": example_id({"ids": ids(checkset)})},
            "settings": {"max_questions": self.max_questions, "reflection_minibatch_size": self.minibatch,
                         "check_fraction": self.check_fraction, "C": self.C, "class_weight": self.class_weight,
                         # Preserve the checkpoint format used before the public argument was renamed.
                         "n_folds": self.cross_validation_folds, "seed": self.seed},
        }

    def _split(self, trainset, valset, checkset):
        """(fit set, search set, check set). Without a valset, a third of the trainset becomes the valset."""
        trainset = list(trainset)
        if valset is None:
            order = list(range(len(trainset)))
            random.Random(self.seed).shuffle(order)
            n_val = len(trainset) // 3
            valset, trainset = [trainset[i] for i in order[:n_val]], [trainset[i] for i in order[n_val:]]
        valset = list(valset)
        if checkset is not None:
            return trainset, valset, list(checkset)
        order = list(range(len(valset)))
        random.Random(self.seed).shuffle(order)
        n_check = int(round(self.check_fraction * len(valset)))
        if not n_check:
            return trainset, valset, valset
        return trainset, [valset[i] for i in order[n_check:]], [valset[i] for i in order[:n_check]]

    def _search(self, run: _Run, trainset, searchset, log: RunLog, callbacks: _CallbackList):
        """GEPA over the shared list of side questions, starting from an empty list."""
        max_questions = self.max_questions or (10 if len(run.names) == 1 else 15)
        folds = None
        if run.groups is not None:
            folds = group_folds(run.groups[0], self.cross_validation_folds, self.seed)
        fields = [FieldFit(run.prober, run.originals[n], run.answer_scores(n), trainset, max_questions, self.C,
                           seed=self.seed, class_weight=self.class_weight, n_folds=self.cross_validation_folds,
                           target_cuts=run.configs[n].get("cuts"), originals=list(run.originals.values()), folds=folds)
                  for n in run.names]
        adapter = SideQuestionsAdapter(fields, run.judge, self.questions_proposer, max_questions,
                                       task_context=task_context_from_signature(run.signature), callbacks=callbacks)
        kwargs = {"stop_callbacks": MaxCandidateProposalsStopper(self.max_proposals), "logger": GEPALogger(),
                  "track_best_outputs": False, **self.gepa_kwargs, "run_dir": log.dir,
                  "callbacks": [*self.gepa_kwargs.get("callbacks", []), GEPAEvents(log, COMPONENT)]}
        result = gepa.optimize(
            seed_candidate={COMPONENT: "[]"}, trainset=trainset, valset=searchset, adapter=adapter,
            max_metric_calls=None, reflection_minibatch_size=min(self.minibatch, len(trainset)),
            seed=self.seed, **kwargs,
        )
        return adapter, result

    def _options(self, run: _Run, adapter: SideQuestionsAdapter, best, checkset):
        """Each field's options on the check set, by option name.
        reanchor_only keeps the model's answer and changes only its decision parameters."""
        questions = adapter.questions(best)
        # The student and a reanchored program ask the original questions alone. A SideQuestionsPredict
        # asks them with the side questions, and a general LLM can answer them differently there.
        raw = run.raw_answers(checkset)
        asked = dict(zip(run.names, run.prober.answers(checkset, adapter.originals + questions)))
        side = run.prober.side_matrix(checkset, questions, adapter.originals)
        options = {}
        for n in run.names:
            answers = [uncorrected(run.originals[n], r) for r in raw[n]]
            options[n] = {"student": _Option(None, run.configs[n], answers)}
            reanchor = adapter.fields[n].reanchor()
            if reanchor is not None:
                options[n]["reanchor_only"] = _Option(None, reanchor, answers)
            comb = adapter.combiner(n, best)
            if questions and any(abs(w) > 1e-6 for w in comb.side_weights()):
                options[n]["side_questions"] = _Option(comb, run.configs[n], comb.predict(asked[n], side))
        return questions, options

    @staticmethod
    def _assembled_predictions(run, program, checkset, kept):
        """Use the same joint request and combiner as inference, including non-side fields."""
        predict = program if run.path == "self" else dict(program.named_predictors())[run.path]
        originals = list(run.originals.values())
        answers = run.prober.answers(checkset, originals + kept)
        side = np.column_stack([a[:, 0] for a in answers[len(originals):]])
        return [predict._combine_vectors({n: a[i] for n, a in zip(run.names, answers)}, side[i:i + 1])
                for i in range(len(checkset))]

    @staticmethod
    def _keep(run: _Run, questions, options, chosen):
        """The side questions a chosen side-question combiner uses, each field's final combiner (None
        without side questions), and each field's decision parameters."""
        side_fields = [n for n in run.names if chosen[n] == "side_questions"]
        keep = sorted({i for n in side_fields for i, w in enumerate(options[n]["side_questions"].combiner.side_weights())
                       if abs(w) > 1e-6})
        combiners = {n: options[n]["side_questions"].combiner.drop_side(keep) if n in side_fields else None
                     for n in run.names}
        configs = {n: options[n][chosen[n]].config for n in run.names}
        return [questions[i] for i in keep], combiners, configs

    @staticmethod
    def _build(run: _Run, student, kept, combiners, configs, chosen):
        """A copy of the student. Reanchored fields get DSPy decision parameters on the student's own
        Predict. The Predict becomes a SideQuestionsPredict only when a field uses side questions."""
        if not any(c == "side_questions" for c in chosen.values()):
            program = student.deepcopy()
            predict = program if run.path == "self" else dict(program.named_predictors())[run.path]
            for n in run.names:
                if chosen[n] == "reanchor_only":
                    predict.fields[n] = {**(predict.fields.get(n) or {}), **configs[n]}
            return program
        replacement = SideQuestionsPredict(run.signature, kept, combiners, **run.predict.config)
        replacement.lm = run.predict.lm
        replacement.demos = list(run.predict.demos)
        # The student's own field overrides come along; reanchored fields get their new parameters on top.
        replacement.fields = copy.deepcopy(run.predict.fields)
        for n in run.names:
            if configs[n]:
                replacement.fields[n] = {**replacement.fields.get(n, {}), **configs[n]}
        replacement.fitted_on = replacement.prompt_id()
        return replace_predict(student, run.path, replacement)
