"""Offline coverage of optional selection and evaluation controls."""

import numpy as np
import pytest
import test_side_questions as helpers
from test_side_questions import fixed_proposer, joint_metric, make_examples, student
from dspy_side_questions import SideQuestions
from dspy_side_questions.groups import group_folds, grouped_split


fake = helpers.fake


def grouped(n=120):
    rows = make_examples(n, 13)
    for i, row in enumerate(rows):
        row.group = i // 2
    return rows


def compiler(**kwargs):
    questions = ["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"]
    return SideQuestions(joint_metric, questions_proposer=fixed_proposer(questions), max_proposals=1, **kwargs)


def test_group_folds_and_split():
    rows = grouped()
    parts, groups = grouped_split(rows, None, None, "group", 0.5, 5, 31)
    assert list(map(len, parts)) == [80, 20, 20]
    assert groups == grouped_split(rows, None, None, lambda ex: ex.group, 0.5, 5, 31)[1]
    assert sum(len(set(g)) for g in groups) == 60
    folds = group_folds(groups[0], 5, 31)
    assert np.array_equal(folds[::2], folds[1::2])
    assert np.bincount(folds).tolist() == [16] * 5
    _, shared = grouped_split(rows, None, None, "group", 0, 5, 31)
    assert shared[1] == shared[2]


def test_groups_validate_before_calls(fake):
    rows = grouped()
    with pytest.raises(ValueError, match="more than one"):
        compiler(group_by="group").compile(student(), trainset=rows[:81], valset=rows[81:])
    with pytest.raises(ValueError, match="hashable"):
        compiler(group_by="missing").compile(student(), trainset=rows)
    with pytest.raises(ValueError, match="at least"):
        compiler(group_by="group").compile(student(), trainset=rows[:4])
    assert all(b.calls == 0 for b in fake)


def test_group_compile(fake):
    opt = compiler(group_by=lambda ex: ex.group)
    opt.compile(student(), trainset=grouped())
    assert opt.report["groups"] == dict(fit=40, search=10, check=10)


def test_blended_reuses_answers_and_pools_dataset_metric(fake):
    rows = grouped()
    plain = compiler(group_by="group")
    plain.compile(student(), trainset=rows)
    sizes = []

    def dataset(examples, outputs):
        sizes.append(len(examples))
        return float(np.mean([joint_metric(e, p) for e, p in zip(examples, outputs)]))

    opt = compiler(group_by="group", selection="blended", dataset_metric=dataset)
    opt.compile(student(), trainset=rows)
    assert sorted(fake[0].requests) == sorted(fake[1].requests)
    result = opt.report["selection"]
    assert set(sizes) == {80, 20}
    assert result["check"] == opt.report["check"]["selected"]
    assert result["score"] == (result["check"] + result["cross_fitted"]) / 2
    assert "selection" not in plain.report
    assert "side_questions" in opt.report["chosen"].values()


def test_selection_validation(fake):
    with pytest.raises(ValueError, match="selection"):
        compiler(selection="unknown")
    with pytest.raises(ValueError, match="three"):
        compiler(selection="blended", cross_validation_folds=2).compile(student(), trainset=grouped())
    assert not fake[0].calls


def test_blend_can_break_check_tie(fake):
    def dataset(examples, predictions):
        if len(examples) == 20:
            return 0.5
        return np.mean([joint_metric(ex, p) for ex, p in zip(examples, predictions)])

    for mode in ("check", "blended"):
        opt = compiler(selection=mode, dataset_metric=dataset)
        opt.compile(student(), trainset=grouped())
        assert opt.report["check"]["selected"] == 0.5
        assert ("side_questions" in opt.report["chosen"].values()) == (mode == "blended")


def test_verify_pruned_program_uses_shorter_request(monkeypatch):
    from test_side_questions import FakeBackend
    from dspy_side_questions import optimizer

    class Sensitive(FakeBackend):
        def ask(self, inputs, questions):
            answers = super().ask(inputs, questions)
            if "constant" in answers:
                answers["constant"] = [0.5]
            elif "is_urgent_flag" in answers:
                answers["is_urgent_flag"] = [1 - answers["is_urgent_flag"][0]]
            return answers

    monkeypatch.setattr(optimizer, "DSPyDecisionBackend", Sensitive)
    opt = SideQuestions(
        joint_metric,
        questions_proposer=fixed_proposer(["is_urgent_flag", "constant"]),
        max_proposals=1,
        verify_assembled=True,
    )
    opt.compile(student(), trainset=grouped(240))
    assert [q["name"] for q in opt.report["questions"]] == ["is_urgent_flag"]
    assert opt.report["assembled"]["decision_calls"] == 40
    assert opt.report["assembled"]["delta_from_selected"] < -0.25


def test_verify_unpruned_requests_are_cached(fake):
    opt = compiler(verify_assembled=True, dataset_metric=lambda examples, preds: 1.0)
    opt.compile(student(), trainset=grouped())
    assert opt.report["assembled"] == dict(score=1.0, delta_from_selected=0.0, decision_calls=0)


def test_diagnostics_for_wrapped_program(fake, tmp_path):
    import json
    from test_side_questions import Route, judge, unlabeled

    opt = SideQuestions(
        judge,
        questions_proposer=fixed_proposer(["is_billing", "is_tech", "is_sales"]),
        max_proposals=1,
        selection="blended",
        verify_assembled=True,
        diagnostics=True,
        log_dir=str(tmp_path),
    )
    opt.compile(Route(), trainset=unlabeled(make_examples(240, 5)))
    details = opt.report["diagnostics"]
    assert json.loads((tmp_path / "report.json").read_text())["diagnostics"] == details
    assert sum(details["decision_calls"].values()) == opt.report["decision_calls"]
    assert details["retained"] == len(opt.report["questions"]) <= details["proposed"] == 3
    team = details["fields"]["team"]
    assert team["winner"] == "side_questions" and team["margin"] > 0
    assert team["options"]["student"]["reason"] == "lower_score"
    assert team["options"]["side_questions"]["score"] == opt.report["selection"]["score"]
    changes = details["check_changes"]
    assert changes["comparison"] == "assembled" and changes["improved"] > changes["regressed"]
    assert changes["improved"] + changes["regressed"] + changes["unchanged"] == 40


def test_diagnostics_report_tie_without_switching(fake):
    opt = compiler(diagnostics=True, dataset_metric=lambda examples, preds: 0.5)
    opt.compile(student(), trainset=grouped())
    details = opt.report["diagnostics"]
    assert details["fields"]["urgent"]["options"]["side_questions"]["reason"] == "tie"
    assert details["fields"]["urgent"]["margin"] == 0
    assert details["check_changes"]["unchanged"] == 20
    assert details["retained"] == 0


def test_group_stability_reselects_and_handles_undefined_metric(fake):
    seen = []

    def dataset(rows, preds):
        if len(rows) == 18:
            assert len({e.group for e in rows}) == 9
            seen.append(True)
            if len(seen) == 1:
                raise ValueError("undefined on this subset")
            return 0.0
        return np.mean([joint_metric(e, p) for e, p in zip(rows, preds)])

    opt = compiler(group_by="group", report_stability=True, dataset_metric=dataset)
    opt.compile(student(), trainset=grouped())
    s = opt.report["stability"]
    assert s["unit"] == "group" and s["units"] == 10
    assert s["skipped"] == 1 and s["changed"] == s["evaluated"] == 9
    assert s["change_rate"] == 1 and s["by_field"]["urgent"] == 9
    assert opt.report["chosen"]["urgent"] == "side_questions"


def test_stability_row_mode_is_observational(fake):
    plain = compiler(selection="blended")
    opt = compiler(selection="blended", report_stability=True, diagnostics=True)
    for obj in (plain, opt):
        obj.compile(student(), trainset=grouped())
    assert sorted(fake[0].requests) == sorted(fake[1].requests)
    assert all(opt.report[key] == value for key, value in plain.report.items())
    s = opt.report["stability"]
    assert s["unit"] == "row" and s["evaluated"] == 20
    assert 0 <= s["changed"] <= 20


def test_single_group_has_no_stability_estimate(fake):
    opt = compiler(group_by="group", report_stability=True)
    rows = grouped()
    opt.compile(student(), trainset=rows[:80], valset=rows[80:-2], checkset=rows[-2:])
    s = opt.report["stability"]
    assert s["evaluated"] == 0 and s["change_rate"] is None


def test_blended_group_split_reserves_three_training_groups():
    rows = grouped(10)
    for i in range(50):
        rows.append(rows[0])
    for seed in range(5):
        _, groups = grouped_split(rows, None, None, "group", 0.5, 5, seed, blended=True)
        assert [len(set(g)) for g in groups] == [3, 1, 1]


def test_nested_refits_never_split_groups_or_train_on_the_held_group(fake, monkeypatch):
    from collections import Counter, defaultdict
    from dspy_side_questions import selection

    fits = defaultdict(list)
    rows = grouped(180)

    class RecordingFit(selection.FieldFit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assignments = list(zip([e.group for e in self.fitset], self.folds))
            assert set(Counter(assignments).values()) == {2}
            assert len(set(self.folds)) == 4
            fits[self.original.name].append(assignments)

    monkeypatch.setattr(selection, "FieldFit", RecordingFit)
    opt = compiler(group_by="group", selection="blended")
    opt.compile(student(), trainset=rows[:120], valset=rows[120:150], checkset=rows[150:])
    assert fits["urgent"] == fits["team"] == fits["anger"]
    held = []
    for assignments in fits["urgent"]:
        train = {g for g, _ in assignments}
        assert train < set(range(60))
        held.extend(set(range(60)) - train)
    assert sorted(held) == list(range(60))


def test_fast_stability_matches_rescoring_unequal_groups(fake):
    rows = grouped(180)
    for i, row in enumerate(rows[150:]):
        row.group = 100 + i // 7

    def dataset(examples, outputs):
        return np.mean([joint_metric(e, p) for e, p in zip(examples, outputs)])

    reports = []
    for fn in (None, dataset):
        opt = compiler(group_by="group", selection="blended", report_stability=True, dataset_metric=fn)
        opt.compile(student(), trainset=rows[:120], valset=rows[120:150], checkset=rows[150:])
        reports.append(opt.report["stability"])
    assert reports[0] == reports[1]
    assert reports[0]["evaluated"] == 5


def test_group_checkpoint_rejects_changed_assignments_before_calls(fake, tmp_path):
    rows = grouped()
    opts = dict(
        group_by="group",
        log_dir=str(tmp_path),
        selection="blended",
        diagnostics=True,
        report_stability=True,
        verify_assembled=True,
    )
    compiler(**opts).compile(student(), trainset=rows[:80], valset=rows[80:100], checkset=rows[100:])
    opts["group_by"] = lambda e: e.text
    with pytest.raises(ValueError, match="groups"):
        compiler(**opts).compile(student(), trainset=rows[:80], valset=rows[80:100], checkset=rows[100:])
    assert fake[-1].calls == 0


def test_cross_validation_folds_keyword():
    assert compiler().cross_validation_folds == 5
    opt = compiler(cross_validation_folds=4, C=0.3)
    assert opt.cross_validation_folds == 4 and opt.C == 0.3
    with pytest.raises(TypeError, match="cross_validation_folds"):
        compiler(n_folds=3, cross_validation_folds=5)


def test_legacy_fold_count_resumes_under_new_name(fake, tmp_path):
    import json

    rows = grouped()
    settings = dict(log_dir=str(tmp_path), group_by="group")
    with pytest.warns(DeprecationWarning, match="cross_validation_folds"):
        first = compiler(n_folds=3, **settings)
    assert first.cross_validation_folds == 3 and "n_folds" not in first.gepa_kwargs
    first.compile(student(), trainset=rows)
    assert json.loads((tmp_path / "run.json").read_text())["settings"]["n_folds"] == 3
    again = compiler(cross_validation_folds=3, **settings)
    again.compile(student(), trainset=rows)
    assert again.report["chosen"] == first.report["chosen"]
    assert not again.questions_proposer.calls
    with pytest.raises(ValueError, match="settings"):
        compiler(cross_validation_folds=4, **settings).compile(student(), trainset=rows)


def test_observer_tracks_grouped_blend_and_stability_metrics(fake):
    from contextlib import contextmanager

    from dspy_side_questions import SideQuestionsObserver

    class Observer(SideQuestionsObserver):
        def on_split(self, event):
            self.groups = event["run"].groups

        def on_check_complete(self, event):
            self.selected = event["selected_score"]

        @contextmanager
        def phase(self, name):
            phases.append(name)
            try:
                yield
            finally:
                phases.pop()

    phases, sizes = [], set()
    observer = Observer()

    def dataset(examples, preds):
        assert phases[-1] == "metric"
        sizes.add(len(examples))
        return np.mean([joint_metric(e, p) for e, p in zip(examples, preds)])

    opt = compiler(
        group_by="group",
        selection="blended",
        verify_assembled=True,
        diagnostics=True,
        report_stability=True,
        dataset_metric=dataset,
        observers=[observer],
        num_threads=1,
    )
    opt.compile(student(), trainset=grouped())
    assert sizes == {80, 20, 18}
    assert [len(set(ids)) for ids in observer.groups] == [40, 10, 10]
    assert observer.selected == opt.report["check"]["selected"]
