"""Offline tests: a fake decision backend and a fixed proposer stand in for the LMs."""

import json
import os

import dspy
import numpy as np
import pytest
from dspy.experimental import Choice, Noul, Score
from dspy.utils import DummyLM

import dspy_side_questions.optimizer as optimizer
from dspy_side_questions import Combiner, SideQuestions, SideQuestionsPredict, with_side_questions
from dspy_side_questions.combiner import metric_targets
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question, side_question

LEVELS = ("none", "low", "high", "extreme")


class Ticket(dspy.Signature):
    """Triage a support ticket."""

    text: str = dspy.InputField()
    urgent: Noul = dspy.OutputField(desc="Is the ticket urgent?")
    team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField(  # noqa: F821
        desc="Which team should handle it?")
    anger: Score[LEVELS] = dspy.OutputField(desc="How angry is the customer?")


def make_examples(n, seed):
    """Each item's text encodes its labels; the fake model reads them back through side questions."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        urgent, team, anger = bool(rng.integers(2)), ["billing", "tech", "sales"][rng.integers(3)], int(rng.integers(4))
        text = f"item {seed}-{i} seed={seed * 10000 + i} urgent={int(urgent)} team={team} anger={anger}"
        out.append(dspy.Example(text=text, urgent=urgent, team=team, anger=anger).with_inputs("text"))
    return out


def parse(text):
    return dict(part.split("=") for part in text.split()[2:])


class FakeBackend:
    """Original answers are coin flips; side questions named after a label reveal it."""

    def __init__(self, signature, lm, demos=()):
        self.demos = list(demos)
        self.calls = 0
        self.requests = []

    def ask(self, inputs, questions):
        self.calls += 1
        self.requests.append([q.name for q in questions])
        facts = parse(inputs["text"])
        reveal = {"is_urgent_flag": facts["urgent"] == "1", "is_anger_high": int(facts["anger"]) >= 2,
                  **{f"is_{t}": facts["team"] == t for t in ("billing", "tech", "sales")}}
        rng = np.random.default_rng(int(facts["seed"]))
        out = {}
        for q in questions:
            if q.name in reveal:
                out[q.name] = [0.9 if reveal[q.name] else 0.1]
            elif q.kind == "noul":
                out[q.name] = [float(rng.uniform(0.3, 0.7))]
            else:
                out[q.name] = rng.dirichlet(np.ones(q.size)).tolist()
        return out


def fixed_proposer(questions):
    calls = []

    def proposer(original, current, weights, examples, max_questions, task_context=""):
        calls.append(original)
        return [{"name": n, "instructions": f"Is it {n}?"} for n in questions]

    proposer.calls = calls
    return proposer


def joint_metric(example, pred, trace=None):
    return np.mean([pred.urgent.value == example.urgent, pred.team.value == example.team,
                    pred.anger.level == example.anger])


@pytest.fixture
def fake(monkeypatch):
    backends = []

    def make(signature, lm, demos=()):
        b = FakeBackend(signature, lm, demos)
        backends.append(b)
        return b

    monkeypatch.setattr(optimizer, "DSPyDecisionBackend", make)
    return backends


def student():
    s = dspy.Predict(Ticket)
    s.set_lm(dspy.LM("openai/gpt-6-luna"))  # never called: the fake backend answers
    return s


def test_compile_several_fields(fake):
    proposer = fixed_proposer(["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"])
    opt = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(student(), trainset=make_examples(200, 1), valset=make_examples(120, 2))

    assert isinstance(program, SideQuestionsPredict)
    assert program.field_names == ["urgent", "team", "anger"]
    assert set(opt.report["chosen"]) == {"urgent", "team", "anger"}
    assert all(c == "side_questions" for c in opt.report["chosen"].values()), opt.report["chosen"]
    assert opt.report["check"]["selected"] > opt.report["check"]["student"] + 0.3
    assert {q["name"] for q in opt.report["questions"]} == {"is_urgent_flag", "is_billing", "is_tech", "is_sales",
                                                            "is_anger_high"}
    # The proposer saw every original question, and the default list is 15 for several fields.
    assert isinstance(proposer.calls[0], list) and len(proposer.calls[0]) == 3
    # The three original questions always travel together, never in separate requests.
    originals = {"urgent", "team", "anger"}
    assert all(originals <= set(r) or not originals & set(r) for r in fake[0].requests)
    # One request per example for the original questions, one more for the proposed side questions.
    assert fake[0].calls <= 2 * (200 + 120)


class ContextBackend(FakeBackend):
    """Like a general LLM: the urgent answer is right only when side questions share the request."""

    def ask(self, inputs, questions):
        out = super().ask(inputs, questions)
        if any(q.name not in ("urgent", "team", "anger") for q in questions):
            out["urgent"] = [0.9 if parse(inputs["text"])["urgent"] == "1" else 0.1]
        return out


def test_check_scores_the_student_on_its_own_request(monkeypatch):
    monkeypatch.setattr(optimizer, "DSPyDecisionBackend", ContextBackend)
    proposer = fixed_proposer(["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"])
    opt = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    opt.compile(student(), trainset=make_examples(200, 1), valset=make_examples(120, 2))
    check = opt.report["check"]
    # Scored on the answers it gets when asked alone, the student stays near chance on every field.
    assert check["student"] < 0.4, check
    assert check["selected"] > check["student"] + 0.3, check


def test_student_demos_carry_through(fake):
    s = student()
    s.demos = make_examples(2, 9)
    opt = SideQuestions(joint_metric, questions_proposer=fixed_proposer(["is_urgent_flag", "is_billing"]),
                        max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(150, 1), valset=make_examples(80, 2))
    assert fake[0].demos == s.demos
    assert isinstance(program, SideQuestionsPredict) and program.demos == s.demos


def test_one_field_keeps_report_shape(fake):
    class One(dspy.Signature):
        """Triage a support ticket."""

        text: str = dspy.InputField()
        team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField()  # noqa: F821

    s = dspy.Predict(One)
    s.set_lm(dspy.LM("openai/gpt-6-luna"))
    opt = SideQuestions(lambda e, p, t=None: float(p.team.value == e.team), questions_proposer=fixed_proposer(["is_billing", "is_tech"]),
                        max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(150, 3), valset=make_examples(80, 4))
    assert opt.report["chosen"] == {"team": "side_questions"}
    assert set(opt.report["weights"]) == {"team"}
    assert program.combiner is program.combiners["team"]


def test_save_load_round_trip(tmp_path):
    qs = [side_question("is_tech", "Is it technical?"), side_question("is_anger_high", "Is the customer very angry?")]
    combiners = {"urgent": None,
                 "team": Combiner.identity("choice", 3, 2),
                 "anger": Combiner("score", [1.0], [0.0], 1, 0, 4)}
    p = SideQuestionsPredict(Ticket, qs, combiners)
    path = os.path.join(tmp_path, "p.json")
    p.save(path)
    q = SideQuestionsPredict(Ticket)
    q.load(path)
    assert [x.name for x in q.questions] == ["is_tech", "is_anger_high"]
    assert q.combiners["urgent"] is None
    assert q.combiners["team"] == combiners["team"]
    assert q.combiners["anger"].n_side == 0
    assert list(q.signature.output_fields) == ["urgent", "team", "anger"]
    assert list(q.expanded_signature().output_fields) == ["urgent", "team", "anger", "is_tech", "is_anger_high"]


def test_load_single_combiner_file():
    """Programs saved before multi-field support hold one "combiner"."""
    path = os.path.join(os.path.dirname(__file__), "..", "experiments", "opspam", "results", "user", "program.json")
    if not os.path.exists(path):
        pytest.skip("saved opspam program not present")
    q = Question("verdict", "Fake?", "choice", {"Deceptive": "Fake.", "Truthful": "Real."})
    sig = dspy.Signature({"review": (str, dspy.InputField()),
                          "verdict": (annotation(q), dspy.OutputField(desc="Fake?"))}, "Classify.")
    p = SideQuestionsPredict(sig)
    p.load(path)
    assert p.combiner is not None and p.combiner.n_side == len(p.questions)
    # The file's inner Predict state lands on the program itself, without the side questions.
    assert list(p.signature.output_fields) == ["verdict"] and p.questions


class Urgent(dspy.Signature):
    """Triage a support ticket."""

    text: str = dspy.InputField()
    urgent: Noul = dspy.OutputField(desc="Is the ticket urgent?")


def evidence_lm(urgent, angry, n=4):
    """A general LM that answers `urgent` and the side question `angry` with fixed probabilities."""
    return DummyLM([{"urgent": {"noul": urgent}, "angry": {"noul": angry}}] * n)


def angry_program(wrapped=False):
    """P(urgent) = sigmoid(logit(original) + 4 * angry - 2): an angry customer makes the ticket urgent."""
    program = SideQuestionsPredict(Urgent, [side_question("angry", "Is the customer angry?")],
                                   Combiner("noul", [1.0, 4.0], [-2.0], 1, 1))
    if not wrapped:
        return program
    module = dspy.Module()
    module.classify = program
    return module


def test_program_is_a_predict():
    """The program's LM, demos and decision parameters are those of a dspy.Predict."""
    module = angry_program(wrapped=True)
    program = module.classify
    assert [name for name, _ in module.named_predictors()] == ["classify"]
    lm = evidence_lm(urgent=0.3, angry=0.9)
    module.set_lm(lm)
    assert program.lm is lm and module.get_lm() is lm

    with dspy.context(trace=[]):
        pred = program(text="Third time I am writing!")
        (traced,) = dspy.settings.trace
    # One request asks both questions; the combiner lifts 0.3 to sigmoid(logit(0.3) + 1.6).
    assert len(lm.history) == 1 and "Is the customer angry?" in str(lm.history[0]["messages"])
    assert pred.urgent.value is True and pred.urgent.probability == pytest.approx(0.68, abs=0.01)
    # The trace holds the combined prediction, with the signature's own outputs only.
    assert traced[0] is program and traced[2] is pred and list(pred.keys()) == ["urgent"]

    program.fields["urgent"] = {"threshold": 0.9}
    assert program(text="Third time I am writing!").urgent.value is False


def test_ask_is_a_deprecated_alias():
    """Code written for 0.1 reached the LM, demos and decision parameters through `program.ask`."""
    program = angry_program()
    lm = evidence_lm(urgent=0.3, angry=0.9)
    with pytest.warns(DeprecationWarning, match="program.lm"):
        program.ask.lm = lm
    assert program.lm is lm
    with pytest.warns(DeprecationWarning):
        program.ask.fields["urgent"] = {"threshold": 0.9}
    assert program(text="Third time I am writing!").urgent.value is False
    # The alias is not state, so saved files and copies never hold it.
    assert "ask" not in vars(program)


def test_program_runs_async():
    import asyncio

    program = angry_program()
    program.set_lm(evidence_lm(urgent=0.3, angry=0.9))
    pred = asyncio.run(program.acall(text="Third time I am writing!"))
    assert pred.urgent.value is True and list(pred.keys()) == ["urgent"]


def test_student_field_overrides_carry_through(fake):
    """The compiled program asks the original questions with the student's own instructions and criteria."""
    s = student()
    s.fields["urgent"] = {"instructions": "Does the ticket need an answer today?", "threshold": 0.4}
    proposer = fixed_proposer(["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"])
    opt = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(200, 1), valset=make_examples(120, 2))
    assert isinstance(program, SideQuestionsPredict)
    assert program.fields["urgent"] == s.fields["urgent"]
    assert program.originals["urgent"].instructions == "Does the ticket need an answer today?"
    with pytest.raises(ValueError, match="already has side questions"):
        opt.compile(program, trainset=make_examples(200, 1), valset=make_examples(120, 2))


def test_search_and_program_send_the_same_request():
    """The optimizer's backend and the compiled program build the same prompt for the same questions."""
    from dspy_side_questions.backend import DSPyDecisionBackend
    from dspy_side_questions.decisions import original_question

    s = dspy.Predict(Urgent)
    s.fields["urgent"] = {"instructions": "Does the ticket need an answer today?",
                          "criteria": {"true": "A person is blocked.", "false": "It can wait."}}
    side = [side_question("angry", "Is the customer angry?")]
    s.demos = [dspy.Example(text="The site is down.", urgent=True)]
    searched, served = evidence_lm(0.3, 0.9), evidence_lm(0.3, 0.9)
    DSPyDecisionBackend(s.signature, searched, s.demos).ask({"text": "Help."},
                                                            [original_question(s, "urgent")] + side)
    program = SideQuestionsPredict(Urgent, side)
    program.fields, program.lm, program.demos = dict(s.fields), served, list(s.demos)
    program(text="Help.")
    assert searched.history[0]["messages"] == served.history[0]["messages"]


def test_a_changed_prompt_warns_that_the_weights_are_stale(fake, tmp_path):
    """Combiners are fitted on one prompt; the program warns when it asks with another."""
    import warnings

    proposer = fixed_proposer(["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"])
    opt = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(student(), trainset=make_examples(200, 1), valset=make_examples(120, 2))
    assert isinstance(program, SideQuestionsPredict) and program.fitted_on == program.prompt_id()

    program.save(tmp_path / "program.json")
    loaded = with_side_questions(student())
    loaded.load(tmp_path / "program.json")
    assert loaded.fitted_on == program.fitted_on == loaded.prompt_id()

    # A program asks with the prompt it was fitted on, and decision parameters are not part of the prompt.
    program = angry_program()
    program.fitted_on, program.lm = program.prompt_id(), evidence_lm(urgent=0.3, angry=0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        program(text="Help.")
        program.fields["urgent"] = {"threshold": 0.4}
        program(text="Help.")
    program.signature = program.signature.with_instructions("Flag tickets for the night shift.")
    with pytest.warns(UserWarning, match="Compile again"):
        program(text="Help.")
    program.signature, program.demos = Urgent, [dspy.Example(text="The site is down.", urgent=True)]
    with pytest.warns(UserWarning, match="Compile again"):
        program(text="Help.")


def test_combiner_argument_checks():
    with pytest.raises(ValueError):
        SideQuestionsPredict(Ticket, [], Combiner.identity("noul", 1, 0))
    with pytest.raises(ValueError):
        SideQuestionsPredict(Ticket, [], {"nope": None})


def test_metric_targets():
    # A 0/1 metric over gold labels: one row per example at the gold answer, weight 1.
    rows, y, w = metric_targets("choice", np.array([[0, 1, 0], [1, 0, 0], [0.5, 0.5, 0.5]]))
    assert rows.tolist() == [0, 1] and y.tolist() == [1, 0] and w.tolist() == [1, 1]
    # Partial credit: every answer above the worst gets a row, weighted by its margin.
    rows, y, w = metric_targets("choice", np.array([[0.2, 1.0, 0.6]]))
    assert rows.tolist() == [0, 0] and y.tolist() == [1, 2] and np.allclose(w, [4 / 3, 2 / 3])
    # Score: the best level, with tied levels averaged.
    rows, y, w = metric_targets("score", np.array([[0, 1, 1, 0], [1, 0, 0, 0]]))
    assert y.tolist() == [1.5, 0]


def judge_proposer(questions):
    seen = []

    def proposer(original, current, weights, examples, max_questions, task_context=""):
        seen.extend(examples)
        return [{"name": n, "instructions": f"Is it {n}?"} for n in questions]

    proposer.seen = seen
    return proposer


def unlabeled(examples):
    """The examples without labels in the output fields; the truth sits where only the judge looks."""
    return [dspy.Example(text=e.text, truth=e.team).with_inputs("text") for e in examples]


class Route(dspy.Module):
    """A wrapper with its own forward: it renames the team."""

    def __init__(self):
        super().__init__()
        class One(dspy.Signature):
            """Triage a support ticket."""

            text: str = dspy.InputField()
            team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField()  # noqa: F821

        self.classify = dspy.Predict(One)
        self.classify.set_lm(dspy.LM("openai/gpt-6-luna"))

    def forward(self, text):
        return dspy.Prediction(queue=f"queue-{self.classify(text=text).team.value}")


def judge(example, pred, trace=None):
    """A judge that sees only the wrapper's output and returns feedback."""
    right = pred.queue == f"queue-{example.truth}"
    return dspy.Prediction(score=float(right), feedback="Right queue." if right else f"Should go to {example.truth}.")


def test_wrapper_student_with_judge_metric(fake, tmp_path):
    proposer = judge_proposer(["is_billing", "is_tech", "is_sales"])
    opt = SideQuestions(judge, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    student = Route()
    program = opt.compile(student, trainset=unlabeled(make_examples(200, 5)), valset=unlabeled(make_examples(120, 6)))

    assert isinstance(opt, dspy.teleprompt.Teleprompter)
    assert type(program) is Route and program._compiled
    assert isinstance(program.classify, SideQuestionsPredict) and isinstance(student.classify, dspy.Predict)
    assert opt.report["chosen"] == {"team": "side_questions"}
    assert opt.report["check"]["selected"] > opt.report["check"]["student"] + 0.3
    assert any(t.get("feedback", "").startswith("Should go to") for t in proposer.seen)

    path = os.path.join(tmp_path, "route.json")
    program.save(path)
    loaded = with_side_questions(Route())
    loaded.load(path)
    assert [q.name for q in loaded.classify.questions] == [q.name for q in program.classify.questions]
    assert loaded.classify.combiners["team"] == program.classify.combiners["team"]


def test_valset_optional_and_no_teacher_program(fake):
    opt = SideQuestions(joint_metric, questions_proposer=fixed_proposer(["is_urgent_flag", "is_billing"]), max_proposals=1,
                        reflection_minibatch_size=40)
    opt.compile(student(), trainset=make_examples(150, 7))
    assert opt.report["check"]["examples"] == 25  # half of the third held out from 150
    with pytest.raises(ValueError):
        opt.compile(student(), trainset=make_examples(30, 8), teacher=student())


class Inbox(Route):
    """A wrapper that builds its Predict's input from a differently named field, and catches errors."""

    def forward(self, email):
        try:
            team = self.classify(text=email.removeprefix("From the inbox: ")).team.value
        except Exception:
            team = "unknown"
        return dspy.Prediction(queue=f"queue-{team}")


def test_wrapper_transforms_its_inputs(fake):
    def emails(examples):
        return [dspy.Example(email=f"From the inbox: {e.text}", truth=e.team).with_inputs("email")
                for e in examples]

    opt = SideQuestions(judge, questions_proposer=judge_proposer(["is_billing", "is_tech", "is_sales"]),
                        max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(Inbox(), trainset=emails(make_examples(200, 5)), valset=emails(make_examples(120, 6)))

    assert opt.report["chosen"] == {"team": "side_questions"}
    assert opt.report["check"]["selected"] > opt.report["check"]["student"] + 0.3
    assert isinstance(program.classify, SideQuestionsPredict)


class Pipeline(dspy.Module):
    """A decision Predict between two ordinary Predicts: one extracts the ticket, one drafts a reply."""

    def __init__(self, emails):
        super().__init__()
        self.extract = dspy.Predict("email -> ticket")
        self.extract.set_lm(DummyLM({e.email: {"ticket": e.email.removeprefix("Fwd: ")}
                                     for e in emails}))
        self.route = Route().classify
        self.reply = dspy.Predict("team -> reply")
        self.reply.set_lm(DummyLM({"": {"reply": "Thanks, we routed your ticket."}}))

    def forward(self, email):
        team = self.route(text=self.extract(email=email).ticket).team.value
        return dspy.Prediction(queue=f"queue-{team}", reply=self.reply(team=team).reply)


def test_other_predicts_run_unchanged(fake):
    def emails(examples):
        return [dspy.Example(email=f"Fwd: {e.text}", truth=e.team).with_inputs("email") for e in examples]

    train, val = emails(make_examples(200, 5)), emails(make_examples(120, 6))
    student = Pipeline(train + val)
    opt = SideQuestions(judge, questions_proposer=judge_proposer(["is_billing", "is_tech", "is_sales"]),
                        max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(student, trainset=train, valset=val)

    assert opt.report["chosen"] == {"team": "side_questions"}
    assert isinstance(program.route, SideQuestionsPredict)
    assert isinstance(program.extract, dspy.Predict) and isinstance(program.reply, dspy.Predict)

    two = Pipeline([])
    two.reply = dspy.Predict(Route().classify.signature)
    with pytest.raises(ValueError, match="exactly one decision Predict"):
        opt.compile(two, trainset=train, valset=val)


class StubProber:
    """Answers the original question from a fixed array; example i is the integer i."""

    def __init__(self, answers):
        self.answers_ = np.asarray(answers)

    def inputs_of(self, example):
        return {"i": example}

    def answers(self, examples, questions):
        return [self.answers_[list(examples)]]

    def side_matrix(self, examples, questions, originals=()):
        return np.zeros((len(examples), 0))


def reanchor_fit(kind, criteria, answers, best):
    """FieldFit.reanchor on answers whose metric rewards answer `best` per example."""
    from dspy_side_questions.fitting import FieldFit

    q = Question("out", "Q?", kind, criteria)
    scores = np.eye(q.n_answers)[best]
    fit = FieldFit(StubProber(answers), q, lambda ex: scores[list(ex)], list(range(len(best))))
    return fit, fit.reanchor()


def test_reanchor_converts_to_dspy_parameters():
    rng = np.random.default_rng(0)
    # Noul: the model says True too often; the metric wants True only above 0.7.
    p = rng.uniform(size=(400, 1))
    fit, config = reanchor_fit("noul", None, p, (p[:, 0] > 0.7).astype(int))
    comb = fit.combiner("[]")
    assert set(config) == {"threshold"} and 0.6 < config["threshold"] < 0.8
    assert np.array_equal(comb.predict(p, np.zeros((400, 0))) >= 0.5, p[:, 0] >= config["threshold"])

    # Score: the model rates one level too high; the reanchored cuts reproduce the combiner's levels.
    probs = rng.dirichlet(np.ones(4) * 0.5, size=400)
    mean = probs @ np.arange(4)
    fit, config = reanchor_fit("score", list(LEVELS), probs, np.clip(np.round(mean) - 1, 0, 3).astype(int))
    comb = fit.combiner("[]")
    value = comb.predict(probs, np.zeros((400, 0)))
    target = np.array(fit.target_cuts)
    assert set(config) == {"cuts"} and len(config["cuts"]) == 3
    assert np.mean((value[:, None] >= target).sum(1) == (mean[:, None] >= np.array(config["cuts"])).sum(1)) > 0.99

    # Choice: the model picks "billing" too often; weights fix it.
    probs = rng.dirichlet(np.ones(3), size=400)
    best = (probs * [0.3, 1, 1]).argmax(1)
    _, config = reanchor_fit("choice", {"billing": "Billing", "tech": "Technical", "sales": "Sales"}, probs, best)
    w = np.array([config["weights"][k] for k in ("billing", "tech", "sales")])
    assert w[0] < w[1] and w[0] < w[2]
    assert np.mean((probs * w).argmax(1) == best) > 0.95


class SkewedBackend(FakeBackend):
    """The original Noul answer ranks perfectly but sits above 0.5 for every example."""

    def ask(self, inputs, questions):
        out = super().ask(inputs, questions)
        facts = parse(inputs["text"])
        if "urgent" in out:
            out["urgent"] = [0.75 if facts["urgent"] == "1" else 0.6]
        return out


def test_reanchor_only_returns_a_plain_predict(monkeypatch):
    monkeypatch.setattr(optimizer, "DSPyDecisionBackend", lambda s, lm, demos=(): SkewedBackend(s, lm, demos))

    class Urgent(dspy.Signature):
        """Triage a support ticket."""

        text: str = dspy.InputField()
        urgent: Noul = dspy.OutputField(desc="Is the ticket urgent?")

    s = dspy.Predict(Urgent)
    s.set_lm(dspy.LM("openai/gpt-6-luna"))
    opt = SideQuestions(lambda e, p, t=None: float(p.urgent.value == e.urgent),
                        questions_proposer=fixed_proposer(["is_nothing"]), max_proposals=1,
                        reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(150, 7), valset=make_examples(80, 8))

    assert opt.report["chosen"] == {"urgent": "reanchor_only"}
    assert type(program) is dspy.Predict and program is not s
    assert 0.6 < program.fields["urgent"]["threshold"] < 0.75
    assert opt.report["reanchored"] == {"urgent": program.fields["urgent"]}
    assert not s.fields.get("urgent")


# --- context propagation, logging and resume ---


def test_same_inputs_with_different_labels_score_apart(fake):
    """Two examples can share their inputs and disagree on the label. Each keeps its own metric scores."""
    s = dspy.Predict(Urgent)
    s.set_lm(dspy.LM("openai/gpt-6-luna"))
    run = optimizer._Run(s, lambda e, p, t=None: float(p.urgent.value == e.urgent), lambda fn, items: list(map(fn, items)))
    yes = dspy.Example(text="Is anyone there?", urgent=True).with_inputs("text")
    no = dspy.Example(text="Is anyone there?", urgent=False).with_inputs("text")
    # Columns are the scores for answering False and True.
    assert run.answer_scores("urgent")([yes, no]).tolist() == [[0.0, 1.0], [1.0, 0.0]]
    # The model's answer depends on the inputs alone, so the two share one request.
    assert len({request for request, _ in run.prober.resolve([yes, no])}) == 1


def test_a_failed_request_keeps_the_finished_ones():
    from dspy_side_questions.backend import Prober

    class Flaky:
        failing, asked = True, 0

        def ask(self, inputs, questions):
            if self.failing and inputs["text"] == "20":
                raise RuntimeError("rate limit")
            self.asked += 1
            return {q.name: [0.5] for q in questions}

    backend = Flaky()
    prober = Prober(backend, ["text"])
    examples = [dspy.Example(text=str(i)).with_inputs("text") for i in range(40)]
    with pytest.raises(RuntimeError, match="rate limit"):
        prober.answers(examples, [side_question("a", "A?")])
    kept = len(prober.cache)
    assert kept >= 20 and kept == backend.asked
    # The retry asks only what is missing.
    backend.failing = False
    prober.answers(examples, [side_question("a", "A?")])
    assert backend.asked == 40


def test_forward_and_metric_run_once_per_prediction(fake):
    """Comparing options scores the same predictions many times; the student's forward and the metric
    run once for each, and a wrapper's inputs are captured on the thread pool."""
    import threading

    forwards, judged, capture_threads = [], [], set()

    class Counted(Route):
        def forward(self, text):
            capture_threads.add(threading.current_thread().name)
            out = super().forward(text)
            forwards.append(text)
            return out

    def counted_judge(example, pred, trace=None):
        judged.append(example.text)
        return judge(example, pred)

    train, val = unlabeled(make_examples(200, 5)), unlabeled(make_examples(120, 6))
    opt = SideQuestions(counted_judge, questions_proposer=judge_proposer(["is_billing", "is_tech", "is_sales"]),
                        max_proposals=1, reflection_minibatch_size=40)
    opt.compile(Counted(), trainset=train, valset=val)
    assert opt.report["chosen"] == {"team": "side_questions"}
    # Three forced answers per example, plus at most one distinct prediction per example and option.
    from collections import Counter

    assert len(forwards) == len(judged) <= (3 + 3) * 320
    assert Counter(forwards) == Counter(judged) and len(set(forwards)) <= 320
    assert "MainThread" not in capture_threads


def test_instruction_proposer_is_a_deprecated_name(fake):
    proposer = fixed_proposer(["is_urgent_flag"])
    with pytest.warns(DeprecationWarning, match="questions_proposer"):
        opt = SideQuestions(joint_metric, instruction_proposer=proposer)
    assert opt.questions_proposer is proposer and "instruction_proposer" not in opt.gepa_kwargs


def test_dspy_context_reaches_worker_threads(monkeypatch):
    seen = []

    class Recording(FakeBackend):
        def ask(self, inputs, questions):
            seen.append(("ask", dspy.settings.get("side_questions_probe")))
            return super().ask(inputs, questions)

    def metric(example, pred, trace=None):
        seen.append(("metric", dspy.settings.get("side_questions_probe")))
        return joint_metric(example, pred)

    monkeypatch.setattr(optimizer, "DSPyDecisionBackend", Recording)
    opt = SideQuestions(metric, questions_proposer=fixed_proposer(["is_urgent_flag"]), max_proposals=1,
                        reflection_minibatch_size=20)
    with dspy.context(side_questions_probe="set"):
        opt.compile(student(), trainset=make_examples(60, 1), valset=make_examples(40, 2))
    assert {kind for kind, _ in seen} == {"ask", "metric"}
    assert all(value == "set" for _, value in seen)


def test_log_dir_records_and_resumes(fake, tmp_path):
    names = ["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"]
    train, val = make_examples(120, 1), make_examples(80, 2)
    log_dir = str(tmp_path / "run")

    first = SideQuestions(joint_metric, questions_proposer=fixed_proposer(names), max_proposals=1,
                          reflection_minibatch_size=40, log_dir=log_dir)
    first.compile(student(), trainset=train, valset=val)
    for name in ("run.json", "events.jsonl", "report.json", "program.json", "gepa_state.bin"):
        assert os.path.exists(os.path.join(log_dir, name)), name
    events = [json.loads(line)["event"] for line in open(os.path.join(log_dir, "events.jsonl"))]
    assert events[0] == "split" and events[-1] == "done"
    assert {"search_start", "proposal", "search_score", "selected"} <= set(events)

    # The same call again proposes nothing. It asks only about the check set, which comes after the
    # search's last checkpoint: 40 examples, once alone and once with the side questions.
    proposer = fixed_proposer(names)
    again = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=1, reflection_minibatch_size=40,
                          log_dir=log_dir)
    again.compile(student(), trainset=train, valset=val)
    assert fake[1].calls == 2 * 40 and not proposer.calls
    assert again.report["chosen"] == first.report["chosen"]
    assert again.report["questions"] == first.report["questions"]
    assert again.report["check"] == first.report["check"]

    # A larger max_proposals continues the search from the checkpoint.
    proposer = fixed_proposer(names)
    more = SideQuestions(joint_metric, questions_proposer=proposer, max_proposals=2, reflection_minibatch_size=40,
                         log_dir=log_dir)
    more.compile(student(), trainset=train, valset=val)
    assert len(proposer.calls) == 1


def test_log_dir_refuses_a_different_run(fake, tmp_path):
    log_dir = str(tmp_path / "run")
    kwargs = dict(questions_proposer=fixed_proposer(["is_urgent_flag"]), max_proposals=1,
                  reflection_minibatch_size=20, log_dir=log_dir)
    SideQuestions(joint_metric, **kwargs).compile(student(), trainset=make_examples(60, 1),
                                                  valset=make_examples(40, 2))
    with pytest.raises(ValueError, match="examples"):
        SideQuestions(joint_metric, **kwargs).compile(student(), trainset=make_examples(60, 3),
                                                      valset=make_examples(40, 2))
    with pytest.raises(ValueError, match="run_dir"):
        SideQuestions(joint_metric, questions_proposer=fixed_proposer([]), run_dir=log_dir)


def test_inverted_cuts_stay_inside_when_they_pile_up():
    from dspy_side_questions.fitting import _invert_cuts

    class Flat:
        """Always level 0.6: the lowest cut falls to the bottom and both upper cuts pile at the top."""

        def predict(self, original, side):
            return np.array([0.6])

    cuts = _invert_cuts(Flat(), [0.5, 1.5, 2.5], 4)
    assert all(0 < c < 3 for c in cuts) and cuts == sorted(set(cuts)), cuts


def test_callbacks_receive_lifecycle_and_phases(fake):
    from contextlib import contextmanager

    from dspy_side_questions import SideQuestionsObserver

    class Wrapper(dspy.Module):
        def __init__(self):
            super().__init__()
            self.decide = student()

        def forward(self, text):
            return self.decide(text=text.strip())

    class RecordingObserver(SideQuestionsObserver):
        def __init__(self):
            self.splits = []
            self.checks = []
            self.phases = []

        def on_split(self, event):
            self.splits.append(event)

        def on_check_complete(self, event):
            self.checks.append(event)

        @contextmanager
        def phase(self, name):
            self.phases.append(name)
            yield

    cb = RecordingObserver()
    proposer = fixed_proposer(["is_urgent_flag", "is_billing", "is_tech", "is_sales", "is_anger_high"])
    opt = SideQuestions(joint_metric, reflection_lm=dspy.LM("openai/gpt-6-luna"), questions_proposer=proposer,
                        max_proposals=1, reflection_minibatch_size=40, observers=[cb])
    assert opt.reflection_lm is not None
    opt.compile(Wrapper(), trainset=make_examples(80, 1), valset=make_examples(40, 2))

    assert len(cb.splits) == 1
    assert len(cb.splits[0]["trainset"]) == 80
    assert len(cb.splits[0]["searchset"]) == 20
    assert len(cb.splits[0]["checkset"]) == 20

    assert len(cb.checks) == 1
    check = cb.checks[0]
    assert check["student_score"] == opt.report["check"]["student"]
    assert check["selected_score"] == opt.report["check"]["selected"]
    assert check["chosen"] == opt.report["chosen"]
    assert [q.name for q in check["kept"]] == [q["name"] for q in opt.report["questions"]]
    assert {"metric", "reflection", "capture", "replay"} <= set(cb.phases)


def test_dspy_decision_backend_emits_on_probe():
    from dspy_side_questions.backend import DSPyDecisionBackend, Prober
    from dspy_side_questions.decisions import original_question

    class UrgentOnly(dspy.Signature):
        """Check urgency."""

        text: str = dspy.InputField()
        urgent: Noul = dspy.OutputField(desc="Is the ticket urgent?")

    probes = []
    lm = DummyLM([{"urgent": {"noul": 0.8}, "flag": {"noul": 0.9}}])
    pred = dspy.Predict(UrgentOnly)
    orig = original_question(pred, "urgent")
    q = side_question("flag", "Is it flagged?")
    backend = DSPyDecisionBackend(pred.signature, lm, on_probe=probes.append)
    prober = Prober(backend, ["text"], workers=1)
    ex = dspy.Example(text="hello").with_inputs("text")

    prober.answers([ex], [orig, q])
    assert len(probes) == 1
    p = probes[0]
    assert p["example_id"] == prober.example_id_of(ex)
    assert p["question_key"] == Prober.request_key([orig, q])
    assert isinstance(p["prediction"], dspy.Prediction)
