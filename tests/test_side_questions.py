"""Offline tests: a fake decision backend and a fixed proposer stand in for the LMs."""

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
    team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField(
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
    opt = SideQuestions(joint_metric, instruction_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(student(), trainset=make_examples(200, 1), valset=make_examples(120, 2))

    assert isinstance(program, SideQuestionsPredict)
    assert program.fields == ["urgent", "team", "anger"]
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
    opt = SideQuestions(joint_metric, instruction_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
    opt.compile(student(), trainset=make_examples(200, 1), valset=make_examples(120, 2))
    check = opt.report["check"]
    # Scored on the answers it gets when asked alone, the student stays near chance on every field.
    assert check["student"] < 0.4, check
    assert check["selected"] > check["student"] + 0.3, check


def test_student_demos_carry_through(fake):
    s = student()
    s.demos = make_examples(2, 9)
    opt = SideQuestions(joint_metric, instruction_proposer=fixed_proposer(["is_urgent_flag", "is_billing"]),
                        max_proposals=1, reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(150, 1), valset=make_examples(80, 2))
    assert fake[0].demos == s.demos
    assert isinstance(program, SideQuestionsPredict) and program.ask.demos == s.demos


def test_one_field_keeps_report_shape(fake):
    class One(dspy.Signature):
        """Triage a support ticket."""

        text: str = dspy.InputField()
        team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField()

    s = dspy.Predict(One)
    s.set_lm(dspy.LM("openai/gpt-6-luna"))
    opt = SideQuestions(lambda e, p, t=None: float(p.team.value == e.team), instruction_proposer=fixed_proposer(["is_billing", "is_tech"]),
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
    assert list(q.ask.signature.output_fields) == ["urgent", "team", "anger", "is_tech", "is_anger_high"]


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
            team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField()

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
    opt = SideQuestions(judge, instruction_proposer=proposer, max_proposals=1, reflection_minibatch_size=40)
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
    opt = SideQuestions(joint_metric, instruction_proposer=fixed_proposer(["is_urgent_flag", "is_billing"]), max_proposals=1,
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

    opt = SideQuestions(judge, instruction_proposer=judge_proposer(["is_billing", "is_tech", "is_sales"]),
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
    opt = SideQuestions(judge, instruction_proposer=judge_proposer(["is_billing", "is_tech", "is_sales"]),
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
                        instruction_proposer=fixed_proposer(["is_nothing"]), max_proposals=1,
                        reflection_minibatch_size=40)
    program = opt.compile(s, trainset=make_examples(150, 7), valset=make_examples(80, 8))

    assert opt.report["chosen"] == {"urgent": "reanchor_only"}
    assert type(program) is dspy.Predict and program is not s
    assert 0.6 < program.fields["urgent"]["threshold"] < 0.75
    assert opt.report["reanchored"] == {"urgent": program.fields["urgent"]}
    assert not s.fields.get("urgent")
