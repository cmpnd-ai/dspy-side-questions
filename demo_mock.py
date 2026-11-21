"""End-to-end runs for Noul, Choice and Score core questions with a mock Jev and a mock teacher.

Each task has hidden attributes per example. The mock Jev answers the core question
with systematic errors tied to some attributes; side questions whose text matches an
attribute keyword carry real signal, others are noise. Answers are deterministic per
(example, question) and independent of the other questions in the request, matching
TypeSafe's documented behavior.

This validates the plumbing, not the method: the mock errors are easy to detect.
"""

import hashlib
import json
import random

import numpy as np

from sideq import Question, SideQuestionOptimizer, _approx_tokens, encode_labels, summary_metrics


def noise(text, key, scale):
    h = int(hashlib.sha1((text + key).encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF - 0.5) * scale


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    z = np.asarray(z, float) - max(z)
    e = np.exp(z)
    return e / e.sum()


class MockJev:
    """core_fn(example, core) -> answer vector; side questions match attributes by keyword."""

    def __init__(self, examples, core, core_fn, keywords):
        self.by_text = {ex["text"]: ex for ex in examples}
        self.core, self.core_fn, self.keywords = core, core_fn, keywords
        self.calls = self.state_tokens = self.question_tokens = 0

    def answer(self, ex, q):
        if q.key() == self.core.key():
            return list(map(float, self.core_fn(ex)))
        text = q.instructions.lower()
        for attr, kws in self.keywords.items():
            if any(k in text for k in kws):
                return [float(sigmoid((2.5 if ex["attrs"][attr] else -2.5) + noise(ex["text"], q.key(), 2.0)))]
        return [float(sigmoid(noise(ex["text"], q.key(), 3.0)))]  # irrelevant question

    def ask(self, inputs, questions):
        ex = self.by_text[inputs["text"]]
        self.calls += 1
        self.state_tokens += _approx_tokens(json.dumps(inputs))
        self.question_tokens += sum(_approx_tokens(q.key()) for q in questions)
        return {q.name: self.answer(ex, q) for q in questions}


def mock_teacher(pool, seed=1):
    """Keeps questions with non-trivial weight, then samples a few new ones from a fixed pool.

    A real teacher reads the failures; this one does not. It only exercises the loop.
    """
    rng = random.Random(seed)

    def teacher(core, current, weights, examples, max_questions, task_context=""):
        keep = [q.to_side_json() for q, w in zip(current, weights) if abs(w) > 0.1]
        have = {k["instructions"] for k in keep}
        fresh = [p for p in pool if p["instructions"] not in have]
        keep += rng.sample(fresh, k=min(len(fresh), rng.randint(1, 3)))
        return keep[:max_questions]

    return teacher


NOISE_POOL = [
    {"name": "mentions_mobile", "instructions": "Does the text mention a mobile device?"},
    {"name": "polite", "instructions": "Does the writer say please or thank you?"},
    {"name": "has_number", "instructions": "Does the text include a reference number?"},
    {"name": "first_person", "instructions": "Is the text written in the first person?"},
]

# --- Task 1: Noul core ---------------------------------------------------------


def noul_task(rng):
    core = Question("blocked", "Is the customer completely blocked?", "noul",
                    {"true": "The customer cannot use the product at all", "false": "The customer can still work"})
    data = []
    for i in range(240):
        a = {k: rng.random() < p for k, p in (("workaround", .35), ("angry", .35), ("sarcastic", .15))}
        blocked = (rng.random() < .45) and not a["workaround"]
        data.append({"text": f"ticket {i}", "label": blocked, "attrs": a})

    def core_fn(ex):
        a = ex["attrs"]
        z = (1.4 if ex["label"] else -1.4) + 1.6 * a["angry"] + 2.2 * a["workaround"] - 3.0 * a["sarcastic"]
        return [sigmoid(z + noise(ex["text"], "core", 2.0))]

    keywords = {"workaround": ["workaround"], "angry": ["angry", "frustrat"], "sarcastic": ["sarcas"]}
    pool = [{"name": "mentions_workaround", "instructions": "Does the customer mention a workaround?"},
            {"name": "angry_tone", "instructions": "Is the tone angry or frustrated?"},
            {"name": "sarcastic", "instructions": "Is the message sarcastic?"}] + NOISE_POOL
    return core, data, core_fn, keywords, pool


# --- Task 2: Choice core -------------------------------------------------------

LABELS = ["billing", "technical", "account"]


def choice_task(rng):
    core = Question("category", "What kind of issue is this?", "choice",
                    {"billing": "Payment, invoice, or subscription problem",
                     "technical": "Bug, crash, or performance issue",
                     "account": "Login, permissions, or profile issue"})
    data = []
    for i in range(300):
        label = rng.choice(LABELS)
        a = {"mentions_money": rng.random() < (.9 if label == "billing" else .4),  # distractor
             "login_words": label == "account" and rng.random() < .8,
             "error_words": label == "technical" and rng.random() < .8}
        data.append({"text": f"ticket {i}", "label": label, "attrs": a})

    def core_fn(ex):
        a = ex["attrs"]
        # When money is mentioned, the core loses the real signal and leans to billing;
        # recalibration alone can't recover the label, but login/error side questions can.
        signal = 0.3 if a["mentions_money"] else 2.0
        z = [signal if l == ex["label"] else 0.0 for l in LABELS]
        z[0] += 1.5 * a["mentions_money"]
        return softmax([v + noise(ex["text"], f"core{j}", 2.0) for j, v in enumerate(z)])

    keywords = {"mentions_money": ["money", "charge", "price"], "login_words": ["log in", "login", "password"],
                "error_words": ["error", "crash"]}
    pool = [{"name": "mentions_charge", "instructions": "Does the ticket mention money, a charge, or a price?"},
            {"name": "login_problem", "instructions": "Does the customer say they cannot log in?"},
            {"name": "error_message", "instructions": "Does the ticket mention an error or a crash?"}] + NOISE_POOL
    return core, data, core_fn, keywords, pool


# --- Task 3: Score core --------------------------------------------------------


def score_task(rng):
    levels = ["Not proficient", "Developing", "Adequate", "Proficient", "Native-like"]
    core = Question("grammar", "Rate the essay's control of grammar.", "score", levels)
    data = []
    for i in range(300):
        level = rng.randint(0, 4)
        a = {"long": rng.random() < .4, "agreement_errors": rng.random() < max(.05, .8 - .2 * level)}
        data.append({"text": f"essay {i}", "label": level, "attrs": a})

    def core_fn(ex):
        a = ex["attrs"]
        center = ex["label"] + 1.3 * a["long"] + noise(ex["text"], "core", 1.5)  # long essays get overrated
        return softmax([-1.2 * (k - center) ** 2 for k in range(5)])

    keywords = {"long": ["long", "length"], "agreement_errors": ["agreement", "verb"]}
    pool = [{"name": "long_essay", "instructions": "Is the essay long?"},
            {"name": "agreement_errors", "instructions": "Does the essay have subject-verb agreement errors?"}] + NOISE_POOL
    return core, data, core_fn, keywords, pool


# --- Runner --------------------------------------------------------------------


def run(name, task, seed=7):
    rng = random.Random(seed)
    core, data, core_fn, keywords, pool = task(rng)
    rng.shuffle(data)
    n = len(data)
    train, val, test = data[: int(.4 * n)], data[int(.4 * n): int(.65 * n)], data[int(.65 * n):]

    backend = MockJev(data, core, core_fn, keywords)
    opt = SideQuestionOptimizer(teacher=mock_teacher(pool), max_questions=10, max_metric_calls=600,
                                reflection_minibatch_size=16, seed=0, display_progress_bar=False)
    program = opt.compile(core, backend, ["text"], "label", train, val)

    y = encode_labels(core, test, "label")
    core_ans = program.prober.answers(test, [core])[0]
    side = program.prober.side_matrix(test, program.questions)
    raw = (core_ans[:, 0] if core.kind == "noul" else core_ans if core.kind == "choice"
           else (core_ans * np.arange(core.size)).sum(1))
    results = {
        "raw core": summary_metrics(core, raw, y),
        "recalibrated core": summary_metrics(core, program.baseline.predict(core_ans, np.zeros((len(test), 0))), y),
        "with side questions": summary_metrics(core, program.combiner.predict(core_ans, side), y),
    }

    print(f"\n=== {name} ({core.kind} core, test n={len(test)}) ===")
    for q, w in zip(program.questions, program.combiner.side_weights()):
        print(f"  weight {w:+.2f}  {q.instructions}")
    keys = [k for k in next(iter(results.values())) if k != "mean_example_score"]
    print("  " + " | ".join(f"{k:>18}" for k in ["", *keys]))
    for label, m in results.items():
        print("  " + " | ".join([f"{label:>18}", *(f"{m[k]:>18.3f}" for k in keys)]))
    print(f"  mock Jev calls during optimization: {backend.calls}")
    print("  example output:", program(text=test[0]["text"])[core.name])


if __name__ == "__main__":
    run("Support triage", noul_task)
    run("Ticket category", choice_task)
    run("Essay grammar", score_task)
