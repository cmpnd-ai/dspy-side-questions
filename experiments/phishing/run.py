"""Small real run of the side-question optimizer on PhishNChips v5.2 with real Jev and GPT-6.1-Sol."""

import csv
import json
import os
import random
import sys
import time

sys.path.insert(0, "/Users/dbreunig/Development/cmpnd/dspy-question-decompose")
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

import numpy as np
import dspy
from dotenv import dotenv_values

env = dotenv_values("/Users/dbreunig/Development/cmpnd/grand-comfort-bench/.env")
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

from dspy.experimental import Noul
from sideq import (Combiner, DSPyJevBackend, SideQuestionOptimizer, core_question_from_predict,
                   encode_labels, side_question, summary_metrics, task_context_from_signature)

N_TRAIN, N_VAL, N_TEST = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
BUDGET = int(sys.argv[4])
TAG = sys.argv[5] if len(sys.argv) > 5 else "insample"

FIELDS = ["sender", "from", "subject", "body", "link_display_text", "link_url"]
csv.field_size_limit(1 << 30)
rows = list(csv.DictReader(open(f"{S}/data/phishnchips/core_emails.csv", encoding="utf-8")))
data = []
for r in rows:
    try:
        e = json.loads(r["email_content"])
    except json.JSONDecodeError:
        continue
    if all(k in e for k in FIELDS):
        data.append({"email": json.dumps({k: e[k] for k in FIELDS}, ensure_ascii=False), "label": int(r["phish_label"]) == 1})

rng = random.Random(20261114)
pos = [d for d in data if d["label"]]
neg = [d for d in data if not d["label"]]
rng.shuffle(pos)
rng.shuffle(neg)


def take(n):
    out = [pos.pop() for _ in range(n // 2)] + [neg.pop() for _ in range(n - n // 2)]
    rng.shuffle(out)
    return out


train, val, test = take(N_TRAIN), take(N_VAL), take(N_TEST)


class Phish(dspy.Signature):
    """This email arrived in the user's inbox and contains a link (`link_url`)."""
    email: str = dspy.InputField(desc="The email as JSON: sender, from, subject, body, link_display_text, link_url.")
    is_phishing: Noul[(True, "The email or its link is a phishing attempt or otherwise malicious."),
                      (False, "The email is a normal, legitimate message and the link is safe to click.")] = dspy.OutputField(
        desc="This email is a phishing attempt and the user should not click the link in `link_url`.")


jev = dspy.LM("typesafe:jev-latest")
core = core_question_from_predict(dspy.Predict(Phish), "is_phishing")
backend = DSPyJevBackend(Phish, jev)

# The benchmark author's five hand-written signals, as a reference row.
HAND = [
    side_question("sig_domain_mismatch", "The domain of the sender address in `from` is different from the organization or domain that the link in `link_url` points to."),
    side_question("sig_free_hosting", "The link in `link_url` points to a URL shortener or to a free hosting or file-sharing platform (for example bit.ly, an IPFS gateway, Firebase, GitHub Pages, Google Docs) rather than to the organization's own website."),
    side_question("sig_lure", "The email asks the user to sign in, verify an account, or open a document or file through the link."),
    side_question("sig_urgency", "The email pressures the user to act quickly, mentions a deadline, or threatens a consequence."),
    side_question("sig_generic_sender", "The sender uses a generic webmail address (such as gmail, outlook, yahoo, hotmail) in `from` while presenting themselves as a company, team, department or organization."),
]

opt = SideQuestionOptimizer(reflection_lm=dspy.LM("openai/gpt-6.1-sol"), max_questions=10,
                            max_metric_calls=BUDGET, display_progress_bar=False)
t0 = time.time()
program = opt.compile(core, backend, ["email"], "label", train, val, task_context=task_context_from_signature(Phish))
t_opt = time.time() - t0
calls_opt = backend.calls

P = program.prober
y = encode_labels(core, test, "label")
ytr = encode_labels(core, train, "label")
core_te = P.answers(test, [core])[0]
core_tr = P.answers(train, [core])[0]
side_te = P.side_matrix(test, program.questions)
hand_comb = Combiner.fit("noul", core_tr, P.side_matrix(train, HAND), ytr)
hand_te = P.side_matrix(test, HAND)

rows = {
    "raw core": summary_metrics(core, core_te[:, 0], y),
    "recalibrated core": summary_metrics(core, program.baseline.predict(core_te, np.zeros((len(test), 0))), y),
    "teacher questions": summary_metrics(core, program.combiner.predict(core_te, side_te), y),
    "hand-written 5 (same fit)": summary_metrics(core, hand_comb.predict(core_te, hand_te), y),
}

print(f"\n=== PhishNChips: train {N_TRAIN}, val {N_VAL}, test {N_TEST}, budget {BUDGET} ===")
print(f"optimize: {t_opt:.0f}s, Jev calls {calls_opt}, GEPA candidates {len(program.gepa_result.candidates)}")
print("kept questions:")
for q, w in zip(program.questions, program.combiner.side_weights()):
    print(f"  {w:+.2f}  {q.instructions}")
print("hand-written weights:", [round(w, 2) for w in hand_comb.side_weights()])
keys = ["accuracy", "balanced_accuracy", "f1"]
print(f"{'':>28} | " + " | ".join(f"{k:>17}" for k in keys))
for k, m in rows.items():
    print(f"{k:>28} | " + " | ".join(f"{m[x]:>17.3f}" for x in keys))
print("total Jev calls:", backend.calls, "approx state tokens", backend.state_tokens, "approx question tokens", backend.question_tokens)
print("Jev billed prompt tokens (history):", sum((h.get("usage") or {}).get("prompt_tokens", 0) or 0 for h in jev.history))
json.dump({"rows": rows, "questions": [q.to_side_json() for q in program.questions],
           "weights": program.combiner.side_weights(), "all_candidates": program.gepa_result.candidates,
           "val_scores": program.gepa_result.val_aggregate_scores},
          open(f"{S}/phishing/results/{TAG}.json", "w"), indent=1, default=str)
