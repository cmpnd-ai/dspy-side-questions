"""Side-question optimizer on SummEval consistency (Score core), one outer fold.

Usage: run.py <fold> [proposals per fold] [folds]
Folds split by source document, so a document's 16 summaries stay together. Inside each fold, the
remaining documents split 2:1 into train and val. Results go to experiments/summeval/results/latest/.
"""

import json
import os
import random
import sys
import time

sys.path.insert(0, "/Users/dbreunig/Development/cmpnd/dspy-question-decompose")
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

import numpy as np
import pyarrow.parquet as pq
import dspy
from dotenv import dotenv_values

env = dotenv_values("/Users/dbreunig/Development/cmpnd/grand-comfort-bench/.env")
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

from sideq import DSPyJevBackend, Question, SideQuestionOptimizer, encode_labels, task_context_from_signature

INSTRUCTIONS = (
    "Rate the factual consistency of a summary with its source document. A factually consistent summary "
    "contains only statements that are entailed by the source document. A summary that contains facts "
    "not found in the document, or facts that contradict it, is less consistent."
)
LEVELS = [
    "Most statements in the summary are unsupported by the document or contradict it.",
    "Several statements in the summary are unsupported by the document or contradict it.",
    "Some statements in the summary are unsupported by the document or contradict it.",
    "The summary is mostly supported by the document, with a minor unsupported or inaccurate detail.",
    "Every statement in the summary is supported by the document.",
]
QUESTION = "How factually consistent is the summary with the document?"


def load():
    docs = pq.read_table(f"{S}/data/summeval/summeval.parquet").to_pylist()
    rows = []
    for d in docs:
        for j, (summary, score) in enumerate(zip(d["machine_summaries"], d["consistency"])):
            rows.append({"doc_id": d["id"], "index": f"{d['id']}#{j}", "document": d["text"],
                         "summary": summary, "label": float(score) - 1.0})
    return docs, rows


def split_docs(doc_ids, k, seed):
    ids = sorted(doc_ids)
    random.Random(seed).shuffle(ids)
    return {d: i % k for i, d in enumerate(ids)}


def main(f, proposals=3, k=3):
    docs, rows = load()
    outer = split_docs([d["id"] for d in docs], k, "summeval-outer")
    test = [r for r in rows if outer[r["doc_id"]] == f]
    rest_docs = [d["id"] for d in docs if outer[d["id"]] != f]
    inner = split_docs(rest_docs, 3, f"summeval-inner-{f}")
    train = [r for r in rows if r["doc_id"] in inner and inner[r["doc_id"]] != 0]
    val = [r for r in rows if r["doc_id"] in inner and inner[r["doc_id"]] == 0]

    core = Question("consistency", QUESTION, "score", LEVELS)
    sig = dspy.Signature({"document": (str, dspy.InputField(desc="The source news article.")),
                          "summary": (str, dspy.InputField(desc="A machine-written summary of the article.")),
                          "consistency": (DSPyJevBackend.annotation(core), dspy.OutputField(desc=QUESTION))},
                         INSTRUCTIONS)
    jev = dspy.LM("typesafe:jev-latest")
    teacher_lm = dspy.LM("openai/gpt-6.1-sol")
    backend = DSPyJevBackend(sig, jev)
    opt = SideQuestionOptimizer(reflection_lm=teacher_lm, max_questions=10, max_metric_calls=None,
                                max_proposals=proposals, reflection_minibatch_size=30, seed=f,
                                display_progress_bar=False)
    t0 = time.time()
    program = opt.compile(core, backend, ["document", "summary"], "label", train, val,
                          task_context=task_context_from_signature(sig))
    P = program.prober
    core_te = P.answers(test, [core])[0]
    side_te = P.side_matrix(test, program.questions)
    levels = np.arange(core.size)
    raw = (core_te * levels).sum(1) / core_te.sum(1)
    base = program.baseline.predict(core_te, np.zeros((len(test), 0)))
    final = program.combiner.predict(core_te, side_te)
    y = encode_labels(core, test, "label")
    out = {
        "fold": f, "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "seconds": round(time.time() - t0), "jev_calls": backend.calls, "teacher_calls": len(teacher_lm.history),
        "candidates": [c["side_questions"] for c in program.gepa_result.candidates],
        "val_scores": program.gepa_result.val_aggregate_scores,
        "questions": [q.to_side_json() for q in program.questions],
        "weights": program.combiner.side_weights(),
        "combiner": {"coef": program.combiner.coef, "intercept": program.combiner.intercept},
        "rows": [{"index": r["index"], "doc_id": r["doc_id"], "y": float(y[i]), "raw": float(raw[i]),
                  "baseline": float(base[i]), "final": float(final[i])} for i, r in enumerate(test)],
        "jev_prompt_tokens": sum((h.get("usage") or {}).get("prompt_tokens", 0) or 0 for h in jev.history),
        "teacher_usage": [h.get("usage") for h in teacher_lm.history],
    }
    os.makedirs(f"{S}/summeval/results/latest", exist_ok=True)
    json.dump(out, open(f"{S}/summeval/results/latest/fold{f}.json", "w"), indent=1, default=str)
    print(f"fold {f} DONE {out['seconds']}s jev={out['jev_calls']} teacher={out['teacher_calls']} "
          f"kept={len(program.questions)}", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
