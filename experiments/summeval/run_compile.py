"""SummEval consistency through SideQuestions.compile, one outer fold.

Usage: run_compile.py <fold> [proposals] [folds]
Every split is by source article: the outer test fold, then train, search val and check (4:1:1)
from the remaining articles. GEPA scores candidates with per-example closeness; the final check
uses Spearman with the expert ratings. Results go to experiments/summeval/results/compile/.
"""

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/Users/dbreunig/Development/cmpnd/dspy-question-decompose")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

import dspy
from dotenv import dotenv_values
from scipy.stats import spearmanr

env = dotenv_values("/Users/dbreunig/Development/cmpnd/grand-comfort-bench/.env")
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]

import run as R  # data loading, instructions and levels shared with the earlier run
from sideq import DSPyJevBackend, Question, SideQuestion, SideQuestions


def closeness(example, pred, trace=None):
    return 1 - abs(pred.consistency.value - example.consistency) / 4


def spearman(examples, preds):
    return spearmanr([p.consistency.value for p in preds], [e.consistency for e in examples]).statistic


def main(f, proposals=3, k=3):
    docs, rows = R.load()
    outer = R.split_docs([d["id"] for d in docs], k, "summeval-outer")
    rest = [d["id"] for d in docs if outer[d["id"]] != f]
    inner = R.split_docs(rest, 6, f"summeval-compile-{f}")  # parts 0-3 train, 4 search val, 5 check
    part = lambda r: inner.get(r["doc_id"])
    to_ex = lambda r: dspy.Example(document=r["document"], summary=r["summary"], consistency=r["label"],
                                   doc_id=r["doc_id"], index=r["index"]).with_inputs("document", "summary")
    test = [to_ex(r) for r in rows if outer[r["doc_id"]] == f]
    train = [to_ex(r) for r in rows if part(r) is not None and part(r) < 4]
    val = [to_ex(r) for r in rows if part(r) == 4]
    check = [to_ex(r) for r in rows if part(r) == 5]

    core = Question("consistency", R.QUESTION, "score", R.LEVELS)
    sig = dspy.Signature({"document": (str, dspy.InputField(desc="The source news article.")),
                          "summary": (str, dspy.InputField(desc="A machine-written summary of the article.")),
                          "consistency": (DSPyJevBackend.annotation(core), dspy.OutputField(desc=R.QUESTION))},
                         R.INSTRUCTIONS)
    student = dspy.Predict(sig)
    student.set_lm(dspy.LM("typesafe:jev-latest"))
    teacher_lm = dspy.LM("openai/gpt-6.1-sol")
    opt = SideQuestions(closeness, reflection_lm=teacher_lm, dataset_metric=spearman, max_proposals=proposals,
                        reflection_minibatch_size=30, seed=f, display_progress_bar=False)
    t0 = time.time()
    program = opt.compile(student, trainset=train, valset=val, checkset=check)

    def predict(prog):
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda ex: prog(**ex.inputs()).consistency.value, test))

    student_test, program_test = predict(student), predict(program)
    out = {"fold": f, "n_train": len(train), "n_val": len(val), "n_check": len(check), "n_test": len(test),
           "seconds": round(time.time() - t0), "returned": type(program).__name__,
           "report": opt.report, "teacher_calls": len(teacher_lm.history),
           "teacher_usage": [h.get("usage") for h in teacher_lm.history],
           "rows": [{"index": ex.index, "doc_id": ex.doc_id, "y": ex.consistency, "student": s, "program": p}
                    for ex, s, p in zip(test, student_test, program_test)]}
    os.makedirs(f"{S}/summeval/results/compile", exist_ok=True)
    json.dump(out, open(f"{S}/summeval/results/compile/fold{f}.json", "w"), indent=1, default=str)
    if isinstance(program, SideQuestion):
        program.save(f"{S}/summeval/results/compile/fold{f}_program.json")
    print(f"fold {f} DONE {out['seconds']}s returned={out['returned']} check={opt.report['check']} "
          f"teacher={out['teacher_calls']}", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
