"""ReAnchor on the Jev baseline for each benchmark in the results table.

Usage: run.py [task ...]    (default: all nine)
Each task uses the split, signature and per-example metric of its run_user.py. ReAnchor fits the
baseline's threshold, Choice weights or Score cuts on the train set; the calibrated program is scored
on the test set with the table's measure (accuracy; Spearman for SummEval; QWK for CIRCL).
Results go to experiments/reanchor/results/<task>.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "prompts"))
from one_call import TASKS, load_legalbench  # also loads API keys

import dspy
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from dspy.teleprompt.reanchor.reanchor import ReAnchor
from loaders import load_circl, load_ghostbuster
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question

def load_summeval():
    import importlib.util
    spec = importlib.util.spec_from_file_location("summeval_task", os.path.join(EXP, "summeval", "task.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    docs, rows = R.load()
    split = R.split_docs([d["id"] for d in docs], 6, "summeval-user")
    to_ex = lambda r: dspy.Example(document=r["document"], summary=r["summary"], consistency=r["label"]).with_inputs("document", "summary")
    core = Question("consistency", R.QUESTION, "score", R.LEVELS)
    sig = dspy.Signature({"document": (str, dspy.InputField(desc="The source news article.")),
                          "summary": (str, dspy.InputField(desc="A machine-written summary of the article.")),
                          "consistency": (annotation(core), dspy.OutputField(desc=R.QUESTION))},
                         R.INSTRUCTIONS)
    return (sig, [to_ex(r) for r in rows if 2 <= split[r["doc_id"]] < 5], [to_ex(r) for r in rows if split[r["doc_id"]] < 2])


LOADERS = {"ghostbuster": load_ghostbuster, "beemo_model": TASKS["beemo_model"], "opspam": TASKS["opspam"],
           "learned_hands_consumer": TASKS["learned_hands_consumer"], "circl": load_circl,
           "diversity_5": lambda: load_legalbench("diversity_5"), "beemo_expert_edited": TASKS["beemo_expert_edited"],
           "diversity_6": lambda: load_legalbench("diversity_6"), "summeval": load_summeval}

out_dir = os.path.join(HERE, "results")
os.makedirs(out_dir, exist_ok=True)
for task in sys.argv[1:] or list(LOADERS):
    sig, train, test = LOADERS[task]()
    name = list(sig.output_fields)[0]

    if task == "circl":
        metric = lambda e, p, trace=None: 1 - ((p.severity.level - e.severity) / 3) ** 2
        final = lambda ys, ps: cohen_kappa_score(ys, [p.level for p in ps], weights="quadratic")
    elif task == "summeval":
        metric = lambda e, p, trace=None: 1 - abs(p.consistency.value - e.consistency) / 4
        final = lambda ys, ps: spearmanr([p.value for p in ps], ys).statistic
    else:
        metric = lambda e, p, trace=None, name=name: float(getattr(p, name).value == getattr(e, name))
        final = lambda ys, ps: float(np.mean([p.value == y for p, y in zip(ps, ys)]))

    student = dspy.Predict(sig)
    student.set_lm(dspy.LM("typesafe:jev-latest"))
    reanchor = ReAnchor(metric, num_threads=8)
    calibrated = reanchor.compile(student, trainset=train)
    with ThreadPoolExecutor(8) as pool:
        preds = {n: [getattr(r, name) for r in pool.map(lambda e: prog(**e.inputs()), test)]
                 for n, prog in (("student", student), ("reanchor", calibrated))}
    ys = [getattr(e, name) for e in test]
    scores = {n: float(final(ys, p)) for n, p in preds.items()}
    print(f"{task}: train {len(train)}, test {len(test)}; student {scores['student']:.3f}, ReAnchor {scores['reanchor']:.3f}; "
          f"fitted {reanchor.report.get('fitted')}", flush=True)
    json.dump({"task": task, "scores": scores, "report": reanchor.report},
              open(os.path.join(out_dir, f"{task}.json"), "w"), indent=1, default=str)
