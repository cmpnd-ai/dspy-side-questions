"""Does the core answer's confidence help the combiner?

Usage: features.py [task ...]    (default: all five)

For each benchmark, the side questions are fixed to those of the saved program from its user run. The
combiner is fitted twice on train, as SideQuestions.compile fits it (stratified folds, C chosen by
cross-fitted loss, Score cuts fitted on cross-fitted values):
- base: [core features, side probabilities], the default.
- confidence: the same plus the core answer's Jev confidence and confidence times each core feature.
Both are scored on test: accuracy, or QWK for CIRCL. Results go to experiments/confidence/results/features_<task>.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "prompts"))
from one_call import TASKS  # also loads API keys

import dspy
import numpy as np
from dspy.adapters.types.decision import decision_type
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from loaders import load_circl, load_ghostbuster
from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.combiner import Combiner
from dspy_side_questions.decisions import choice_confidence, decide, original_question, score_confidence
from dspy_side_questions.questions import Question, dump_questions
from label_fit import LabelFit

BENCHMARKS = {
    "opspam": (TASKS["opspam"], "opspam/results/user/program.json"),
    "ghostbuster": (load_ghostbuster, "ghostbuster/results/user/program.json"),
    "beemo_model": (TASKS["beemo_model"], "beemo/results/user/model_program.json"),
    "learned_hands_consumer": (TASKS["learned_hands_consumer"], "legalbench/results/user/learned_hands_consumer_program.json"),
    "circl": (load_circl, "circl/results/user/program.json"),
}

_base_features = Combiner.original_features
USE_CONFIDENCE = False


def original_features(self, original):
    f = _base_features(self, original)
    if not USE_CONFIDENCE:
        return f
    conf = np.array([(score_confidence if self.kind == "score" else choice_confidence)(row) for row in original])[:, None]
    return np.column_stack([f, conf, conf * f])


Combiner.original_features = original_features

out_dir = os.path.join(HERE, "results")
os.makedirs(out_dir, exist_ok=True)
for task in sys.argv[1:] or list(BENCHMARKS):
    load, program_path = BENCHMARKS[task]
    sig, train, test = load()
    name = list(sig.output_fields)[0]
    predict = dspy.Predict(sig)
    core = original_question(predict, name)
    kind = decision_type(sig.output_fields[name])
    config = {"cuts": [i + 0.5 for i in range(core.size - 1)]} if core.kind == "score" else {}
    saved = json.load(open(os.path.join(EXP, program_path)))
    questions = [Question(**q) for q in saved["questions"]]
    prober = Prober(DSPyDecisionBackend(sig, dspy.LM("typesafe:jev-latest")), list(sig.input_fields))

    if core.kind == "score":
        metric = lambda e, p: 1 - ((p.level - getattr(e, name)) / 3) ** 2
        final = lambda ys, ds: cohen_kappa_score(ys, [d.level for d in ds], weights="quadratic")
        right = lambda d, y: d.level == y
    else:
        metric = lambda e, p: float(p.value == getattr(e, name))
        final = lambda ys, ds: float(np.mean([d.value == y for d, y in zip(ds, ys)]))
        right = lambda d, y: d.value == y

    def decisions(examples, corrected):
        raw = prober.answers(examples, [core])[0]
        return [decide(kind, core, config, corrected[i], raw[i]) for i in range(len(examples))]

    score_fn = lambda examples, corrected: [metric(e, d) for e, d in zip(examples, decisions(examples, corrected))]

    raw_test, side_test = prober.answers(test, [core])[0], prober.side_matrix(test, questions)
    ys = [getattr(e, name) for e in test]
    out = {"task": task, "questions": len(questions), "test": len(test), "arms": {}}
    for arm in ("base", "confidence"):
        USE_CONFIDENCE = arm == "confidence"
        adapter = LabelFit(prober, core, name, train, None, len(questions), None,
                           score_fn=score_fn, target_cuts=config.get("cuts"))
        candidate = {COMPONENT: dump_questions(questions)}
        comb = adapter.combiner(candidate)
        ds = decisions(test, comb.predict(raw_test, side_test))
        correct = [bool(right(d, y)) for d, y in zip(ds, ys)]
        conf = [d.confidence for d in ds]
        out["arms"][arm] = {"score": float(final(ys, ds)), "C": adapter.penalty(candidate),
                            "auc": float(roc_auc_score(correct, conf)) if 0 < sum(correct) < len(correct) else None,
                            # Side questions are the last columns; the confidence arm adds features before them.
                            "nonzero_side": int((np.abs(np.atleast_2d(comb.coef)[:, -len(questions):]).max(0) > 1e-6).sum())
                            if questions else 0}
        a = out["arms"][arm]
        print(f"{task:<24} {arm:<11} score {a['score']:.3f}  C {a['C']}  AUC {a['auc'] and round(a['auc'], 3)}  "
              f"side questions kept {a['nonzero_side']}/{len(questions)}", flush=True)
    json.dump(out, open(os.path.join(out_dir, f"features_{task}.json"), "w"), indent=1)
