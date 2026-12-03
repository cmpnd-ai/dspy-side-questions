"""Second teacher call that nominates questions, with and without measurements of the current ones.

Usage: nominate.py <task> [rep]
Round 1 is the base-prompt call from one_call.py (cached). Round 2 asks the teacher for new questions
only. The pool is the round 1 questions plus the nominations, and the L1 fit decides which carry weight.
- plain: the teacher sees each current question with its weight.
- measured: the teacher also sees each question's yes rate, its gain, its most similar question and
  how often it lines up with the reader's answer, all measured on the train set.
Every arm is fitted on the train set and scored on the test set.
Results go to experiments/prompts/results/nominate_<task>.json.
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from one_call import BASE, ROOT, TASKS  # also loads API keys

import dspy
import numpy as np

from dspy_side_questions.adapter import COMPONENT
from dspy_side_questions.backend import DSPyDecisionBackend, Prober
from dspy_side_questions.decisions import decide, original_question
from dspy_side_questions.questions import dump_questions, parse_questions
from dspy_side_questions.reflection import ProposeAdditionalQuestions, llm_proposer, task_context_from_signature
from label_fit import LabelFit
from dspy.adapters.types.decision import decision_type

STEP4 = """4. Review the questions asked so far. Each comes with a weight that shows how strongly its answers
   moved the final answer. A weight near zero means its answers did not help, so replace it with a
   question about a different factor. Keep questions with large weights unless the examples show
   they mislead."""
ENDING = """Return at most max_questions questions. If the questions asked so far are already the best you
can do, return them unchanged."""
assert STEP4 in BASE and ENDING in BASE
NOMINATE_ENDING = """Return at most max_questions new questions. Do not repeat or reword the questions asked so far."""
KEEP = """The questions asked so far stay in the list, and the final calculation ignores the ones that do
   not help. Write only new questions."""
PLAIN = BASE.replace(STEP4, f"""4. Review the questions asked so far. Each comes with a weight that shows how strongly its answers
   moved the final answer. {KEEP} Aim them at what the current questions miss: factors with no
   question yet, and items the final answer still gets wrong.""").replace(ENDING, NOMINATE_ENDING)
MEASURED = BASE.replace(STEP4, f"""4. Review the questions asked so far. Each comes with measurements over all the items with known
   correct answers:
   - weight: how strongly its answers moved the final answer.
   - yes_rate: the share of items that got a yes.
   - gain: how many points of accuracy the final answer loses when the question is left out. A gain
     near zero means the other questions already carry what it says.
   - most_similar: the other question whose answers agree most often with this one, and how often
     they agree. 1.0 means the two always agree or always disagree.
   - matches_reader: how often its answer lines up with the reader's answer to their question. 0.5
     means it tells you something independent of that answer, and 1.0 means it repeats it.
   {KEEP} Aim them at what the current questions miss: factors with no question yet, items the final
   answer still gets wrong, and splits that are closer to even than the questions with low yes rates.
   Avoid factors that questions with a high most_similar or matches_reader already cover.""").replace(ENDING, NOMINATE_ENDING)

task = sys.argv[1]
rep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sig, train, test = TASKS[task]()
predict = dspy.Predict(sig)
name = list(sig.output_fields)[0]
core = original_question(predict, name)
kind = decision_type(sig.output_fields[name])
prober = Prober(DSPyDecisionBackend(sig, dspy.LM("typesafe:jev-latest")), list(sig.input_fields))
context = task_context_from_signature(sig)


def accuracy(examples, corrected):
    raw = prober.answers(examples, [core])[0]
    return [float(decide(kind, core, {}, corrected[i], raw[i]).value == getattr(e, name))
            for i, e in enumerate(examples)]


def adapter_for(teacher=None, max_questions=10):
    return LabelFit(prober, core, name, train, teacher, max_questions, 1.0, seed=0, task_context=context,
                    n_folds=5, score_fn=lambda ex, pred: accuracy(ex, pred))


def test_accuracy(candidate, max_questions=10):
    adapter = adapter_for(max_questions=max_questions)
    qs, comb = adapter.questions(candidate), adapter.combiner(candidate)
    raw = prober.answers(test, [core])[0]
    acc = float(np.mean(accuracy(test, comb.predict(raw, prober.side_matrix(test, qs)))))
    kept = [q.instructions for q, w in zip(qs, comb.side_weights()) if w > 1e-6]
    return acc, kept


def agreement(a, b):
    m = float((a == b).mean())
    return max(m, 1 - m)


def measurements(candidate):
    """Per-question numbers on the train set; gain is cross-fitted accuracy lost without the question."""
    adapter = adapter_for()
    qs = adapter.questions(candidate)
    weights = adapter.combiner(candidate).side_weights()
    full = adapter.train_score(candidate)
    yes = prober.side_matrix(train, qs) > 0.5
    reader = prober.answers(train, [core])[0].argmax(1) == 0
    rows = []
    for j, q in enumerate(qs):
        rest = {COMPONENT: dump_questions([p for i, p in enumerate(qs) if i != j])}
        others = [(agreement(yes[:, j], yes[:, i]), qs[i].name) for i in range(len(qs)) if i != j]
        sim, sim_name = max(others) if others else (0.0, None)
        rows.append({"name": q.name, "question": q.instructions,
                     **({"yes_means": q.criteria["true"]} if (q.criteria or {}).get("true") else {}),
                     **({"no_means": q.criteria["false"]} if (q.criteria or {}).get("false") else {}),
                     "weight": round(weights[j], 3), "yes_rate": round(float(yes[:, j].mean()), 2),
                     "gain": round(100 * (full - adapter.train_score(rest)), 1),
                     "most_similar": {"name": sim_name, "agreement": round(sim, 2)},
                     "matches_reader": round(agreement(yes[:, j], reader), 2)})
    return rows


def nominate(instructions, questions_so_far, examples):
    propose = dspy.Predict(ProposeAdditionalQuestions.with_instructions(instructions))
    options = {"noul": "yes/no", "choice": "pick one option", "score": "position on an ordered scale, lowest first"}
    lm = dspy.LM("openai/gpt-6.1-sol")
    with dspy.context(lm=lm):
        out = propose(task=context, question=json.dumps({"question": core.instructions, "answer_type": options[core.kind],
                                                         "answer_options": core.criteria}, indent=1),
                      questions_so_far=json.dumps(questions_so_far, indent=1),
                      examples=json.dumps(examples, default=str, indent=1), max_questions=10)
    return [{"name": q.name, "instructions": q.question, "true": q.yes_means, "false": q.no_means}
            for q in out.questions], lm.history[-1].get("usage")


# Round 1: the one_call.py base call on the same minibatch.
seed = {COMPONENT: "[]"}
ref = adapter_for()
batch = random.Random(f"{task}-minibatch-{rep}").sample(train, min(60, len(train)))
reflective = ref.make_reflective_dataset(seed, ref.evaluate(batch, seed, capture_traces=True), [COMPONENT])
round1 = adapter_for(llm_proposer(dspy.LM("openai/gpt-6.1-sol"))).propose_new_texts(seed, reflective, [COMPONENT])
r1_qs = ref.questions(round1)

# Round 2 sees the same minibatch, now scored with the round 1 questions.
examples = ref.make_reflective_dataset(round1, ref.evaluate(batch, round1, capture_traces=True), [COMPONENT])[COMPONENT]
measured = measurements(round1)
plain = [{k: m[k] for k in ("name", "question", "yes_means", "no_means", "weight") if k in m} for m in measured]

out = {"task": task, "rep": rep, "round1_measurements": measured, "arms": {}}
acc, kept = test_accuracy(round1)
out["arms"]["round1"] = {"test": acc, "kept": kept, "pool": len(r1_qs)}
print(f"{task} rep {rep}: round1 test {acc:.3f}, {len(kept)}/{len(r1_qs)} questions carry weight", flush=True)
for m in measured:
    print(f"  w {m['weight']:.2f} yes {m['yes_rate']:.2f} gain {m['gain']:+.1f} sim {m['most_similar']['agreement']:.2f} "
          f"reader {m['matches_reader']:.2f}  {m['question'][:70]}", flush=True)

with ThreadPoolExecutor(2) as pool:
    nominated = dict(zip(("plain", "measured"),
                         pool.map(lambda a: nominate(*a), ((PLAIN, plain, examples), (MEASURED, measured, examples)))))
for arm, (new, usage) in nominated.items():
    pool_text = json.dumps([q.to_side_json() for q in r1_qs] + new)
    candidate = {COMPONENT: dump_questions(parse_questions(pool_text, 30, reserved={core.name}))}
    n_pool = len(parse_questions(candidate[COMPONENT], 30))
    acc, kept = test_accuracy(candidate, max_questions=30)
    new_kept = [q for q in kept if q not in {p.instructions for p in r1_qs}]
    out["arms"][arm] = {"test": acc, "kept": kept, "pool": n_pool, "nominated": new, "usage": usage}
    print(f"{task} rep {rep}: {arm} test {acc:.3f}, {len(kept)}/{n_pool} questions carry weight, "
          f"{len(new_kept)} of them new", flush=True)
    for q in new:
        print(f"    {'kept' if q['instructions'] in kept else '    '}  {q['instructions'][:90]}", flush=True)
json.dump(out, open(os.path.join(ROOT, f"experiments/prompts/results/nominate_{task}.json"), "w"), indent=1, default=str)
