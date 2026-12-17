# `SideQuestions`: A DSPy Optimizer for System One Programs

`dspy-side-questions` is a DSPy optimizer for programs that call system one (a.k.a decision models), like Jev. `SideQuestions` reviews program traces and creates additional yes/no questions, whose answers might inform the final output. It evaluates these candidate questions for their ability to contribute valuable information to the program, then compiles a final list of questions and writes a small regression model to compile the answers into final decisions.

For example, if our program's question is:

- Was this hotel review written by someone who did not actually stay at the hotel?

We can improve performance by asking the following questions as well:

- Does the review identify a specific booking channel or rewards program used to arrange the stay?
- Does the review tell a connected sequence of events, one incident leading to the next?
- Is the review mainly broad judgments about quality, comfort, cleanliness, service, or location?
- Does the review compare this experience with the author's own previous hotel experiences?

In our benchmarks, this raised accuracy by up to 49 points, at about twice the cost per call and 1.0 to 1.2 times the latency. Thanks to the caching behavior of system one models, adding additional questions does not scale our cost or latency linearly.

Read more about `SideQuestions` in [Optimizing Decision Models with Side Questions](https://www.cmpnd.ai/blog/optimizing-decision-models-side-questions.html) on the Cmpnd blog.

<img src="https://raw.githubusercontent.com/cmpnd-ai/dspy-side-questions/main/assets/hero.png" width="100%" alt="Bar chart of test accuracy on three benchmarks for Jev, GPT-6-Luna and Jev with SideQuestions. Deceptive hotel reviews: 57.3%, 72.0% and 79.5%. Beemo raw model output: 50.2%, 53.7% and 78.2%. Ghostbuster essays: 51.2%, 79.8% and 100.0%. Jev with SideQuestions answers in 0.07 s at $0.053 to $0.064 per 1,000 calls; GPT-6-Luna takes 1.5 to 2.1 s at $0.136 to $0.221.">

## How SideQuestions Works

System one models differ from LLMs, in three important ways:

- **They are fast, cheap and structured.** They read an input once and return typed answers as probabilities: yes/no (`Noul`), one of several options (`Choice`), a level on an ordered scale (`Score`), and more.
- **Extra questions cost little.** A request has one [state](https://docs.typesafe.ai/concepts/state.md), the task description and the input, plus any number of questions. The model reads the state once and answers each question against it [independently](https://docs.typesafe.ai/cookbooks/parallel_questions.md). A call with 11 questions costs about twice as much as a call with one.
- **They do not reason.** An LLM can work through a question from several angles before it answers. A system one model answers each question in one pass, so it struggles when a question is more complicated or can benefit from multiple assessments.

`SideQuestions` is an optimizer built for these unique attributes of system one models. It works like this:

1. `SideQuestions` runs the program on training examples and scores each output with your metric.
2. A reflection LLM reviews the results and suggests yes/no side questions that could help the program answer correctly.
3. The decision model answers the suggested questions on the training examples. `SideQuestions` measures how much each answer helps, gives it a weight, and drops questions that add nothing.
4. A small regression model combines the original answer with the accepted side answers to produce the final answer.

GEPA runs this loop several times, evolving new lists of side questions from the best lists so far. At the end, a held-out check set decides for each output whether to use the side questions, a reanchored answer or the student's original answer.

<img src="https://raw.githubusercontent.com/cmpnd-ai/dspy-side-questions/main/assets/side-questions.gif" width="100%" alt="Animation of one SideQuestions compile call in five steps. The student program asks Jev one question and misses two of three training reviews. A reflection LM reads the misses and writes yes/no side questions into the program. The program gains a regression, which fits a weight to each question from Jev's answers on the training reviews and gives an unhelpful question zero weight. The loop repeats and the third review turns right. On held-out hotel reviews, test accuracy rises from 0.573 for the student and 0.656 for the reanchored student to 0.795 with side questions.">

## SideQuestions in Action

Let's consider a program that tries to detect fake hotel reviews:

```python
import dspy
from dspy.experimental import Choice

Verdict = Choice[("Deceptive", "Fabricated by someone who did not stay at the hotel."),
                 ("Truthful", "Written by a real guest about an actual stay.")]


class Review(dspy.Signature):
    """Decide whether an online hotel review is a genuine guest review or a fake one."""

    review: str = dspy.InputField(desc="A review of a Chicago hotel.")
    verdict: Verdict = dspy.OutputField(
        desc="Was this hotel review written by someone who did not actually stay at the hotel?")


program = dspy.Predict(Review)
program.set_lm(dspy.LM("typesafe:jev-latest"))
```

When run, the above will ask a decision model one question, “Was this hotel review written by someone who did not actually stay at the hotel?”

A system one model reads the review once and answers with a probability, and on its own it gets 57% of reviews right. Fake reviews have clues that a system one model can spot, but a it might not connect those clues to its verdict. 

The optimizer shows a reflection LLM the program's mistakes and asks it to write yes/no questions about those clues. For example:

- Is the review mainly broad judgments about quality, comfort, cleanliness, service or location?
- Does the review name the booking channel or rewards program used for the stay?
- Does the review tell a connected sequence of events, one incident leading to the next?

Jev answers these side questions in the same request as the original question, so the review's tokens are billed once. A regression model fitted on your metric learns how much each answer should move the verdict. GEPA tries several lists of side questions and keeps the best one. On this benchmark, the optimized program gets 80% of reviews right.

A program with several outputs shares one list of side questions, and each output gets its own regression model. The regression's L1 penalty gives unhelpful questions zero weight, and the returned program stops asking them.

---

## Install

The package needs Python 3.11 or later and DSPy 3.5.

```bash
pip install dspy-side-questions
```

The decision LM and the reflection LM each need their provider's key in the environment, such as `TYPESAFE_API_KEY` for Jev.

## Usage

```python
import dspy
from dspy.experimental import Noul

from dspy_side_questions import SideQuestions


class Phish(dspy.Signature):
    """Classify an email."""

    email: str = dspy.InputField(desc="The full email, headers and body.")
    is_phishing: Noul[(True, "A phishing attempt"), (False, "Legitimate")] = dspy.OutputField(
        desc="Is this email phishing?")


def accuracy(example, pred, trace=None):
    return float(pred.is_phishing.value == example.is_phishing)


student = dspy.Predict(Phish)
student.set_lm(dspy.LM("typesafe:jev-latest"))

optimizer = SideQuestions(accuracy, reflection_lm=dspy.LM("openai/gpt-6-luna"))
program = optimizer.compile(student, trainset=train, valset=val)

program(email="...").is_phishing  # a Noul, like the student's output
print(optimizer.report)
```

A signature with several decision outputs works the same way. The metric scores the whole prediction:

```python
from dspy.experimental import Choice, Score


class Ticket(dspy.Signature):
    """Triage a support ticket."""

    text: str = dspy.InputField()
    urgent: Noul = dspy.OutputField(desc="Is the ticket urgent?")
    team: Choice[("billing", "Billing"), ("tech", "Technical"), ("sales", "Sales")] = dspy.OutputField(
        desc="Which team should handle it?")
    anger: Score[("none", "low", "high", "extreme")] = dspy.OutputField(desc="How angry is the customer?")


def triage_score(example, pred, trace=None):
    return (float(pred.urgent.value == example.urgent) + float(pred.team.value == example.team)
            + 1 - abs(pred.anger.level - example.anger) / 3) / 3


student = dspy.Predict(Ticket)
student.set_lm(dspy.LM("typesafe:jev-latest"))

optimizer = SideQuestions(triage_score, reflection_lm=dspy.LM("openai/gpt-6-luna"))
program = optimizer.compile(student, trainset=train, valset=val)
```

### Known Limitations

- The student must be a `dspy.Predict`, or a module that holds exactly one `Predict`.
- Every output field is typed as `Noul`, `Choice` or `Score`. The signature may have several.

### What `compile` returns

`compile` holds half the valset out of the search (`check_fraction=0.5`). On that held-out half, it scores three options for each output:

1. `student`: the student's answer, unchanged.
2. `reanchor_only`: the student's answer [reanchored](https://www.cmpnd.ai/blog/building-jev-programs-with-dspy.html), with no side questions.
3. `side_questions`: the student's answer combined with the winning side questions.

Each output keeps the option with the highest score. On ties, it keeps the simpler option.

`compile` returns a copy of the student. If side questions are found that improve performance, the copy's `Predict` becomes a `SideQuestionsPredict` that asks those side questions in the same call as the original questions. An output that keeps `reanchor_only` gets its new threshold, weights or cuts in `Predict.fields`. If no output keeps side questions, the copy's `Predict` stays a plain `Predict`. If every output keeps `student`, the copy is unchanged.

### Reading the report

`optimizer.report` explains what `compile` chose. This report comes from the two-output hotel-review run under Results:

```python
{
 "chosen":  {"verdict": "side_questions", "positive": "student"},
 "check":   {"examples": 40, "student": 0.7625, "reanchor_only": 0.8125,
             "side_questions": 0.85, "selected": 0.85, "metric": "mean of metric"},
 "questions": [{"name": "spatial_observations", "instructions": "Does `review` describe a concrete spatial relationship, ...?", ...}, ...],
 "weights": {"verdict": [0.77, 0.05, 1.52, ...]},
 "accepted_candidates": 1,
 "val_scores": [0.85, 0.9375],
 "decision_calls": 480,
}
```

| Key | Meaning |
| --- | --- |
| `chosen` | The option each output uses in the returned program. |
| `check` | Scores on the held-out check set. `student`, `reanchor_only` and `side_questions` give every output the same option, and `side_questions` falls back to the student's answer for outputs without side-question weights. `selected` scores the mix in `chosen`, which is the returned program. Compare `selected` with `student` to see the improvement. On a small check set (`examples`), a few points can be noise. |
| `questions` | The side questions the returned program asks. Questions no output uses are dropped. |
| `weights` | For each output that chose side questions, its combiner's weight on each question, in the order of `questions`. A larger absolute weight moves the decision more. A weight of 0 means another output uses that question. |
| `accepted_candidates` | How many question lists the search accepted. |
| `val_scores` | Each accepted list's score on the search half of the valset, starting with the empty list. The search selected on these scores, so they run high. |
| `decision_calls` | Requests `compile` sent to the decision LM. |

### Saving and loading

`SideQuestionsPredict` keeps the student's signature and output types. It applies each field's threshold, Choice weights or Score cuts from `Predict.fields`. `program.save(path)` writes JSON. To restore it, build the student again, wrap it, then load the file:

```python
program = with_side_questions(student)
program.load(path)
```

`with_side_questions` swaps the student's `Predict` for an empty `SideQuestionsPredict`, which `load` fills in.

### Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `metric` | required | Per-example DSPy metric over the program's output. It returns a number, or a `dspy.Prediction` with `score` and `feedback`. GEPA scores every candidate with it, the combiners are fitted against it, and its feedback goes to the reflection LM. |
| `reflection_lm` | `None` | The LM that writes side questions. Required unless `questions_proposer` is given. |
| `questions_proposer` | `None` | A function that proposes side questions in place of the default proposer. |
| `dataset_metric` | `None` | `dataset_metric(examples, predictions)`. It replaces the mean of `metric` in the final comparison, for metrics such as Spearman, F1 or QWK. |
| `max_questions` | `None` | Side questions per candidate. `None` means 10 for one output and 15 for several. |
| `max_proposals` | 3 | GEPA iterations, each with at most one reflection call. |
| `reflection_minibatch_size` | 60 | Training examples the reflection LM sees per proposal. |
| `check_fraction` | 0.5 | Share of the valset held out for the final comparison. |
| `valset` (on `compile`) | `None` | Examples for the search and the final comparison. Without one, `compile` holds out a third of the trainset. |
| `checkset` (on `compile`) | `None` | An explicit check set. Pass one when examples come in groups that must not straddle the split. |
| `C` | `None` | Combiner penalty. `None` picks it for each output and candidate by cross-validation on the trainset. |
| `class_weight` | `None` | `"balanced"` reweights rare labels for Noul and Choice outputs. |
| `n_folds` | 5 | Cross-fitting folds for scoring trainset examples. |
| `num_threads` | 8 | Concurrent metric calls. |
| `log_dir` | `None` | A folder for the run's progress and checkpoints. `events.jsonl` gets a line per event, and `report.json` and `program.json` are written at the end. Call `compile` again with the same `log_dir` to resume from the last finished GEPA round, or with a larger `max_proposals` to continue a finished search. A file named `gepa.stop` in the folder ends the search after its current round. |

Other keyword arguments go to `gepa.optimize`. For example, `callbacks=[...]` adds GEPA callbacks.

### Fit a candidate from recorded answers

`fit_candidate` takes plain data and runs the same NumPy fits as `compile`. It makes no model or metric calls. Pass every field in one call, with rows in the same order across all matrices.

```python
from dspy_side_questions.numerics import fit_candidate

fits = fit_candidate(
    fields={"flag": {"kind": "noul", "original": [[.2], [.4], [.6], [.8]],
                     "scores": [[1, 0], [0, 1], [1, 0], [0, 1]]}},
    side=[[.1], [.9], [.2], [.8]],
    n_folds=2,
)
```

Each `original` row holds the original answer probabilities from the same request as `side`. Each `scores` row holds the metric score for every forced answer. Noul has one probability and two scores (false, true). Choice takes `labels` in probability order. Score uses ascending level order and accepts `target_cuts`.

Each result contains the full `combiner` for `Combiner.from_dict`, the chosen `C` and out-of-fold predictions (`oof`) for the fit rows, or `None` when cross-fitting is off. Fit the seed with one empty `side` row per example to get `reanchor` settings where possible. Cache that result separately from candidates with side questions.

---

## Results

Each benchmark below follows one protocol: one train/val/test split, one `compile` call with default settings, and a test-set comparison of the student and the returned program. `openai/gpt-6.1-sol` is the reflection LM.

### Across benchmarks, on Jev

`jev-latest` is the decision LM. The chart compares each result with DSPy's `ReAnchor`, which recalibrates the student's answer without adding questions.

<img src="https://raw.githubusercontent.com/cmpnd-ai/dspy-side-questions/main/assets/benchmarks.png" width="100%" alt="Bar chart of six benchmarks on Jev, each with Jev, Jev with ReAnchor and Jev with SideQuestions, and each arm's score, gain, questions per call, latency and cost. SideQuestions scores highest on five of the six.">

Side questions help most when the decision model ranks the inputs poorly. When it ranks them well and only its cutoff is wrong, reanchoring alone fixes the cutoff without extra questions.

### Across decision models, on deceptive hotel reviews

These runs repeat the hotel-review benchmark with three other decision models through the LunaRoute gateway.

<img src="https://raw.githubusercontent.com/cmpnd-ai/dspy-side-questions/main/assets/decision-models.png" width="100%" alt="Bar chart of hotel-review accuracy on four decision models. SideQuestions raises jev-latest from 0.573 to 0.795, clef-flash from 0.502 to 0.759, djev from 0.502 to 0.730 and pplx-decider-v1.3 from 0.566 to 0.836. Reusing Jev's side questions scores 0.750, 0.745 and 0.823 on the other three.">

The side questions also transfer between models. The questions found on Jev, with the combiner refitted to each model's answers, score 0.750 on clef-flash, 0.745 on djev and 0.823 on pplx-decider. Each of those is within 1.5 points of a fresh `compile` on the same model.

### Several outputs

These runs use a small slice of each benchmark (120 train, 80 val, 120 test) and two proposals, with `jev-latest` as the decision LM. The metric is the mean over outputs of a per-output score: 1 if correct for Choice and Noul, and 1 minus the level error over the scale's length for Score.

<img src="https://raw.githubusercontent.com/cmpnd-ai/dspy-side-questions/main/assets/several-outputs.png" width="100%" alt="Bar chart of three several-output benchmarks on Jev. Hotel reviews and polarity rise from 0.754 to 0.912, CVSS v3.1 base metrics from 0.769 to 0.897, and Measuring Hate Speech items from 0.807 to 0.879.">

Each output makes its own choice. In the CVSS run, confidentiality rose from 0.517 to 0.858 with side questions, and scope rose from 0.767 to 0.975 with reanchoring alone. The polarity output was already at 0.967 and kept the student's answer.

On the full CVSS split (400 train, 200 val, 210 test), one shared list of 15 side questions came within one point of eight separate single-output compiles, at 0.31 times their cost per CVE. Over three searches, its mean accuracy across the eight metrics was 0.910 to 0.913, against 0.917 for the separate compiles. The largest gap on any single metric was 2.4 to 5.2 points, usually on availability. The results are in [`experiments/cvss/results/shared/`](https://github.com/cmpnd-ai/dspy-side-questions/tree/main/experiments/cvss/results/shared/).

# Running the benchmarks

The benchmark scripts need the editable install from `requirements.txt`. They read `OPENAI_API_KEY` and `TYPESAFE_API_KEY` from the environment. A `.env` file in the project root also works, and variables already set in the shell take precedence. Run the scripts from the project root.

`experiments/download_data.py` downloads every dataset into `experiments/data/`. [`experiments/README.md`](https://github.com/cmpnd-ai/dspy-side-questions/blob/main/experiments/README.md) lists the sources and their licenses.

```bash
.venv/bin/python experiments/download_data.py                 # optional: dataset names
.venv/bin/python experiments/opspam/run_user.py
.venv/bin/python experiments/beemo/run_user.py model          # or expert_edited
.venv/bin/python experiments/ghostbuster/run_user.py
.venv/bin/python experiments/legalbench/run_user.py learned_hands_consumer
.venv/bin/python experiments/circl/run_user.py
.venv/bin/python experiments/cvss/run_user.py                 # optional: metric names
```

`experiments/multi_output/smoke.py <cvss|reviews|hate>` runs the several-output checks. `experiments/students/run.py <djev|clef-flash|pplx-decider|deepseek>` runs the decision-model comparison and also reads `LUNAROUTE_API_KEY`.

Each script makes live decision-LM and reflection-LM calls and overwrites the files in its `results/user/` folder.
