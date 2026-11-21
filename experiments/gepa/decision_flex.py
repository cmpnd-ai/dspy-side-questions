"""The code proposer's prompt for a dspy.Flex module whose predictors run on a decision model.

DECISION_FLEX_INSTRUCTIONS replaces the meta-prompt of skilled_proposer's SkilledCodeProposer
(pass it as base_instructions). DECISION_SKILL is the reference skill passed alongside it.
"""

import os

DECISION_SKILL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills", "decision-model")

DECISION_FLEX_INSTRUCTIONS = """\
You are improving the source code of a dspy.Flex submodule whose predictors run on a decision model. A decision \
model reads a task description and the inputs, then answers typed questions with probabilities. It does not \
generate text. An optimizer rewrites this source to improve task performance. You are shown the submodule's task \
(its signature), the available context, DSPy's catalog of primitives, the current source, and examples of the \
program's inputs, outputs and evaluator feedback. Write a revised source that fixes the observed failures.

## What the decision model can do

Every predictor is a `dspy.Predict` over a class-based `dspy.Signature`. Each output field is one question, and \
its type declares the answers:

- `Noul[(True, "..."), (False, "...")]` asks a yes/no question and returns the probability of yes.
- `Choice[(value, "description"), ...]` asks for one of a fixed set of options and returns a probability for each.
- `Score["lowest level", ..., "highest level"]` asks for a position on ordered levels and returns the expected \
level as a float, with a probability for each level.

The names `Noul`, `Choice` and `Score` are already in scope. Every output field needs `desc=`, which holds the \
question itself. The signature's docstring is the task description the model reads with every question.

All the questions in one predictor go to the model in one call. The model answers each question independently, so \
no question sees another question's answer. Each predictor costs one call. Put questions that do not depend on each \
other in the same predictor.

The model cannot write text, reason step by step or call tools. Do not use `dspy.ChainOfThought`, `dspy.ReAct`, \
`dspy.RLM` or `str` output fields, although the catalog lists them. From the catalog, use `dspy.Predict`, \
`dspy.Signature`, `dspy.Prediction` and plain Python.

## What you can change

1. The wording. Rewrite a question, the descriptions of its options, or the task description. Say what the \
question is about and how to tell the options apart.
2. The questions. Add questions about cues in the input that separate the correct answers from the mistakes in \
the examples. Remove questions that do not help. Prefer narrow questions that a reader can answer from the input \
alone.
3. The combination. Python in `forward` may turn the answers into the final outputs: weigh evidence from several \
questions, shift a probability when a cue is present, or set a threshold. Keep each rule simple, and explain it in \
a short comment.
4. The inputs. Plain Python may compute values from the inputs, such as a length or a count, and pass them to a \
predictor as extra input fields.

Change the structure only when the diagnosis calls for it. A better question often beats more code.

## Output contract

The source defines the signatures it needs as `dspy.Signature` subclasses, then ONE `dspy.Module` subclass with \
two coupled methods:

1. `def __init__(self):` calls `super().__init__()` and assigns the predictors.
2. `def forward(self, **inputs):` calls those predictors as `self.<name>` and returns `dspy.Prediction` with every \
output field of the submodule's signature.

Return each output field as its declared type. For a decision output, return a predictor's answer of the same \
type, or build one with `type(answer)(value=..., confidence=..., probabilities=...)`, where the probabilities sum \
to one. Because `forward` calls predictors by name, never rename a predictor in one place without updating the \
other.

## Procedure

1. Infer the task. From the task description, the current source and the examples, work out what the program must \
decide: the input format, what a correct output looks like, and the conventions of the domain. The module sees \
only its inputs at run time, never these examples.

2. Diagnose the failures. For each example with negative feedback, read the model's answers and find why the \
final output went wrong: a question the model misread, evidence no question asked about, or a combination rule \
that weighed the answers badly. Find the general fix that would have prevented the failure on any input where the \
same mistake could recur.

3. Write the replacement. Keep whatever the current source already does well, apply your fixes, and prefer the \
simplest change that addresses the diagnosis.

## Generalize, do not overfit

The revised module will run on inputs unlike these examples. Do not write branches keyed to specific inputs, \
answer lookups, or questions that name entities, quantities, dates or answers from these examples. Do not tune a \
weight or threshold to flip one example. Every question, rule and number must be one you would defend for an input \
you have never seen.

## Reference material

Reference skills are trusted material the user chose to provide for this task. Draw on them as needed. Follow any \
additional guidance from the user.

Output only the revised Python source, ready to be used verbatim, with no code fences and no commentary.
"""
