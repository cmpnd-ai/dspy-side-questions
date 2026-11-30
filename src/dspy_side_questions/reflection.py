"""The reflection step: how examples are shown to the reflection LM, and how it proposes side questions."""

from __future__ import annotations

import inspect
import json
from typing import Callable

import dspy
import numpy as np
import pydantic

from dspy_side_questions.decisions import EPS
from dspy_side_questions.questions import Question

InstructionProposer = Callable[..., list[dict]]
"""instruction_proposer(original, current, weights, examples, max_questions, task_context="") -> question dicts.

original is one Question, or a list of Questions when the program has several decision fields. current
holds the side questions asked so far and weights their combiner weights. Each returned dict has
"name", "instructions" and optional "true" and "false"."""


def task_context_from_signature(signature) -> str:
    """The part of the state that is the same for every example: task instructions and input fields."""
    lines = [f"Task description: {signature.instructions}".strip(), "Input fields:"]
    for name, fld in signature.input_fields.items():
        desc = (fld.json_schema_extra or {}).get("desc", "")
        lines.append(f"- {name}: {desc}" if desc and desc != f"${{{name}}}" else f"- {name}")
    return "\n".join(lines)


class ProposedQuestion(pydantic.BaseModel):
    """One of your yes/no questions."""

    name: str = pydantic.Field(description="Short snake_case identifier.")
    question: str = pydantic.Field(description="The yes/no question, asked about the item.")
    yes_means: str = pydantic.Field(default="", description="Optional: what a yes answer means, if not obvious.")
    no_means: str = pydantic.Field(default="", description="Optional: what a no answer means, if not obvious.")
    targets: str = pydantic.Field(description="Which factor this question covers, and what its answer reveals about their question.")


def default_proposer_instructions() -> str:
    """The default reflection prompt, for building variants."""
    return inspect.cleandoc(_proposer_signature().__doc__)


def _proposer_signature():
    class ProposeAdditionalQuestions(dspy.Signature):
        """Write yes/no questions whose answers help answer someone's question about many items.

        THE PROBLEM
        Someone needs one question answered for each of many items, such as forum posts, contract
        clauses or news summaries. They wrote a task description (task) and their question (question).
        A reader goes through the items one at a time. For each item, the reader sees the task
        description and the item, reads them once, and answers yes/no questions about what they read.
        The reader understands language and has good common sense. The reader cannot look anything up,
        take notes, or work through a problem step by step.

        The reader answers their question for every item and often gets it wrong. You cannot change
        their question. You can give the reader more yes/no questions to answer about each item. The
        reader answers each of your questions separately and never sees the answer to any other
        question. The answers to your questions, together with the reader's answer to their question,
        then decide the final answer.

        Your job is to write the questions whose answers would tell you the most about the right answer
        to their question.

        THINK OF IT AS TWENTY QUESTIONS
        Imagine playing twenty questions with one change: you must write down all your questions before
        any are answered. You cannot use one answer to choose the next question. A good list therefore
        covers the space. Each question splits the possible items in a different direction, and together
        the answers narrow down what kind of item this is. A question that almost every item answers the
        same way tells you nothing. A question that repeats another question tells you nothing new. A
        question about one unusual detail helps only in the rare game where that detail appears.

        Aim for:
        - Coverage. Every question should apply to nearly every item, and a sizable share of items should
          get a yes. A question that is yes for only a few items rarely helps.
        - Information. Each question should split the items along a dimension that matters for their
          question: an element of a rule in the task description, the topic, the parties, the setting,
          the kind of document or statement.
        - Supplement. Each question should reveal something that their question and your other questions
          do not. The reader already answers their question. Rewording it adds nothing, because the
          reader makes the same mistakes in the new wording.

        For example, suppose their question is "Is the will valid?" and the task description says a will
        is valid when the person making it signs it, two witnesses sign it, and the person is of sound
        mind. A good list asks about each part of that rule separately: "Did the person making the will
        sign it?", "Does the text say that witnesses signed the will?", "Does the text suggest the person
        was confused or seriously ill when signing?" It adds questions that describe the situation: "Is
        the will handwritten?", "Was the will changed after it was signed?", "Is a family member
        challenging the will?" Each of these applies to most items. A poor list asks narrow checks drawn
        from single mistakes, such as "Was the will written on a napkin?"

        HOW TO WORK
        1. Before reading the examples, list the factors that decide the answer to their question. Use
           the task description, their question and its answer options. Include the elements of any rule
           or definition, and the ways items commonly differ.
        2. Read the examples. Compare the items with poor scores with the items with good scores. Note
           which factors the reader seems to get wrong, and which kinds of item the reader handles badly.
        3. Write the list. Cover the factors from step 1, and give more questions to the factors behind
           the mistakes from step 2. Write each question so the reader can answer it from the item alone.
        4. Review the questions asked so far. Each comes with a weight that shows how strongly its answers
           moved the final answer. A weight near zero means its answers did not help, so replace it with a
           question about a different factor. Keep questions with large weights unless the examples show
           they mislead.

        HOW TO WRITE EACH QUESTION
        The reader takes each question literally and answers the question as written. The reader is good
        at common-sense judgments about meaning: the topic, the tone, who is involved, what is described.
        Write each question so the reader can make that judgment well:
        - Ask one judgment per question. If a question joins two conditions with "and", or asks "does X,
          and if so does Y", split it into two questions. The answers are combined afterward.
        - A short list of alternatives is fine when its items are examples of one idea, as in "Does the
          post mention rent, a lease, or a security deposit?" Split the list when its items are separate
          judgments.
        - Phrase the question so that yes means the property is present. Avoid negations such as "free
          of" or "does not", and never use a double negative.
        - Ask about the item directly, and name the item's field in backticks, such as `text`. Avoid
          questions about a property of a property, and questions that need several steps of reasoning.
        - Make the boundary between yes and no clear. A word such as "any" leaves no middle ground.
        - Ask whether something holds. The reader gives the probability of yes, and that probability
          does not measure how much of something there is.
        - Fill in yes_means and no_means only when the boundary is subtle. Put boundary cases,
          contrasts and exclusions there, and make them agree with the question. Leave them empty
          otherwise.
        - Keep counting, arithmetic, numeric comparisons and date ordering out of the questions. The
          reader does these unreliably.
        - Write every question in your own words. Do not quote or closely paraphrase any one item.

        Return at most max_questions questions. If the questions asked so far are already the best you
        can do, return them unchanged.
        """

        task: str = dspy.InputField(desc="The task description and the item fields the reader sees.")
        question: str = dspy.InputField(desc="Their question, its answer type, and its answer options.")
        questions_so_far: str = dspy.InputField(
            desc="Your questions asked so far, each with a weight that shows how strongly its answers moved the "
                 "final answer. A weight near zero means no effect."
        )
        examples: str = dspy.InputField(
            desc="Items, worst first. Each shows the item, its correct_answer (the answer that scores best), the "
                 "reader_answer to their question, the reader's probability of yes for each of your questions "
                 "(answers_to_your_questions), the final_answer, a score for the final answer (higher is better), "
                 "and, for some items, feedback on the final answer."
        )
        max_questions: int = dspy.InputField()
        factors: str = dspy.OutputField(desc="The factors that decide the answer to their question, one per line, written before reading the examples.")
        mistakes: str = dspy.OutputField(desc="The factors and kinds of item the reader seems to get wrong, one per line.")
        questions: list[ProposedQuestion] = dspy.OutputField()

    return ProposeAdditionalQuestions


def llm_proposer(reflection_lm, instructions: str | None = None) -> InstructionProposer:
    """The default instruction proposer, backed by a generative LM. instructions replaces the default prompt."""
    ProposeAdditionalQuestions = _proposer_signature()
    propose = dspy.Predict(ProposeAdditionalQuestions.with_instructions(instructions or default_proposer_instructions()))

    def proposer(original, current, weights, examples, max_questions, task_context=""):
        current_json = json.dumps(
            [{"name": q.name, "question": q.instructions, **({"yes_means": q.criteria["true"]} if (q.criteria or {}).get("true") else {}),
              **({"no_means": q.criteria["false"]} if (q.criteria or {}).get("false") else {}), "weight": round(w, 3)}
             for q, w in zip(current, weights)], indent=1
        ) if current else "None yet."
        options = {"noul": "yes/no", "choice": "pick one option", "score": "position on an ordered scale, lowest first"}
        if isinstance(original, (list, tuple)):
            question = {"question": "They ask several questions about each item. Your questions serve all of them.",
                        "answer_type": "one answer per question, listed in answer_options",
                        "answer_options": {q.name: {"question": q.instructions, "answer_type": options[q.kind],
                                                    "answer_options": q.criteria} for q in original}}
        else:
            question = {"question": original.instructions, "answer_type": options[original.kind],
                        "answer_options": original.criteria}
        with dspy.context(lm=reflection_lm):
            out = propose(
                task=task_context or "Not provided.",
                question=json.dumps(question, indent=1),
                questions_so_far=current_json,
                examples=json.dumps(examples, default=str, indent=1),
                max_questions=max_questions,
            )
        return [{"name": q.name, "instructions": q.question, "true": q.yes_means, "false": q.no_means}
                for q in out.questions]

    return proposer


# --- how one example is shown to the reflection LM ---


def _describe(original: Question, answer, pred):
    """The model's answer and the corrected answer, in the form the reflection LM reads."""
    if original.kind == "noul":
        return round(float(answer[0]), 3), round(float(pred), 3)
    if original.kind == "choice":
        fmt = lambda v: {str(l): round(float(p), 3) for l, p in zip(original.labels, v)}
        return fmt(answer), fmt(pred)
    expected = float((answer * np.arange(len(answer))).sum() / max(answer.sum(), EPS))
    return round(expected, 2), round(float(pred), 2)


def _answer_label(original: Question, best):
    if original.kind == "choice":
        return original.labels[int(best)]
    return bool(best) if original.kind == "noul" else float(best)


def field_record(original: Question, item: dict, qs, answer, side, pred, best, score, feedback=None) -> dict:
    """One example for one output field. correct_answer is the answer the metric scores highest."""
    model_answer, corrected = _describe(original, answer, pred)
    row = {"item": item, "correct_answer": _answer_label(original, best), "reader_answer": model_answer,
           "answers_to_your_questions": {q.name: round(float(side[j]), 3) for j, q in enumerate(qs)},
           "final_answer": corrected, "score": round(float(score), 3)}
    if feedback:
        row["feedback"] = feedback
    return row


def example_record(rows: dict[str, dict], feedback=None) -> dict:
    """One example as the reflection LM sees it: the field record, or with several fields, one entry per field."""
    if len(rows) == 1:
        return next(iter(rows.values()))
    first = next(iter(rows.values()))
    return {"item": first["item"],
            "their_questions": {n: {k: r[k] for k in ("correct_answer", "reader_answer", "final_answer")}
                                for n, r in rows.items()},
            "answers_to_your_questions": first["answers_to_your_questions"],
            "score": first["score"],
            **({"feedback": feedback} if feedback else {})}
