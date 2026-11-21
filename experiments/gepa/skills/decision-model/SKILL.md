---
name: decision-model
description: How to write dspy.Flex source whose predictors run on a decision model that answers typed questions with probabilities.
---

# Writing Flex source for a decision model

A decision model answers questions. It reads the signature's docstring as the task description, reads the input fields, and returns a probability distribution for each output field. It never writes text.

## Question types

| Type | Declares | The answer holds |
| --- | --- | --- |
| `Noul[(True, "yes means"), (False, "no means")]` | a yes/no question | `.probability` (of yes), `.value` (a bool at 0.5), `.confidence` |
| `Choice[("a", "what a means"), ("b", "what b means")]` | one of a fixed set | `.probabilities` (option to probability), `.value` (the likeliest option), `.confidence` |
| `Score["lowest level", "middle level", "highest level"]` | ordered levels, lowest first | `.value` (the expected level, a float from 0), `.probabilities` (level index to probability), `.level` |

A bare `Noul` with no descriptions also works. Option values in a `Choice` are strings, integers or booleans. Descriptions are plain strings.

## Rules the model enforces

- Each output field needs `desc=`. The desc is the question.
- Signatures are classes. A string signature such as `"text -> flag: Noul"` cannot carry a desc, so the model rejects it.
- Output fields must be `Noul`, `Choice` or `Score`. A `str`, `int` or `list` output fails.
- One predictor is one call. Its questions are answered independently.

## Writing good questions

- Ask about one cue at a time: "Does the review name a specific room number or staff member?" works better than "Is the review detailed and believable?"
- Write the question so a careful reader could answer it from the input alone.
- Describe what each option or level looks like in the input. Short concrete descriptions beat labels.
- Phrase a yes/no question so that yes means the cue is present.
- Order `Score` levels from lowest to highest, and make each level describe a situation on its own.

## Combining answers

The answers are probabilities, so Python can combine them:

- Average or weigh a `Choice`'s probabilities with evidence from `Noul` questions.
- Use a cue as a tiebreaker only when the main question is uncertain, for example when its top probability is below 0.6.
- Turn a `Score`'s expected level into a decision with a threshold.

Normalize probabilities before returning a `Choice`, and return the declared type.

## Example

The submodule's signature asks for `label: Choice[("truthful", ...), ("deceptive", ...)]`.

```python
class ReviewQuestions(dspy.Signature):
    """Judge whether a hotel review describes a real stay."""

    review: str = dspy.InputField()
    label: Choice[("truthful", "Written by a guest about a real stay"), ("deceptive", "Invented by someone who did not stay")] = dspy.OutputField(
        desc="Is this hotel review truthful or deceptive?"
    )
    specific: Noul[(True, "Names concrete details of the stay"), (False, "Stays general")] = dspy.OutputField(
        desc="Does the review name concrete details of the stay, such as a room, a meal or a staff member?"
    )


class ReviewJudge(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict(ReviewQuestions)

    def forward(self, review):
        answers = self.ask(review=review)
        p = dict(answers.label.probabilities)
        # Concrete detail is evidence of a real stay; it only matters when the main answer is unsure.
        if max(p.values()) < 0.6 and answers.specific.probability > 0.8:
            p["truthful"] += 0.1
        total = sum(p.values())
        p = {k: v / total for k, v in p.items()}
        best = max(p, key=p.get)
        return dspy.Prediction(label=type(answers.label)(value=best, confidence=p[best], probabilities=p))
```
