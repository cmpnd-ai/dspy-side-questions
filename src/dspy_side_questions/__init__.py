"""SideQuestions: a DSPy optimizer that adds yes/no side questions to decision-model programs."""

from dspy_side_questions.callbacks import SideQuestionsObserver
from dspy_side_questions.combiner import Combiner
from dspy_side_questions.optimizer import SideQuestions
from dspy_side_questions.program import SideQuestionsPredict, with_side_questions
from dspy_side_questions.reflection import default_proposer_instructions, llm_proposer

__version__ = "0.3.0"

__all__ = [
    "Combiner",
    "SideQuestions",
    "SideQuestionsObserver",
    "SideQuestionsPredict",
    "default_proposer_instructions",
    "llm_proposer",
    "with_side_questions",
]
