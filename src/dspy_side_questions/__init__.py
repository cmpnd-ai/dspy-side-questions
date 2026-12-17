"""SideQuestions: a DSPy optimizer that adds yes/no side questions to decision-model programs."""

from importlib import import_module

from dspy_side_questions.combiner import Combiner as Combiner

__version__ = "0.2.0"

_modules = {
    'SideQuestions': 'optimizer',
    'SideQuestionsPredict': 'program',
    'with_side_questions': 'program',
    'default_proposer_instructions': 'reflection',
    'llm_proposer': 'reflection',
}
__all__ = ['Combiner', *_modules]


def __getattr__(name):
    """Import DSPy only when a caller needs a program or an optimizer."""
    if name not in _modules:
        raise AttributeError(name)
    return getattr(import_module(f'.{_modules[name]}', __name__), name)
