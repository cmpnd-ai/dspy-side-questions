"""Observer protocol for instrumenting a SideQuestions compile."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any


class SideQuestionsObserver:
    """Base class for SideQuestions observers. Override only the hooks you need.

    Lifecycle during ``SideQuestions.compile``:
    - ``on_split(event)`` after splitting data into fit, search, and check sets.
    - ``on_probe(event)`` after each fresh decision-model request, with the raw DSPy prediction.
    - ``on_check_complete(event)`` after selecting each field's final mode on the check set,
      before building the returned program.
    - ``phase(name)`` optional context manager wrapping internal phases:
      ``"metric"``, ``"reflection"``, ``"capture"``, and ``"replay"``.
    """

    def on_split(self, event: dict[str, Any]) -> None:
        pass

    def on_probe(self, event: dict[str, Any]) -> None:
        pass

    def on_check_complete(self, event: dict[str, Any]) -> None:
        pass

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        yield


class _CallbackList:
    """Internal dispatcher for zero or more SideQuestionsObserver instances."""

    def __init__(self, callbacks: Sequence[Any] = ()):
        self._callbacks = list(callbacks)

    def emit(self, method: str, event: dict[str, Any]) -> None:
        for cb in self._callbacks:
            hook = getattr(cb, method, None)
            if callable(hook):
                hook(event)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if not self._callbacks:
            yield
            return
        with ExitStack() as stack:
            for cb in self._callbacks:
                hook = getattr(cb, "phase", None)
                if callable(hook):
                    stack.enter_context(hook(name))
            yield
