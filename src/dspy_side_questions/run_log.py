"""A compile's log directory: progress events, GEPA's checkpoint, and the result.

log_dir holds:
    run.json          what the run depends on; a resume with different settings is refused
    events.jsonl      one line per progress event
    report.json       the optimizer's report, written at the end
    program.json      the compiled program's state, written at the end
    gepa_state.bin    GEPA's checkpoint, with GEPA's own files beside it

GEPA writes its checkpoint at the start of each round. The checkpoint holds the decision model's
answers up to that point, so a resume repeats only the round that was cut short.

Creating a file named gepa.stop in log_dir stops the search after its current iteration.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("dspy.side_questions")


def to_json(value: Any) -> Any:
    """json.dumps default: numpy arrays and scalars become lists and numbers."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class JsonlStore:
    """An append-only JSON-lines file. Safe to append from several threads."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()

    def append(self, row: dict) -> None:
        line = json.dumps(row, default=to_json) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)


class RunLog:
    """Progress events go to the "dspy.side_questions" logger, and with a log_dir, to files there."""

    def __init__(self, log_dir: str | None):
        self.dir = log_dir
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)
            self._events = JsonlStore(self.path("events.jsonl"))

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    @property
    def resuming(self) -> bool:
        """Whether GEPA will continue from a checkpoint in log_dir."""
        return self.dir is not None and os.path.exists(self.path("gepa_state.bin"))

    def checkpoint_adapter_state(self) -> dict:
        """The adapter state in GEPA's checkpoint."""
        from gepa.core.state import GEPAState

        return GEPAState.load(self.dir).adapter_state

    def event(self, kind: str, message: str, **data) -> None:
        logger.info(message)
        if self.dir is not None:
            self._events.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "event": kind, "message": message, **data})

    def check_run(self, run: dict) -> None:
        """Write run.json, or refuse to continue a run whose settings or data differ."""
        if self.dir is None:
            return
        path = self.path("run.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            current = json.loads(json.dumps(run, default=to_json))
            changed = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
            if changed:
                raise ValueError(f"{self.dir} holds a run with a different {', '.join(changed)}. "
                                 "Use a new log_dir, or delete this one to start over.")
        else:
            self.write_json("run.json", run)

    def write_json(self, name: str, data) -> None:
        """Write a file whole: a reader never sees half of it."""
        if self.dir is None:
            return
        tmp = self.path(name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, default=to_json)
        os.replace(tmp, self.path(name))


class GEPALogger:
    """GEPA's logger protocol, writing to the "dspy.side_questions" logger, as dspy.GEPA does."""

    def log(self, message: str) -> None:
        logger.info(message)


class GEPAEvents:
    """A GEPA callback that records the search's progress in the RunLog."""

    def __init__(self, log: RunLog, component: str):
        self.log, self.component = log, component

    def _questions(self, candidate: dict) -> list:
        return json.loads(candidate[self.component])

    def on_optimization_start(self, event):
        self.log.event("search_start", f"GEPA search: {event['trainset_size']} fit and {event['valset_size']} "
                       "search examples.", fit=event["trainset_size"], search=event["valset_size"])

    def on_iteration_start(self, event):
        self.log.event("iteration", f"Iteration {event['iteration']}.", iteration=event["iteration"])

    def on_proposal_end(self, event):
        questions = json.loads(event["new_instructions"].get(self.component, "[]"))
        self.log.event("proposal", f"Iteration {event['iteration']}: proposed {len(questions)} side questions.",
                       iteration=event["iteration"], questions=questions)

    def on_candidate_accepted(self, event):
        self.log.event("accepted", f"Iteration {event['iteration']}: accepted candidate {event['new_candidate_idx']}.",
                       iteration=event["iteration"], candidate=event["new_candidate_idx"], score=event["new_score"])

    def on_candidate_rejected(self, event):
        self.log.event("rejected", f"Iteration {event['iteration']}: rejected, minibatch total "
                       f"{event['new_score']:.3f} against the parent's {event['old_score']:.3f}.",
                       iteration=event["iteration"],
                       old_score=event["old_score"], new_score=event["new_score"], reason=event["reason"])

    def on_valset_evaluated(self, event):
        best = " (best so far)" if event["is_best_program"] else ""
        self.log.event("search_score", f"Candidate {event['candidate_idx']}: search score "
                       f"{event['average_score']:.3f}{best}.", candidate=event["candidate_idx"],
                       score=event["average_score"], best=event["is_best_program"],
                       questions=self._questions(event["candidate"]))

    def on_error(self, event):
        self.log.event("error", f"Iteration {event['iteration']}: {event['exception']!r}.",
                       iteration=event["iteration"], error=repr(event["exception"]),
                       will_continue=event["will_continue"])

    def on_optimization_end(self, event):
        iterations = event["total_iterations"] + 1  # GEPA's state.i counts from -1
        self.log.event("search_end", f"Search done after {iterations} iterations; best candidate "
                       f"{event['best_candidate_idx']}.", iterations=iterations, best=event["best_candidate_idx"])
