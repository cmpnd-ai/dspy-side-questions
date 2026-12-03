"""Cost and latency of one Jev call, before and after optimization.

measure() runs the student and the optimized program on the same examples, one call at a time, with
the LM cache off. Calls alternate between the two programs so that drift in service speed hits both.
Tokens and cost come from the usage Jev reports for each call. Cost is TypeSafe's estimate in USD.
"""

import time

import dspy
import numpy as np


def _questions(program) -> int:
    """Questions answered per call: the decision output fields of the program's one Predict."""
    (_, predict), = program.named_predictors()
    return len(predict.signature.output_fields) + len(getattr(predict, "questions", ()))


def _uncached(program):
    copy = program.deepcopy()
    lm = dspy.LM("typesafe:jev-latest", cache=False)
    for _, predict in copy.named_predictors():
        predict.lm = lm
    return copy, lm


def measure(student, program, examples, n: int = 40) -> dict:
    runs = {name: _uncached(p) for name, p in (("student", student), ("program", program))}
    rows = {name: [] for name in runs}
    examples = list(examples)[: n + 1]
    for i, ex in enumerate(examples):
        order = list(runs) if i % 2 == 0 else list(runs)[::-1]
        for name in order:
            prog, lm = runs[name]
            start = time.perf_counter()
            prog(**ex.inputs())
            seconds = time.perf_counter() - start
            h = lm.history[-1]
            usage = h.get("usage") or {}
            if i > 0:  # the first example warms up the connection
                rows[name].append({"seconds": seconds, "prompt_tokens": usage.get("prompt_tokens") or 0,
                                   "completion_tokens": usage.get("completion_tokens") or 0,
                                   "cost": h.get("cost") or 0.0})
    out = {"calls": len(examples) - 1}
    for name, r in rows.items():
        s = np.array([x["seconds"] for x in r])
        out[name] = {"questions": _questions(runs[name][0]),
                     "median_seconds": round(float(np.median(s)), 3),
                     "p90_seconds": round(float(np.percentile(s, 90)), 3),
                     "prompt_tokens": round(float(np.mean([x["prompt_tokens"] for x in r])), 1),
                     "completion_tokens": round(float(np.mean([x["completion_tokens"] for x in r])), 1),
                     "cost_usd": float(np.mean([x["cost"] for x in r]))}
    st, pg = out["student"], out["program"]
    out["ratio"] = {"questions": pg["questions"] / st["questions"],
                    "median_seconds": round(pg["median_seconds"] / st["median_seconds"], 2),
                    "cost_usd": round(pg["cost_usd"] / st["cost_usd"], 2) if st["cost_usd"] else None}
    return out


def report(cost: dict) -> None:
    for name in ("student", "program"):
        c = cost[name]
        print(f"  jev call, {name:<7}: {c['questions']:>2} questions  median {c['median_seconds']:.3f}s  "
              f"p90 {c['p90_seconds']:.3f}s  tokens {c['prompt_tokens']:.0f} in / {c['completion_tokens']:.0f} out  "
              f"${c['cost_usd'] * 1000:.3f} per 1,000 calls")
    r = cost["ratio"]
    print(f"  program / student: {r['questions']:.0f}x questions, {r['median_seconds']}x time, {r['cost_usd']}x cost")
