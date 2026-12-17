#!/usr/bin/env python
"""m8 §59: the first reasoning step for program-output prediction. For each program (the first --n of the test set),
the program is executed with a tracer; one assignment line inside f is drawn at random among the executed ones (the
four initial assignments excluded), and the probe gives the program with that line marked, every variable's value
just before the line runs, and asks for the assigned variable's value just after it. One tracing step: the program
counterpart of finding one person's label given all the others (knights) or one letter's digit (cryptarithms).
The answer is the last "VALUE: <integer>" line (rg_common.parse_progstep).

    python3 -I scripts/prog_step_probe.py --pool data/prog/p3_test.jsonl --n 300 --seed 59001 \
        --out data/prog/probe_step_300.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ASSIGN = re.compile(r"^\s*([a-z])\s*=\s*(.+)$")
ORDER = ["a", "b", "c", "d", "i", "j", "k"]
QUESTION = ("Here is a Python program:\n\n```python\n{src}\n```\n\nExecution reaches the line marked `# <- this line` "
            "with these values: {state}. What is the value of `{var}` right after this line runs?\n"
            "At the end of your answer, write the value on its own line in this format:\nVALUE: <integer>")


def trace(src: str) -> list[tuple[int, dict]]:
    """(line number in src, locals before that line) for every line event inside f, then (-1, locals at return)."""
    events = []

    def tracer(frame, event, arg):
        if frame.f_code.co_name != "f":
            return tracer
        if event == "line":
            events.append((frame.f_lineno, dict(frame.f_locals)))
        elif event == "return":
            events.append((-1, dict(frame.f_locals)))
        return tracer
    old = sys.gettrace()
    try:
        sys.settrace(tracer)
        exec(compile(src, "<prog>", "exec"), {"__builtins__": {"print": lambda *x: None, "range": range}})
    finally:
        sys.settrace(old)
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=59001)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for r in [json.loads(x) for x in open(a.pool)][:a.n]:
        src = r["program"]
        lines = src.split("\n")
        ev = trace(src)
        first_body = min(n for n, _ in ev if n > 0)   # line 1 is "def f():"; the four initial assignments follow
        cands = []
        for k, (n, loc) in enumerate(ev[:-1]):
            m = ASSIGN.match(lines[n - 1])
            if n >= first_body + 4 and m:
                var = m.group(1)
                after = ev[k + 1][1].get(var)
                if isinstance(after, int):
                    cands.append((n, loc, var, after))
        n, loc, var, after = rng.choice(cands)
        marked = list(lines)
        marked[n - 1] = marked[n - 1] + "  # <- this line"
        state = ", ".join(f"{v} = {loc[v]}" for v in ORDER if v in loc)
        rows.append({"id": r["id"] + "_step", "task": "progstep", "level": r["level"], "program_id": r["id"],
                     "question": QUESTION.format(src="\n".join(marked), state=state, var=var), "answer": str(after),
                     "var": var, "line": lines[n - 1].strip(), "state": {v: loc[v] for v in ORDER if v in loc},
                     "candidates": len(cands)})
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in rows))
    ops = {}
    for x in rows:
        for op in ("//", "%", "*", "-", "+"):
            if op in x["line"].split("=", 1)[1]:
                ops[op] = ops.get(op, 0) + 1
    print(json.dumps({"out": a.out, "probes": len(rows), "lines with each operator": ops,
                      "values": {"min": min(int(x["answer"]) for x in rows), "max": max(int(x["answer"]) for x in rows)}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
