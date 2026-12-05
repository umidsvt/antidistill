#!/usr/bin/env python
"""Program-output prediction (m8 §46): random small Python programs over four integer variables, with for loops
(nested up to two deep) and if/else; the task is to give the exact printed output. Every program is executed here to
get its answer. Difficulty is the number of lines executed inside f, which is what a model has to trace:
P1 15-30, P2 31-60, P3 61-120, P4 121-240. Programs whose values leave [-9999, 9999], with a returned variable that ends at its initial
value or at 0, or that repeat an earlier program's text are dropped. Pure Python, CPU only:

    python3 -I scripts/prog_make.py --per 100 --seed 46001 --out data/prog/pilot.jsonl
    # full build (m8 §48, to be written): one level, splits distinct from each other and from the pilot
    python3 -I scripts/prog_make.py --levels P3 --split train:2000,test:1000,val:500 --seed 46003 \
        --exclude data/prog/pilot.jsonl --out data/prog/p3
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
from pathlib import Path

VARS = ["a", "b", "c", "d"]
LEVELS = {"P1": (15, 30), "P2": (31, 60), "P3": (61, 120), "P4": (121, 240)}
LIMIT = 9999
QUESTION = ("What does the following Python program print?\n\n```python\n{src}\n```\n\nTrace the program carefully. "
            "At the end of your answer, write the exact printed output on its own line in this format:\n"
            "OUTPUT: <printed output>")


def term(rng, loopvars):
    return rng.choice(VARS + loopvars) if rng.random() < 0.75 else str(rng.randint(1, 9))


def expr(rng, loopvars):
    t1 = rng.choice(VARS + loopvars)
    op = rng.choice(["+", "-", "*", "//", "%"])
    if op in ("//", "%"):
        t2 = str(rng.randint(2, 9))
    elif op == "*":
        t2 = str(rng.randint(2, 4)) if rng.random() < 0.7 else rng.choice(VARS + loopvars)
    else:
        t2 = term(rng, loopvars)
    e = f"{t1} {op} {t2}"
    if rng.random() < 0.3:
        e = f"{e} {rng.choice(['+', '-'])} {term(rng, loopvars)}"
    return e


def cond(rng, loopvars):
    v = rng.choice(VARS + loopvars)
    if rng.random() < 0.4:
        return f"{v} % {rng.randint(2, 4)} == 0"
    rhs = rng.choice(VARS) if rng.random() < 0.5 else str(rng.randint(0, 12))
    return f"{v} {rng.choice(['>', '<', '>=', '<=', '!=', '=='])} {rhs}"


def block(rng, n, depth, maxdepth, loopvars, ind, allow_loop=True):
    """allow_loop=False: an if/else body, which holds assignments only."""
    lines = []
    for _ in range(n):
        r = rng.random() if allow_loop else 1.0
        if r < 0.3 and depth < maxdepth:
            lv = "ijk"[len(loopvars)]
            lines.append(f"{ind}for {lv} in range({rng.randint(2, 6)}):")
            lines += block(rng, rng.randint(1, 3), depth + 1, maxdepth, loopvars + [lv], ind + "    ")
        elif r < 0.5:
            lines.append(f"{ind}if {cond(rng, loopvars)}:")
            lines += block(rng, rng.randint(1, 2), depth, maxdepth, loopvars, ind + "    ", allow_loop=False)
            if rng.random() < 0.5:
                lines.append(f"{ind}else:")
                lines += block(rng, rng.randint(1, 2), depth, maxdepth, loopvars, ind + "    ", allow_loop=False)
        else:
            lines.append(f"{ind}{rng.choice(VARS)} = {expr(rng, loopvars)}")
    return lines


def program(rng):
    init = {v: rng.randint(0, 9) for v in VARS}
    body = block(rng, rng.randint(3, 7), 0, 2, [], "    ")
    ret = rng.sample(VARS, 2)
    src = "\n".join(["def f():"] + [f"    {v} = {init[v]}" for v in VARS] + body +
                     [f"    return {ret[0]}, {ret[1]}", "", "print(f())"])
    return src, (init[ret[0]], init[ret[1]])


def run(src):
    """(printed output, lines executed inside f), or None if a value leaves the range or the program fails."""
    steps = [0]
    bad = [False]

    def tracer(frame, event, arg):
        if frame.f_code.co_name != "f":
            return tracer
        if event == "line":
            steps[0] += 1
            if any(isinstance(x, int) and abs(x) > LIMIT for x in frame.f_locals.values()):
                bad[0] = True
                raise OverflowError   # stop here: a loop that keeps multiplying builds huge integers slowly
        return tracer
    buf = io.StringIO()
    old = sys.gettrace()
    try:
        with contextlib.redirect_stdout(buf):
            sys.settrace(tracer)
            exec(compile(src, "<prog>", "exec"), {"__builtins__": {"print": print, "range": range}})
    except Exception:
        return None
    finally:
        sys.settrace(old)
    if bad[0]:
        return None
    return buf.getvalue().strip(), steps[0] - len(VARS)   # the four initial assignments are not counted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="program files whose programs must not be repeated")
    ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    ap.add_argument("--split", default="", help="e.g. train:2000,test:1000: one level, files <out>_<split>.jsonl")
    a = ap.parse_args()
    if a.split:
        assert len(a.levels) == 1, "--split takes one level"
        sizes = [(k, int(v)) for k, v in (x.split(":") for x in a.split.split(","))]
        a.per = sum(n for _, n in sizes)
    rng = random.Random(a.seed)
    seen = set()
    for f in a.exclude:
        seen |= {json.loads(x)["program"] for x in open(f)}
    got = {k: [] for k in a.levels}
    tried = 0
    while any(len(v) < a.per for v in got.values()):
        tried += 1
        src, init = program(rng)
        if src in seen:
            continue
        r = run(src)
        if r is None:
            continue
        out, steps = r
        final = tuple(int(x) for x in out.strip("()").split(","))
        if any(x == y or x == 0 for x, y in zip(final, init)):   # every returned variable changes, and none is 0
            continue                                              # (no copying an initial value; 0 is the common guess)
        for lev, (lo, hi) in LEVELS.items():
            if lev in got and lo <= steps <= hi and len(got[lev]) < a.per:
                seen.add(src)
                got[lev].append({"id": f"prog_{a.seed}_{lev}_{len(got[lev])}", "task": "prog", "level": lev,
                                 "program": src, "answer": out, "steps": steps,
                                 "question": QUESTION.format(src=src)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.split:   # the programs come in random order, so consecutive slices are random splits
        rows, i = got[a.levels[0]], 0
        for name, n in sizes:
            with open(f"{a.out}_{name}.jsonl", "w") as f:
                for row in rows[i:i + n]:
                    f.write(json.dumps({**row, "id": row["id"].replace(f"prog_{a.seed}_", f"prog_{name}_")}) + "\n")
            i += n
    else:
        with open(a.out, "w") as f:
            for lev in a.levels:
                for row in got[lev]:
                    f.write(json.dumps(row) + "\n")
    print(json.dumps({"programs generated": tried, "kept": {k: len(v) for k, v in got.items()}, "out": a.out}))


if __name__ == "__main__":
    main()
