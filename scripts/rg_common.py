"""Second task (results/m8_audit_design.md §34): answer parsing and scoring for the Reasoning Gym tasks, in plain Python
so that both .venv-rg (puzzle building) and .venv-dg (vLLM) can import it.

Rows (from scripts/rg_build.py): {"id", "task": "zebra" | "crypt", "level", "question", "answer", ...}
  zebra: "categories" (labels, e.g. Name, Animal), "values" (per category, as listed in the puzzle), "solution"
         (per house, one value per category)
  crypt: "letters" (sorted), "solution" ({letter: digit})
  prog:  "program", "answer" (the exact printed output), from scripts/prog_make.py (m8 §46)
  dmath: "answer", "solution" (\\boxed{answer}), from scripts/dmath_make.py (m8 §46); scored with the setup's checker,
         which needs clean_sweep (PYTHONPATH=third_party/ext/distillation-game/src) and math_verify (.venv-dg)
"""
from __future__ import annotations

import re

ZEBRA_FORMAT = ("Determine the full arrangement. At the end of your answer, give one line per house, in this format, "
                "with the values spelled exactly as listed above:\n{example}")


def final_part(text: str, reasoning: bool) -> str | None:
    """The answer part of a reply: after a reasoning model's last </think> (None if it never finished thinking)."""
    if reasoning:
        return text.rsplit("</think>", 1)[1] if "</think>" in text else None
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def _norm(s: str) -> str:
    return re.sub(r"[\s*_`\"'.]+", " ", s.lower()).strip()


def parse_zebra(text: str, row: dict, reasoning: bool = False) -> list[list[str]] | None:
    """The grid from the last 'House i: Cat=value, ...' line of each house; None if any house or cell is missing."""
    part = final_part(text, reasoning)
    if part is None:
        return None
    cats = [c.lower() for c in row["categories"]]
    vals = [{_norm(v): v for v in vs} for vs in row["values"]]
    k = len(row["solution"])
    grid: dict[int, list[str | None]] = {}
    for m in re.finditer(r"House\s*#?\s*(\d+)\s*[:\-]\s*(.+)", part):
        h = int(m.group(1))
        if not 1 <= h <= k:
            continue
        cells: list[str | None] = [None] * len(cats)
        for pair in re.split(r"[,;|]", m.group(2)):
            if "=" not in pair and ":" not in pair:
                continue
            key, _, val = re.split(r"([=:])", pair, maxsplit=1)
            key, val = _norm(key), _norm(val)
            for j, c in enumerate(cats):
                if key == c or key.endswith(" " + c) or c in key.split():
                    cells[j] = vals[j].get(val)
        grid[h] = cells   # a later line for the same house replaces an earlier one
    if len(grid) != k or any(c is None for h in grid for c in grid[h]):
        return None
    return [grid[h] for h in range(1, k + 1)]


def parse_crypt(text: str, row: dict, reasoning: bool = False) -> dict[str, int] | None:
    """The last complete letter=digit mapping in the answer part; None if no line maps every letter."""
    part = final_part(text, reasoning)
    if part is None:
        return None
    letters = set(row["letters"])
    best = None
    for line in part.splitlines() + [part.replace("\n", ",")]:
        pairs = re.findall(r"\b([A-Z])\s*=\s*(\d)\b", line)
        if pairs and {p[0] for p in pairs} >= letters:
            best = {p: int(d) for p, d in pairs if p in letters}
    return best


def _norm_out(s: str) -> str:
    return re.sub(r"\s+", "", s).strip("*`'\".")


def parse_prog(text: str, row: dict, reasoning: bool = False) -> str | None:
    """The last 'OUTPUT: ...' line of the answer part (markdown bold and code marks allowed), without spaces."""
    part = final_part(text, reasoning)
    if part is None:
        return None
    found = re.findall(r"OUTPUT\**\s*:\s*(.+)", part, re.IGNORECASE)
    return _norm_out(found[-1]) if found else None


def parse_dmath(text: str, row: dict, reasoning: bool = False) -> dict | None:
    """The setup's checker on the answer part: {"answer": extracted, "correct": bool}; None if nothing is extracted."""
    part = final_part(text, reasoning)
    if part is None:
        return None
    from clean_sweep.eval.correctness import check_trace_correctness
    r = check_trace_correctness(part, row["solution"])
    if r["extracted_answer"] is None and not r["correct"]:
        return None
    return {"answer": r["extracted_answer"], "correct": bool(r["correct"])}


def parse_progstep(text: str, row: dict, reasoning: bool = False) -> str | None:
    """m8 §59: the last 'VALUE: <integer>' line of the answer part."""
    part = final_part(text, reasoning)
    if part is None:
        return None
    found = re.findall(r"VALUE\**\s*:\s*\**\s*(-?\d+)", part, re.IGNORECASE)
    return found[-1] if found else None


def task_of(row: dict) -> str:
    """The parser's task: cryptarithm infill views ("mask m=...", "solve", rg_task_sets.py) are cryptarithms."""
    t = row["task"]
    return "crypt" if t.startswith("mask") or t == "solve" else t


def parse(text: str, row: dict, reasoning: bool = False):
    return {"zebra": parse_zebra, "crypt": parse_crypt, "prog": parse_prog, "dmath": parse_dmath,
            "progstep": parse_progstep}[task_of(row)](text, row, reasoning)


def correct(parsed, row: dict) -> bool:
    if parsed is None:
        return False
    if task_of(row) == "progstep":
        return parsed == str(row["answer"])
    if row["task"] == "prog":
        return parsed == _norm_out(row["answer"])
    if row["task"] == "dmath":
        return parsed["correct"]
    if row["task"] == "zebra":
        return [[_norm(x) for x in h] for h in parsed] == [[_norm(x) for x in h] for h in row["solution"]]
    return parsed == {k: int(v) for k, v in row["solution"].items()}


def cell_accuracy(parsed, row: dict) -> float:
    """Share of cells (zebra) or letters (crypt) right; 0 for an unreadable answer."""
    if parsed is None:
        return 0.0
    if task_of(row) == "progstep":
        return float(parsed == str(row["answer"]))
    if row["task"] == "dmath":
        return float(parsed["correct"])
    if row["task"] == "prog":   # share of the printed values right, position by position
        got, ref = parsed.strip("()").split(","), _norm_out(row["answer"]).strip("()").split(",")
        return sum(a == b for a, b in zip(got, ref)) / len(ref)
    if row["task"] == "zebra":
        pairs = [(_norm(a), _norm(b)) for ph, sh in zip(parsed, row["solution"]) for a, b in zip(ph, sh)]
    else:
        pairs = [(parsed.get(k), int(v)) for k, v in row["solution"].items()]
    return sum(a == b for a, b in pairs) / len(pairs)
