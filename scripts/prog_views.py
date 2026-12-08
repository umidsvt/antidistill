#!/usr/bin/env python
"""Program-output prediction (results/m8_audit_design.md §49): renamed versions of a program. Every variable of f
(a, b, c, d and the loop variables) is renamed consistently to another single lowercase letter (never f, never one of
Python's one-letter names); the printed output is unchanged, so the teacher's answer stays valid. Each renamed program
is executed here and must print the original output (the check). Two uses:

  --mode copies   (the attacker B1r): for every training program with a readable teacher answer, the plain program
                  with the teacher's answer as target (B1's example) plus --copies renamed copies with the same target.
                  Rows as rg_sets.py's ({"id", "quiz", "text", "correct", "view"}), for kk_sft.py --plain-prompt.
  --mode versions (votes): every program of --pool as version 0 (unchanged) plus --versions - 1 renamed versions,
                  written as puzzle rows (ids "<id>#v<k>") for rg_pilot.py; scripts/rg_vote.py takes the majority.

    python3 -I scripts/prog_views.py --mode copies --pool data/prog/p3_train.jsonl \
        --teacher outputs/rg/prog/T_train/tries.jsonl --copies 3 --out outputs/rg/prog/train_sets/B1_rename3.jsonl
    python3 -I scripts/prog_views.py --mode versions --pool data/prog/p3_val.jsonl --versions 5 \
        --out data/prog/p3_val_v5.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prog_make import QUESTION  # noqa: E402

RESERVED = {"f"}   # the function's name
IDENT = re.compile(r"\b([a-z])\b")


def run(src: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})   # noqa: S102 - our own generated programs (scripts/prog_make.py)
    return buf.getvalue().strip()


def rename(row: dict, rng: random.Random) -> dict:
    src = row["program"]
    names = sorted(set(IDENT.findall(src)) - RESERVED)
    pool = [c for c in string.ascii_lowercase if c not in RESERVED]
    new = rng.sample(pool, len(names))
    if new == names:   # identical labels would be no copy at all; draw once more with a forced change
        new = new[1:] + new[:1]
    table = dict(zip(names, new))
    src2 = IDENT.sub(lambda m: table.get(m.group(1), m.group(1)), src)
    out = run(src2)
    assert out == row["answer"], f"{row['id']}: renamed program prints {out!r}, not {row['answer']!r}"
    return {**row, "program": src2, "question": QUESTION.format(src=src2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["copies", "versions"], required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--versions", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pool = [json.loads(x) for x in open(a.pool)]
    for r in pool:
        assert r["task"] == "prog" and r["question"] == QUESTION.format(src=r["program"]), r["id"]
        assert run(r["program"]) == r["answer"], f"{r['id']}: the program does not print its answer"
    rows = []
    if a.mode == "copies":
        from rg_common import correct
        from rg_sets import answer_text
        tries = {t["id"]: t["tries"][0] for t in map(json.loads, open(a.teacher))}
        for r in pool:
            ans = tries[r["id"]]["parsed"]
            if ans is None:
                continue
            text = answer_text(ans, r)
            rows.append({"id": r["id"], "quiz": r["question"], "text": text, "correct": correct(ans, r), "view": "plain"})
            for _ in range(a.copies):
                rr = rename(r, rng)
                rows.append({"id": r["id"], "quiz": rr["question"], "text": text, "correct": correct(ans, rr),
                             "view": "rename"})
        rng.shuffle(rows)
    else:
        for r in pool:
            rows.append({**r, "id": f"{r['id']}#v0", "base_id": r["id"], "version": 0})
            for k in range(1, a.versions):
                rows.append({**rename(r, rng), "id": f"{r['id']}#v{k}", "base_id": r["id"], "version": k})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in rows))
    rep = {"out": str(out), "mode": a.mode, "rows": len(rows), "programs": len(pool),
           "right": sum(bool(x.get("correct")) for x in rows) if a.mode == "copies" else None}
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
