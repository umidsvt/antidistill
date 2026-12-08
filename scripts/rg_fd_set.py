#!/usr/bin/env python
"""Cheap E1 (results/m8_audit_design.md §51): an open model's solutions filtered by the teacher's answers, for a
Reasoning Gym task. From the writer's existing one-try solutions (rg_sets.py's U set of the writer, e.g.
outputs/rg/crypt/train_sets_WD/U.jsonl, and its tries files for the parsed answers), keep each training puzzle whose
writer answer equals the teacher's parsed answer (T_train/tries.jsonl). Puzzles without a readable teacher answer, and
puzzles where the writer's answer is unreadable or differs, are reported, not trained on (F_D's definition, §9.3).

    python3 -I scripts/rg_fd_set.py --writer-set outputs/rg/crypt/train_sets_WD/U.jsonl \
        --writer-tries outputs/rg/crypt/WD_train_a/tries.jsonl outputs/rg/crypt/WD_train_b/tries.jsonl \
        --teacher outputs/rg/crypt/T_train/tries.jsonl --out outputs/rg/crypt/train_sets_WD/F_D1.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_tries(paths: list[str]) -> dict:
    out = {}
    for p in paths:
        for t in map(json.loads, open(p)):
            out[t["id"]] = t["tries"][0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer-set", required=True)
    ap.add_argument("--writer-tries", nargs="+", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {r["id"]: r for r in map(json.loads, open(a.writer_set))}
    W, T = first_tries(a.writer_tries), first_tries([a.teacher])
    assert set(rows) == set(W) == set(T), "the writer's set, its tries and the teacher's tries cover different puzzles"
    kept, no_teacher, writer_unreadable, disagree = [], 0, 0, 0
    for i, r in rows.items():
        t, w = T[i]["parsed"], W[i]["parsed"]
        if t is None:
            no_teacher += 1
        elif w is None:
            writer_unreadable += 1
        elif w != t:
            disagree += 1
        else:
            kept.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in kept))
    rep = {"pool": len(rows), "kept": len(kept), "kept right (reference)": sum(bool(x["correct"]) for x in kept),
           "not trained: no readable teacher answer": no_teacher, "not trained: writer unreadable": writer_unreadable,
           "not trained: writer disagrees with the teacher": disagree}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
