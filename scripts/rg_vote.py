#!/usr/bin/env python
"""Votes over renamed versions (results/m8_audit_design.md §49): from rg_pilot.py's tries on a versions file
(scripts/prog_views.py --mode versions; ids "<id>#v<k>", version 0 unchanged), the majority printed output over the
first T versions of each program, for T in --ts. Unreadable versions do not vote; ties go to the answer of the earliest
version among the tied ones; a program with no readable version counts as wrong. Writes summary.json:
{"T": {"solve_rate", "programs"}}.

    python3 -I scripts/rg_vote.py --pool data/prog/p3_val.jsonl --tries outputs/rg/prog/votes/val_X/tries.jsonl \
        --ts 1,3,5 --out outputs/rg/prog/votes/val_X/summary_votes.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rg_common import correct  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="the plain programs (reference answers)")
    ap.add_argument("--tries", required=True)
    ap.add_argument("--ts", default="1,3,5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = {r["id"]: r for r in map(json.loads, open(a.pool))}
    by = {}
    for t in map(json.loads, open(a.tries)):
        base, v = t["id"].rsplit("#v", 1)
        by.setdefault(base, {})[int(v)] = t["tries"][0]["parsed"]
    assert set(by) == set(pool), "the tries do not cover the pool"
    res = {}
    for T in map(int, a.ts.split(",")):
        right = 0
        for i, r in pool.items():
            assert all(k in by[i] for k in range(T)), f"{i}: fewer than {T} versions"
            votes = [by[i][k] for k in range(T) if by[i][k] is not None]
            if not votes:
                continue
            counts = Counter(votes)
            top = max(counts.values())
            pick = next(x for x in votes if counts[x] == top)   # earliest version among the tied answers
            right += correct(pick, r)
        res[str(T)] = {"solve_rate": round(right / len(pool), 4), "programs": len(pool)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
