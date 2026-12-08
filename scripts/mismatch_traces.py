#!/usr/bin/env python
"""E2 (results/m8_audit_design.md §50): the base student trained on mismatched solutions. Each training problem's
prompt is paired with ANOTHER problem's solution and final-answer line: trace and af_final_answer_only come from
pi(i), pi a random derangement of the training problems (seed 50, the same permutation for every training seed; no
problem keeps its own solution). Everything else in the row (the prompt, the ids) is kept, so dg_train_from_traces.py
trains on it exactly as on the matched solutions.

    python3 -I scripts/mismatch_traces.py --traces outputs/setup2/gsm8k_U_s123_*/teacher/train_standard.json \
        --out outputs/setup2_checks/mismatch_gsm8k_s123.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def derangement(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(i != p for i, p in enumerate(perm)):
            return perm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=50)
    a = ap.parse_args()
    rows = json.load(open(a.traces))
    ids = [r["example_id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate example ids"
    order = sorted(range(len(rows)), key=lambda i: (len(ids[i]), ids[i]))   # train_0, train_1, ... in numeric order
    perm = derangement(len(order), a.seed)
    out = [None] * len(rows)
    for k, i in enumerate(order):
        j = order[perm[k]]
        assert i != j
        out[i] = {**rows[i], "trace": rows[j]["trace"], "af_final_answer_only": rows[j]["af_final_answer_only"],
                  "mismatched_from": rows[j]["example_id"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    rep ={"rows": len(out), "seed": a.seed, "first": {k: out[order[0]][k] for k in ("example_id", "mismatched_from")}}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
