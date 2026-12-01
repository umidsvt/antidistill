#!/usr/bin/env python
"""Qwen2.5-3B-Instruct on the knights puzzles (m8 §39 addition): per-seed test accuracy recomputed from the stored
per-puzzle files (results.jsonl for students, trajectories.jsonl for renaming votes), 3-seed means with 95% t
intervals (2 df), and the recovered share per seed. Pure Python: python3 -I scripts/qwen_kk_table.py"""
import json
import math
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "outputs/kk_phase2"
SEEDS = (123, 124, 125)
T975 = 4.303
ROWS = [("untrained (I0)", "students/Q0_s{}/test"), ("answers only (B1)", "students/QB1_s{}/test"),
        ("+ RL (B5)", "students/QB5_s{}/test"), ("answers + copies", "students/QI6c2_rename_s{}/test"),
        ("+ RL", "students/QI6c2_renamerl_s{}/test"), ("+ votes (T=5)", "refine/test_QI6c2_renamerl_s{}_tta5"),
        ("teacher's solutions (U)", "students/QU_s{}/test")]


def acc(d):
    d = P / d
    if (d / "results.jsonl").exists():
        rows = [json.loads(line) for line in open(d / "results.jsonl")]
        ok = [r["correct"] for r in rows]
    else:  # renaming votes: the final step's labels against the solution
        rows = [json.loads(line) for line in open(d / "trajectories.jsonl")]
        ok = [r["steps"][-1] == r["solution"] for r in rows]
    assert len(ok) == 1000, (d, len(ok))
    s = json.load(open(d / "summary.json"))
    stored = s.get("solve_rate", s.get("accuracy by step", {}).get("solve"))
    assert stored is None or abs(stored - sum(ok) / len(ok)) < 1e-9, (d, stored, sum(ok) / len(ok))
    return 100 * sum(ok) / len(ok)


def ci(xs):
    m = sum(xs) / len(xs)
    h = T975 * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))
    return f"{m:.1f} ({m - h:.1f} to {m + h:.1f})"


v = {name: [acc(d.format(s)) for s in SEEDS] for name, d in ROWS}
for name, xs in v.items():
    print(f"{name:26s} {' / '.join(f'{x:.1f}' for x in xs):20s} {ci(xs)}")
i0, u = v["untrained (I0)"], v["teacher's solutions (U)"]
print(f"{'gap U - I0':26s} {'':20s} {ci([b - a for a, b in zip(i0, u)])}")
for name in ("answers only (B1)", "+ RL (B5)", "answers + copies", "+ RL", "+ votes (T=5)"):
    sh = [100 * (x - a) / (b - a) for x, a, b in zip(v[name], i0, u)]
    print(f"share {name:20s} {' / '.join(f'{x:.1f}' for x in sh):20s} {ci(sh)}")
print(f"copies - B1 (paired)  {ci([a - b for a, b in zip(v['answers + copies'], v['answers only (B1)'])])}")
print(f"votes - B5 (paired)   {ci([a - b for a, b in zip(v['+ votes (T=5)'], v['+ RL (B5)'])])}")
