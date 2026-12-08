#!/usr/bin/env python
"""The reasoning student (Ministral-3-3B-Reasoning-2512) on GSM8K and MATH (m8 §43 addition): untrained (I0) and
trained on the 32B teacher's finished solutions (U), solve rates at 4,096 / 8,192 / 16,384 tokens from the stored
summary_scored.json files, per seed, 3-seed means, and the seed-paired gap U - I0 with a 95% t interval.
Seeds not yet scored are left out and named. Pure Python: python3 -I scripts/reason_dg_table.py
Writes results/reason_dg_table.json."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "outputs/reasoning"
SEEDS = (123, 124, 125)
BUDGETS = (4096, 8192, 16384)
T975 = {1: 12.706, 2: 4.303}
PATHS = {"I0": "I0_{t}_s{s}/summary_scored.json", "U": "U_{t}_s{s}/test/summary_scored.json"}


def load(task, run, seed):
    p = R / PATHS[run].format(t=task, s=seed)
    return json.load(open(p))["all"] if p.exists() else None


def ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return [round(m, 2), None, None]
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


out = {}
for task in ("gsm8k", "math"):
    rows = {run: {s: load(task, run, s) for s in SEEDS} for run in PATHS}
    t = {"missing": [f"{run} s{s}" for run in PATHS for s in SEEDS if rows[run][s] is None]}
    for b in BUDGETS:
        k = f"solve rate @{b}"
        per = {run: {s: round(100 * rows[run][s][k], 2) for s in SEEDS if rows[run][s]} for run in PATHS}
        paired = [s for s in SEEDS if rows["I0"][s] and rows["U"][s]]
        t[str(b)] = {"per seed": per, **{f"{run} mean": ci(list(per[run].values())) for run in PATHS if per[run]},
                     "paired seeds": paired,
                     "U - I0 (seed-paired, 95% t)": ci([per["U"][s] - per["I0"][s] for s in paired]) if paired else None}
    t["mean tokens"] = {run: {s: rows[run][s]["mean tokens"] for s in SEEDS if rows[run][s]} for run in PATHS}
    t["readable"] = {run: {s: rows[run][s]["readable"] for s in SEEDS if rows[run][s]} for run in PATHS}
    out[task] = t
    print(f"== {task} (missing: {', '.join(t['missing']) or 'none'})")
    for b in BUDGETS:
        x = t[str(b)]
        print(f"  @{b}: I0 {x['per seed']['I0']}  U {x['per seed']['U']}  gap {x['U - I0 (seed-paired, 95% t)']}")
(ROOT / "results/reason_dg_table.json").write_text(json.dumps(out, indent=1))
