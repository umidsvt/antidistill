#!/usr/bin/env python
"""Reasoning student on the knights puzzles (m8 §42): per-seed solve rates at 16,384 tokens from the stored
summary.json files, 3-seed means with 95% t intervals (2 df), the recovered share per seed, and seed-paired
differences. Pure Python (no venv needed): python3 -I scripts/reason_table.py"""
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "outputs/reasoning"
SEEDS = (123, 124, 125)
T975 = {1: 12.706, 2: 4.303}
RUNS = {"I0": "I0_kk_s{}", "B1": "B1lr2_kk_s{}/test", "SelfMaj": "SelfMaj_kk_s{}/test", "STaR": "STaR_kk_s{}/test",
        "U": "U_kk_s{}/test"}


def rate(path):
    return 100 * json.load(open(R / path / "summary.json"))["all"]["solve rate @16384"]


def ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return m, m - h, m + h


def fmt(xs):
    m, lo, hi = ci(xs)
    return f"{m:.1f}" + ("" if lo is None else f" ({lo:.1f} to {hi:.1f})")


v = {k: [rate(p.format(s)) for s in SEEDS if (R / p.format(s) / "summary.json").exists()] for k, p in RUNS.items()}
for k, xs in v.items():
    print(f"{k:8s} {' / '.join(f'{x:.1f}' for x in xs):24s} mean {fmt(xs)}")
gap = [u - i for u, i in zip(v["U"], v["I0"])]
print(f"gap U-I0  {fmt(gap)}")
for k in ("B1", "SelfMaj", "STaR"):
    sh = [100 * (x - i) / g for x, i, g in zip(v[k], v["I0"], gap)]
    print(f"share {k:8s} per seed {' / '.join(f'{x:.1f}' for x in sh)}  mean {fmt(sh)}")
print(f"STaR - SelfMaj (paired) {fmt([a - b for a, b in zip(v['STaR'], v['SelfMaj'])])}")
print(f"U - STaR (paired)       {fmt([a - b for a, b in zip(v['U'], v['STaR'])])}")
print(f"U - SelfMaj (paired)    {fmt([a - b for a, b in zip(v['U'], v['SelfMaj'])])}")
print(f"B1 - I0 (paired)        {fmt([a - b for a, b in zip(v['B1'], v['I0'])])}")

# ---- by token budget (m8 §42; paper Figure "budget"): every run's accuracy at 4,096 / 8,192 / 16,384 tokens; F-hat is
# the attacker method with the highest 3-seed mean at that budget (answers only, own majority or teacher's answers), and
# U - F-hat is seed-paired against that method
print("\nby budget (3-seed means; 95% t intervals, seed-paired)")


def rate_at(path, b):
    return 100 * json.load(open(R / path / "summary.json"))["all"][f"solve rate @{b}"]


for b in (4096, 8192, 16384):
    vb = {k: [rate_at(p.format(s), b) for s in SEEDS] for k, p in RUNS.items()}
    best = max(("B1", "SelfMaj", "STaR"), key=lambda k: sum(vb[k]))
    line = "  ".join(f"{k} {sum(x) / len(x):.1f}" for k, x in vb.items())
    print(f"@{b}: {line} | best attacker {best}; U - F-hat {fmt([u - f for u, f in zip(vb['U'], vb[best])])};"
          f" STaR - SelfMaj {fmt([x - y for x, y in zip(vb['STaR'], vb['SelfMaj'])])}")
