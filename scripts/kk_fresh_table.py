#!/usr/bin/env python
"""Read-out of the fresh knights test set (results/m8_audit_design.md §45), written before the scoring: per student the
seeds, mean and 95% t interval (2 df) on the fresh set, the old test set's mean, and the shift; the recovered share of
the paper's strongest attacker (copies + RL + 5 votes, not re-chosen here). Everything from the per-puzzle files.
    python3 -I scripts/kk_fresh_table.py"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_seed_tables import COLUMNS, SEEDS, from_results, from_votes  # noqa: E402

I0, B1, VOTES, U = "untrained", "answers only (B1)", "+ votes", "teacher's solutions (U)"
FRESH = {I0: "I0", B1: "B1", "+ RL (B5)": "B5", "answers + copies": "COP", "+ RL": "COPRL", VOTES: "VOTES", U: "U"}


def ci(xs):
    m = sum(xs) / len(xs)
    h = 4.303 * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))
    return m, m - h, m + h


def fmt(xs):
    return "{:.1f} ({:.1f} to {:.1f})".format(*ci(xs))


def pct(d):
    assert len(d) == 1000, len(d)
    return 100 * sum(d.values()) / 1000


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def share(v):
    return [100 * (a - i) / (u - i) for a, i, u in zip(v[VOTES], v[I0], v[U])]


def main() -> None:
    out = {}
    for model, tag in (("Llama", "l"), ("Qwen", "q")):
        old = {name: [pct(f(s)) for s in SEEDS] for name, f in COLUMNS[f"Knights, {model}"]}
        new = {}
        for name, code in FRESH.items():
            read = from_votes if code == "VOTES" else from_results
            new[name] = [pct(read(f"kk_fresh/{tag}_{code}_s{s}")) for s in SEEDS]
        print(f"\nKnights, {model}: student | fresh seeds | fresh mean (95% CI) | old mean | shift (seed-paired)")
        for name in FRESH:
            seeds = " / ".join(f"{x:.1f}" for x in new[name])
            print(f"  {name:26s} {seeds:20s} {fmt(new[name]):24s} {ci(old[name])[0]:5.1f}   {fmt(minus(new[name], old[name]))}")
        print(f"  recovered share of the attacker: fresh {fmt(share(new))}; old {fmt(share(old))}")
        print(f"  U - attacker:  fresh {fmt(minus(new[U], new[VOTES]))}; old {fmt(minus(old[U], old[VOTES]))}")
        print(f"  attacker - B1: fresh {fmt(minus(new[VOTES], new[B1]))}; old {fmt(minus(old[VOTES], old[B1]))}")
        out[model] = {"fresh": new, "old": old, "share fresh": share(new), "share old": share(old)}
    (Path(__file__).resolve().parent.parent / "results/kk_fresh_table.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
