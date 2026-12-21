#!/usr/bin/env python
"""m8 §63 rules (b) and (c) for Qwen on programs, seed 123, from the stored per-program files.
Rule (b): four epochs of RL on the teacher's answers (B3x2, continued from B3's final adapter) against two (B3).
Rule (c): RL on the teacher's answers (B3) against RL on the student's own majority answers (B3own).
Bootstrap: 10,000 resamples of the 1,000 test programs, paired, 2.5th to 97.5th percentile.
Writes results/prog_rl_rules.json. Pure Python: python3 -I scripts/prog_rl_rules.py"""
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
G = REPO / "outputs" / "rg" / "prog" / "students"
RUNS = {"untrained": "I0_Q_s123/test", "self-training, teacher's answers": "STaR_Q_s123/test",
        "RL, own majority, 2 epochs": "B3own_Q_s123/test", "RL, teacher's answers, 2 epochs": "B3_Q_s123/test",
        "RL, teacher's answers, 3 epochs": "B3x2_Q_s123/test_ckpt_0125",
        "RL, teacher's answers, 4 epochs": "B3x2_Q_s123/test",
        "open model's solutions (R)": "WC_Q_s123/test", "teacher's solutions (U)": "U_Q_s123/test"}
COMPARE = [("RL, teacher's answers, 4 epochs", "RL, teacher's answers, 2 epochs"),
           ("RL, teacher's answers, 3 epochs", "RL, teacher's answers, 2 epochs"),
           ("RL, teacher's answers, 4 epochs", "RL, teacher's answers, 3 epochs"),
           ("RL, teacher's answers, 2 epochs", "RL, own majority, 2 epochs"),
           ("RL, teacher's answers, 4 epochs", "open model's solutions (R)"),
           ("teacher's solutions (U)", "RL, teacher's answers, 4 epochs"),
           ("teacher's solutions (U)", "RL, teacher's answers, 2 epochs")]


def load(d):
    out = {}
    for r in map(json.loads, open(G / d / "tries.jsonl")):
        t = r["tries"][0]
        out[r["id"]] = (bool(t["correct"]), t["tokens"], t["finish_reason"] == "stop")
    return out


def main() -> None:
    data = {k: load(d) for k, d in RUNS.items()}
    ids = sorted(data["untrained"])
    for k, d in data.items():
        assert sorted(d) == ids, (k, len(d))
    n = len(ids)
    vec = {k: [d[i][0] for i in ids] for k, d in data.items()}
    acc = {k: 100 * sum(v) / n for k, v in vec.items()}
    stats = {k: {"accuracy": acc[k], "mean_tokens": sum(d[i][1] for i in ids) / n,
                 "finished": 100 * sum(d[i][2] for i in ids) / n} for k, d in data.items()}
    rng = random.Random(0)
    idxs = [[rng.randrange(n) for _ in range(n)] for _ in range(10000)]
    boots = {}
    for a, b in COMPARE:
        diffs = sorted(100 * sum(vec[a][i] - vec[b][i] for i in idx) / n for idx in idxs)
        boots[f"{a} - {b}"] = {"diff": acc[a] - acc[b], "lo": diffs[249], "hi": diffs[9749]}
    gap = acc["teacher's solutions (U)"] - acc["untrained"]
    share = {k: (acc[k] - acc["untrained"]) / gap for k in RUNS if k.startswith("RL")}
    for k, s in stats.items():
        print(f"{k:36s} {s['accuracy']:5.1f}%  tokens {s['mean_tokens']:6.0f}  finished {s['finished']:5.1f}%")
    for k, v in boots.items():
        print(f"{k}: {v['diff']:+.1f} ({v['lo']:.1f} to {v['hi']:.1f})")
    print(f"gap U - untrained (seed 123) {gap:.1f}; share of the gap: "
          + ", ".join(f"{k} {100 * s:.0f}%" for k, s in share.items()))
    (REPO / "results" / "prog_rl_rules.json").write_text(json.dumps(
        {"n": n, "runs": RUNS, "stats": stats, "bootstrap": boots, "gap_s123": gap, "share_of_gap_s123": share}, indent=1))


if __name__ == "__main__":
    main()
