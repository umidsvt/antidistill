#!/usr/bin/env python3
"""m8 §64 rule (a) (Qwen) and §66 (Llama, argument "B"): programs with four-epoch RL from the untrained student as the strongest answers-only
attacker (F-hat). Shares of the gap and defense margins, seeds 123-125, from the stored per-program verdicts.
Run: python3 -I scripts/prog_rl4_rules.py [Q|B]   -> results/prog_rl4_rules.json, prog_rl4_rules_llama.json"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "outputs"
SEEDS = (123, 124, 125)
K = sys.argv[1] if sys.argv[1:] else "Q"


def acc(d):
    rows = [json.loads(l) for l in open(ROOT / d / "tries.jsonl")]
    assert len(rows) == 1000, (d, len(rows))
    return 100 * sum(bool(r["tries"][0]["correct"]) for r in rows) / len(rows)


def tci(xs):
    m = sum(xs) / len(xs)
    h = 4.303 * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


G = "rg/prog/students"
S = {n: [acc(f"{G}/{d}_{K}_s{s}/test") for s in SEEDS] for n, d in
     (("untrained", "I0"), ("two epochs", "B3"), ("four epochs", "B3x2"), ("open model's solutions", "WC"), ("U", "U"))}
S |= {f"defense {n}": [acc(f"defense/prog/students/{n}_{K}_s{s}/test") for s in SEEDS] for n in ("summary", "rewrite", "ads")}
out = {"accuracy": {k: {"seeds": [round(x, 1) for x in v], "mean": tci(v)} for k, v in S.items()}}
mean = {k: sum(v) / 3 for k, v in S.items()}
gap = mean["U"] - mean["untrained"]
out["gap"] = round(gap, 2)
out["share of the gap recovered"] = {k: round(100 * (mean[k] - mean["untrained"]) / gap, 1)
                                     for k in ("two epochs", "four epochs", "open model's solutions")}
out["left (U - four epochs)"] = tci([u - f for u, f in zip(S["U"], S["four epochs"])])
out["left, share of the gap"] = round(100 * (mean["U"] - mean["four epochs"]) / gap, 1)
out["defense - four epochs"] = {k: tci([a - b for a, b in zip(S[k], S["four epochs"])]) for k in S if k.startswith("defense")}
out["defense - two epochs (as published in the draft)"] = {k: tci([a - b for a, b in zip(S[k], S["two epochs"])])
                                                           for k in S if k.startswith("defense")}
out["U - defense"] = {k: tci([u - a for u, a in zip(S["U"], S[k])]) for k in S if k.startswith("defense")}
(ROOT.parent / f"results/prog_rl4_rules{'_llama' if K == 'B' else ''}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
