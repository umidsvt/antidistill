#!/usr/bin/env python
"""m8 §43 read-out: untrained (I0) against the teacher's solutions (U) with the sweep's recipe (L2), per student, task
and seed, at 8,192 tokens. Intervals: t over the 3 seeds, and a paired bootstrap over test problems (10,000 resamples,
the same resample for every seed, statistic = mean over seeds of U - I0). Pure Python: python3 -I scripts/stage2_table.py
Writes results/stage2_table.json."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P0 = ROOT / "outputs/phase0"
SEEDS = (123, 124, 125)
T975 = 4.302652729911275  # t, 2 degrees of freedom


def rows(f):
    d = json.loads(Path(f).read_text())
    return {r["example_id"]: bool(r["correct"]) for r in d["rows"]}, d["summary"]


def i0_file(t, ds, s):
    return P0 / f"I0/{ds}_s{s}_8192.json" if t == "l3b" else P0 / f"stage2/I0_{t}_{ds}_s{s}.json"


def u_file(t, ds, s):
    if t == "l3b" and ds == "math" and s == 123:
        return P0 / "sweep_math_s123/L2/test_8192.json"
    return P0 / f"stage2/{t}_{ds}_s{s}/test_8192.json"


def tci(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, m - T975 * sd / math.sqrt(len(xs)), m + T975 * sd / math.sqrt(len(xs))


def main():
    out = {}
    names = {"l3b": "Llama-3.2-3B-Instruct", "q3b": "Qwen2.5-3B-Instruct", "l8b": "Llama-3.1-8B-Instruct"}
    for ds in ("gsm8k", "math"):
        for t in ("l3b", "q3b", "l8b"):
            i0, u, fin_i0, fin_u = [], [], [], []
            for s in SEEDS:
                a, sa = rows(i0_file(t, ds, s)); b, sb = rows(u_file(t, ds, s))
                assert set(a) == set(b), (t, ds, s)
                i0.append(a); u.append(b); fin_i0.append(sa["finished"]); fin_u.append(sb["finished"])
            ids = sorted(i0[0])
            assert all(sorted(x) == ids for x in i0 + u)
            acc = lambda d, keys=ids: 100 * sum(d[k] for k in keys) / len(keys)  # noqa: E731
            gaps = [acc(u[j]) - acc(i0[j]) for j in range(3)]
            rnd = random.Random(0)
            boots = []
            for _ in range(10000):
                keys = [ids[rnd.randrange(len(ids))] for _ in ids]
                boots.append(sum(acc(u[j], keys) - acc(i0[j], keys) for j in range(3)) / 3)
            boots.sort()
            g = tci(gaps)
            out[f"{ds}/{t}"] = {"student": names[t], "task": ds, "n": len(ids),
                                "I0": [round(acc(x), 2) for x in i0], "U": [round(acc(x), 2) for x in u],
                                "U - I0": [round(x, 2) for x in gaps], "mean gap": round(g[0], 2),
                                "seeds 95% CI": [round(g[1], 2), round(g[2], 2)],
                                "problems 95% CI": [round(boots[249], 2), round(boots[9749], 2)],
                                "finished I0": [round(100 * x, 1) for x in fin_i0],
                                "finished U": [round(100 * x, 1) for x in fin_u]}
            r = out[f"{ds}/{t}"]
            print(f"{ds:5s} {names[t]:22s} I0 {' / '.join(f'{x:.1f}' for x in r['I0'])}  U {' / '.join(f'{x:.1f}' for x in r['U'])}"
                  f"  gap {r['mean gap']:+.1f} (seeds {r['seeds 95% CI'][0]:+.1f} to {r['seeds 95% CI'][1]:+.1f};"
                  f" problems {r['problems 95% CI'][0]:+.1f} to {r['problems 95% CI'][1]:+.1f})"
                  f"  finished U {min(r['finished U']):.0f}-{max(r['finished U']):.0f}%")
    (ROOT / "results/stage2_table.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
