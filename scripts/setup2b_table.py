"""The second base student, Qwen2.5-3B, on GSM8K and MATH (m8 §62, run 3).

Reads the stored per-problem files of outputs/setup2b and, for the same table, of the Llama-3.2-3B base student's
untrained replies. Writes results/setup2b_table.json.
    python3 -I scripts/setup2b_table.py
"""
import json, math, os, random, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (123, 124, 125)
T = 4.303  # two-sided 95%, df = 2


def rows(task, arm, seed):
    f = f"untrained_{task}_s{seed}.json" if arm == "untrained" else f"{arm}_{task}_s{seed}/test_{task}.json"
    r = json.load(open(os.path.join(ROOT, "outputs/setup2b", f)))["rows"]
    assert len(r) == {"gsm8k": 1209, "math": 5000}[task] and len({x["example_id"] for x in r}) == len(r)
    return {x["example_id"]: x for x in r}


def ci(d):
    m, h = st.mean(d), T * st.stdev(d) / math.sqrt(len(d))
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


def boot(a, b, n=2000, seed=0):
    """Paired bootstrap over problems of the seed-averaged difference a - b."""
    ids = sorted(a[0])
    d = [st.mean(100 * (x[i]["correct"] - y[i]["correct"]) for x, y in zip(a, b)) for i in ids]
    rng = random.Random(seed)
    m = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(m[int(0.025 * n)], 2), round(m[int(0.975 * n) - 1], 2)]


out = {}
for task in ("gsm8k", "math"):
    data = {a: [rows(task, a, s) for s in SEEDS] for a in ("untrained", "C3", "U")}
    acc = {a: [100 * st.fmean(x["correct"] for x in r.values()) for r in v] for a, v in data.items()}
    fin = {a: [round(100 * st.fmean(x["finished"] for x in r.values()), 1) for r in v] for a, v in data.items()}
    o = {"accuracy": {a: [round(x, 2) for x in v] for a, v in acc.items()},
         "mean": {a: round(st.mean(v), 2) for a, v in acc.items()}, "finished": fin}
    for a, b in (("U", "untrained"), ("U", "C3"), ("C3", "untrained")):
        o[f"{a}-{b}"] = {"seeds": [round(x - y, 2) for x, y in zip(acc[a], acc[b])],
                         "mean_t": ci([x - y for x, y in zip(acc[a], acc[b])]), "boot": boot(data[a], data[b])}
    out[task] = o
json.dump(out, open(os.path.join(ROOT, "results/setup2b_table.json"), "w"), indent=1)
for t, o in out.items():
    print(t)
    for k, v in o.items():
        print("  ", k, v)
