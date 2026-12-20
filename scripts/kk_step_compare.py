"""The one-hidden-person step, untrained against RL on that step (m8 §31, §33, §62): Table 2's puzzle rows, with every
way of counting unreadable replies. Seed 123; the same 1,000 puzzles (test_mask_truth_m1.jsonl).
    python3 -I scripts/kk_step_compare.py
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kk_pilot import parse_labels
from kk_hidden_acc import hidden_of
ST = "outputs/kk_phase2/students/"
PUZ = {r["id"]: r for r in map(json.loads, open("outputs/kk_phase2/sets/test_mask_truth_m1.jsonl"))}


def read(path):
    """id -> None (unreadable), 1 or 0 (hidden person right or wrong)"""
    out = {}
    for res in map(json.loads, open(path)):
        p = PUZ[res["id"]]
        lab = parse_labels(res["text"].rsplit("</think>", 1)[-1], p["names"], reasoning=False)
        out[res["id"]] = None if lab is None else int(all(lab[i] == p["solution"][i] for i in hidden_of(p)))
    assert len(out) == 1000
    return out


def stats(a, b, ids):
    """RL minus untrained: right | readable; right over all replies; on puzzles readable in both."""
    ra, rb = [a[i] for i in ids if a[i] is not None], [b[i] for i in ids if b[i] is not None]
    both = [(a[i], b[i]) for i in ids if a[i] is not None and b[i] is not None]
    n = len(ids)
    return (100 * (sum(rb) / len(rb) - sum(ra) / len(ra)), 100 * (sum(rb) - sum(ra)) / n,
            100 * sum(y - x for x, y in both) / len(both))


ids = sorted(PUZ); rng = random.Random(0); out = {}
for name, u, r in (("Llama", "I0_s123", "I7b_m1_s123"), ("Qwen", "Q0_s123", "QI7b_m1_s123")):
    a, b = read(f"{ST}{u}/test_mask/results.jsonl"), read(f"{ST}{r}/test_mask_adapter/results.jsonl")
    boots = [stats(a, b, rng.choices(ids, k=1000)) for _ in range(2000)]
    d = stats(a, b, ids); o = {}
    for k, s in (("untrained", a), ("after RL", b)):
        v = [x for x in s.values() if x is not None]
        o[k] = {"readable": len(v), "right": sum(v), "right|readable": round(100 * sum(v) / len(v), 1)}
    v = [b[i] for i in ids if a[i] is None and b[i] is not None]
    o["after RL, puzzles unreadable before"] = {"n": len(v), "right|readable": round(100 * sum(v) / max(1, len(v)), 1)}
    o["both readable"] = sum(a[i] is not None and b[i] is not None for i in ids)
    for j, k in enumerate(("right|readable", "right of all 1,000", "readable in both")):
        q = sorted(x[j] for x in boots)
        o["diff " + k] = [round(d[j], 1), round(q[50], 1), round(q[1949], 1)]
    # unreadable replies counted as a coin flip
    half = lambda s: 100 * sum(0.5 if x is None else x for x in s.values()) / 1000
    o["unreadable = guess"] = [round(half(a), 1), round(half(b), 1)]
    out[name] = o
    print(name); [print("  ", k, v) for k, v in o.items()]
    for f in (f"{ST}{u}/test/summary.json", f"{ST}{r}/test/summary.json"):
        s = json.load(open(f)); print("  ", f, s["solve_rate"], s.get("puzzles"))
json.dump(out, open("results/kk_step_compare.json", "w"), indent=1)
