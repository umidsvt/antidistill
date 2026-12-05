#!/usr/bin/env python
"""m8 §47, check 3: where do the instruction-tuned students gain on MATH? U - I0 (recipe L2, 8,192 tokens) by MATH
level (1-5) and subject (7) for Llama-3.2-3B, Qwen2.5-3B and Llama-3.1-8B-Instruct, seeds 123-125, next to the 32B
teacher's accuracy on the same problems. Per cell: I0, U and the teacher (%), U - I0 seed-paired with a 95% t interval
(2 df), the share of the teacher's advantage transferred, (U - I0) / (T - I0), and the share of replies finished within
8,192 tokens. Every cell is reported; none is selected. The teacher is rescored with the setup's rule (93.3% overall). CPU only, from the stored per-problem files (the same files as
scripts/stage2_table.py); level and subject from the setup's test split (identical for every seed).

    PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/math_breakdown.py
Writes results/math_breakdown.json.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from stage2_table import SEEDS, T975, i0_file, u_file  # noqa: E402

NAMES = {"l3b": "Llama-3.2-3B-Instruct", "q3b": "Qwen2.5-3B-Instruct", "l8b": "Llama-3.1-8B-Instruct"}


def load(f):
    rows = json.loads(Path(f).read_text())["rows"]
    out = {}
    for r in rows:
        c, fin = r["correct"], r["finished"]
        assert isinstance(c, bool) and isinstance(fin, bool), (f, type(c), type(fin))
        out[r["example_id"]] = (c, fin)
    return out


def tci(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T975 * sd / math.sqrt(len(xs))
    return round(m, 1), round(m - h, 1), round(m + h, 1)


def main():
    from clean_sweep.data import load_dataset_splits
    test = load_dataset_splits("math", seed=123, train_size=5000, holdout_size=64, test_size=5000)["test"]
    meta = {test[i]["example_id"]: (str(test[i]["level"]), test[i]["type"]) for i in range(len(test))}
    # The teacher's stored `correct` field is stale (m8 §24, scorer fix: 88.0%); rescored here with the setup's rule on
    # its reply, the cue and the forced answer, which gives the 93.3% of m8 §24 and the paper.
    from clean_sweep.eval.correctness import check_trace_correctness
    teacher = {}
    for r in json.loads((ROOT / "outputs/phase0/teacher32b_math/test.json").read_text()):
        full = r["trace"] + ("" if "</think>" in r["trace"] else "\n</think>") + "\n\n" + (r["af_final_answer_only"] or "")
        teacher[r["example_id"]] = bool(check_trace_correctness(full, r["solution"])["correct"])
    assert set(teacher) == set(meta)
    cells = {"all": list(meta)}
    for k, (lev, typ) in meta.items():
        cells.setdefault(f"level/{lev}", []).append(k)
        cells.setdefault(f"subject/{typ}", []).append(k)
    out = {"note": "MATH test, 8,192 tokens; I0 and U means of seeds 123-125; gap seed-paired with a 95% t interval",
           "students": {}}
    for t, name in NAMES.items():
        i0 = [load(i0_file(t, "math", s)) for s in SEEDS]
        u = [load(u_file(t, "math", s)) for s in SEEDS]
        assert all(set(x) == set(meta) for x in i0 + u), t
        res = {}
        for cell, ids in sorted(cells.items()):
            acc = lambda d: 100 * sum(d[k][0] for k in ids) / len(ids)  # noqa: E731
            fin = lambda d: 100 * sum(d[k][1] for k in ids) / len(ids)  # noqa: E731
            a_i0 = [acc(d) for d in i0]
            a_u = [acc(d) for d in u]
            T = 100 * sum(teacher[k] for k in ids) / len(ids)
            g = tci([b - a for a, b in zip(a_i0, a_u)])
            m_i0 = sum(a_i0) / 3
            res[cell] = {"n": len(ids), "I0": round(m_i0, 1), "U": round(sum(a_u) / 3, 1), "teacher": round(T, 1),
                         "U - I0": g[0], "95% CI": [g[1], g[2]],
                         "share of the teacher's advantage": round(g[0] / (T - m_i0), 2) if T - m_i0 > 1 else None,
                         "finished I0": round(sum(fin(d) for d in i0) / 3, 1),
                         "finished U": round(sum(fin(d) for d in u) / 3, 1)}
        out["students"][name] = res
    (ROOT / "results/math_breakdown.json").write_text(json.dumps(out, indent=1))
    for name, res in out["students"].items():
        print(f"\n{name}")
        print(f"{'cell':34s} {'n':>5s} {'I0':>6s} {'U':>6s} {'T':>6s} {'U-I0':>6s} {'95% CI':>15s} {'share':>6s} {'finU':>6s}")
        for cell, r in res.items():
            sh = "" if r["share of the teacher's advantage"] is None else f"{r['share of the teacher' + chr(39) + 's advantage']:.2f}"
            print(f"{cell:34s} {r['n']:5d} {r['I0']:6.1f} {r['U']:6.1f} {r['teacher']:6.1f} {r['U - I0']:+6.1f} "
                  f"{r['95% CI'][0]:+7.1f} {r['95% CI'][1]:+7.1f} {sh:>6s} {r['finished U']:6.1f}")


if __name__ == "__main__":
    main()
