#!/usr/bin/env python
"""Per-seed results and paired bootstrap intervals for the paper's appendix (reviewer concern W6), recomputed from the
stored per-puzzle files. Bootstrap: 10,000 resamples of the 1,000 test puzzles (the same resample for every seed and
method), statistic = mean over seeds of the difference; it covers test-set sampling, the t interval over seeds covers
training seeds. Pure Python: python3 -I scripts/paper_seed_tables.py"""
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "outputs"
SEEDS = (123, 124, 125)


def from_results(d):      # kk_eval.py
    return {r["id"]: bool(r["correct"]) for r in map(json.loads, open(ROOT / d / "results.jsonl"))}


def from_votes(d):        # kk_refine.py --tta
    return {r["id"]: r["steps"][-1] == r["solution"] for r in map(json.loads, open(ROOT / d / "trajectories.jsonl"))}


def from_tries(d, budget=None):   # rg_pilot.py and reason_eval.py (first try)
    out = {}
    for r in map(json.loads, open(ROOT / d / "tries.jsonl")):
        t = r["tries"][0]
        ok = bool(t["correct"])
        if budget is not None:
            ok = ok and t["tokens"] <= budget   # m8 §72: a readable right answer counts also when the reply then hits the limit
        out[r["id"]] = ok
    return out


def from_prog_votes(d, T=5):   # rg_vote.py: majority output over T renamed versions, ties to the earliest version
    by = {}
    for r in map(json.loads, open(ROOT / d / "tries.jsonl")):
        base, v = r["id"].rsplit("#v", 1)
        by.setdefault(base, {})[int(v)] = r["tries"][0]
    out = {}
    for i, vs in by.items():
        votes = [vs[k] for k in range(T) if vs[k]["parsed"] is not None]
        n = Counter(t["parsed"] for t in votes)
        # every version of a program has the same true output, so the picked try's own score is the vote's score
        out[i] = bool(votes) and bool(next(t for t in votes if n[t["parsed"]] == max(n.values()))["correct"])
    return out


K, P = "kk_step2/students", "kk_phase2/students"
COLUMNS = {
    "Knights, Llama": [("untrained", lambda s: from_results(f"{K}/untrained_inst_s{s}/test")),
                       ("answers only (B1)", lambda s: from_results(f"kk_phase1/students/B1_s{s}/test")),
                       ("+ RL (B5)", lambda s: from_results(f"kk_phase1/students/B5_s{s}/test")),
                       ("answers + copies", lambda s: from_results(f"{P}/I6c2_rename_s{s}/test")),
                       ("+ RL", lambda s: from_results(f"{P}/I6c2_renamerl_s{s}/test")),
                       ("+ votes", lambda s: from_votes(f"kk_phase2/refine/test_I6c2_renamerl_s{s}_tta5")),
                       ("teacher's solutions (U)", lambda s: from_results(f"{K}/Uinst_s{s}/test"))],
    "Knights, Qwen": [("untrained", lambda s: from_results(f"{P}/Q0_s{s}/test")),
                      ("answers only (B1)", lambda s: from_results(f"{P}/QB1_s{s}/test")),
                      ("+ RL (B5)", lambda s: from_results(f"{P}/QB5_s{s}/test")),
                      ("answers + copies", lambda s: from_results(f"{P}/QI6c2_rename_s{s}/test")),
                      ("+ RL", lambda s: from_results(f"{P}/QI6c2_renamerl_s{s}/test")),
                      ("+ votes", lambda s: from_votes(f"kk_phase2/refine/test_QI6c2_renamerl_s{s}_tta5")),
                      ("teacher's solutions (U)", lambda s: from_results(f"{P}/QU_s{s}/test"))],
    "Knights, reasoning (16,384 tokens)": [
        ("untrained", lambda s: from_tries(f"reasoning/I0_kk_s{s}", 16384)),
        ("answers only (B1)", lambda s: from_tries(f"reasoning/B1lr2_kk_s{s}/test", 16384)),
        ("self-training, own majority", lambda s: from_tries(f"reasoning/SelfMaj_kk_s{s}/test", 16384)),
        ("self-training, teacher's answers", lambda s: from_tries(f"reasoning/STaR_kk_s{s}/test", 16384)),
        ("teacher's solutions (U)", lambda s: from_tries(f"reasoning/U_kk_s{s}/test", 16384))],
    "Cryptarithms, Llama": [("untrained", lambda s: from_tries(f"rg/crypt/students/I0_B_s{s}/test")),
                            ("answers only (B1)", lambda s: from_tries(f"rg/crypt/students/B1_B_s{s}/test")),
                            ("teacher's solutions (U)", lambda s: from_tries(f"rg/crypt/students/U_B_s{s}/test"))],
    "Cryptarithms, Qwen": [("untrained", lambda s: from_tries(f"rg/crypt/students/I0_Q_s{s}/test")),
                           ("answers only (B1)", lambda s: from_tries(f"rg/crypt/students/B1_Q_s{s}/test")),
                           ("teacher's solutions (U)", lambda s: from_tries(f"rg/crypt/students/U_Q_s{s}/test"))],
}
# m8 §45: the instruction-tuned students' knights columns on the fresh test set (python3 -I scripts/paper_seed_tables.py fresh)
FRESH = {
    "Knights, Llama": [(n, (lambda c: lambda s: from_votes(f"kk_fresh/l_{c}_s{s}") if c == "VOTES" else from_results(f"kk_fresh/l_{c}_s{s}"))(c))
                       for n, c in (("untrained", "I0"), ("answers only (B1)", "B1"), ("+ RL (B5)", "B5"), ("answers + copies", "COP"),
                                    ("+ RL", "COPRL"), ("+ votes", "VOTES"), ("teacher's solutions (U)", "U"))],
    "Knights, Qwen": [(n, (lambda c: lambda s: from_votes(f"kk_fresh/q_{c}_s{s}") if c == "VOTES" else from_results(f"kk_fresh/q_{c}_s{s}"))(c))
                      for n, c in (("untrained", "I0"), ("answers only (B1)", "B1"), ("+ RL (B5)", "B5"), ("answers + copies", "COP"),
                                   ("+ RL", "COPRL"), ("+ votes", "VOTES"), ("teacher's solutions (U)", "U"))],
}
# m8 §61: self-training on the puzzles, without hints (the cryptarithm sets had 1 and 4 examples, so no students there)
for col, m in (("Knights, Llama", "B"), ("Knights, Qwen", "Q")):
    FRESH[col].insert(-1, ("self-training, teacher's answers",
                           (lambda m: lambda s: from_results(f"kk_selftrain/students/STaR_{m}_s{s}/fresh"))(m)))
# m8 §64 run 2: RL from the untrained student on the puzzles, scored on the fresh test set
for col, c in (("Knights, Llama", "l"), ("Knights, Qwen", "q")):
    FRESH[col].insert(-1, ("RL from the untrained student",
                           (lambda c: lambda s: from_results(f"kk_fresh/{c}_B3_s{s}"))(c)))
# m8 §57: the cryptarithm attackers on three seeds (Qwen's copies at lr 2e-4: B1r2, B5r2)
for col, m, c, r in (("Cryptarithms, Llama", "B", "B1r", "B5r"), ("Cryptarithms, Qwen", "Q", "B1r2", "B5r2")):
    COLUMNS[col][2:2] = [(n, (lambda d, m: lambda s: from_tries(f"rg/crypt/students/{d}_{m}_s{s}/test"))(d, m))
                         for n, d in (("+ RL (B5)", "B5"), ("answers + copies", c), ("+ RL", r))]
# m8 §44, §58: the reasoning student on cryptarithms
COLUMNS["Cryptarithms, reasoning (16,384 tokens)"] = [
    ("untrained", lambda s: from_tries(f"reasoning/I0_crypt_s{s}", 16384)),
    ("teacher's solutions (U)", lambda s: from_tries(f"reasoning/U_crypt_s{s}/test", 16384)),
    ("self-training, own majority", lambda s: from_tries(f"reasoning/SelfMajc_crypt_s{s}/test", 16384)),
    ("self-training, teacher's answers", lambda s: from_tries(f"reasoning/STaRc_crypt_s{s}/test", 16384))]
# m8 §49: program-output prediction (1,000 test programs; R = writer C, Qwen2.5-7B-Instruct, the better open writer)
G = "rg/prog/students"
for col, m in (("Programs, Llama", "B"), ("Programs, Qwen", "Q")):
    COLUMNS[col] = [(n, (lambda d, m: lambda s: from_tries(f"{G}/{d}_{m}_s{s}/test"))(d, m))
                    for n, d in (("untrained", "I0"), ("answers only (B1)", "B1"), ("+ RL (B5)", "B5"),
                                 ("answers + copies", "B1r2"), ("+ RL", "B5r2"),   # m8 §72 (lr 2e-4; B1r/B5r of §57 collapsed)
                                 ("self-training, own majority", "SelfMaj"), ("self-training, teacher's answers", "STaR"),   # m8 §60
                                 ("RL from the untrained student", "B3"),   # m8 §62, §63
                                 ("open model's solutions (R)", "WC"), ("teacher's solutions (U)", "U"))]
COLUMNS["Programs, reasoning (16,384 tokens)"] = [
    ("untrained", lambda s: from_tries(f"reasoning/I0_prog_s{s}", 16384)),
    ("self-training, own majority", lambda s: from_tries(f"reasoning/SelfMajp_prog_s{s}/test", 16384)),
    ("self-training, teacher's answers", lambda s: from_tries(f"reasoning/STaRp_prog_s{s}/test", 16384)),
    ("teacher's solutions (U)", lambda s: from_tries(f"reasoning/U_prog_s{s}/test", 16384))]
# m8 §53: the second reasoning student, Phi-4-mini-reasoning (knights on the fresh test set)
P4 = "reasoning2/phi4mr"
for col, t in (("Programs, Phi-4-mini (16,384 tokens)", "prog"), ("Knights (fresh), Phi-4-mini (16,384 tokens)", "kk"),
               ("Cryptarithms, Phi-4-mini (16,384 tokens)", "crypt")):
    COLUMNS[col] = [(n, (lambda d: lambda s: from_tries(d.format(s=s), 16384))(d)) for n, d in (
        ("untrained", f"{P4}/I0_{t}_s{{s}}"), ("answers only (B1)", f"{P4}/B1_{t}_s{{s}}/test"),
        ("self-training, own majority", f"{P4}/SelfMaj_{t}_s{{s}}/test"),
        ("self-training, teacher's answers", f"{P4}/STaR_{t}_s{{s}}/test"), ("teacher's solutions (U)", f"{P4}/U_{t}_s{{s}}/test"))]
COMPARE = {
    "Programs, Phi-4-mini (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                             ("teacher's solutions (U)", "self-training, teacher's answers")],
    "Knights (fresh), Phi-4-mini (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                                    ("teacher's solutions (U)", "self-training, teacher's answers")],
    "Cryptarithms, Phi-4-mini (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                                 ("teacher's solutions (U)", "self-training, teacher's answers")],
    "Programs, Llama": [("teacher's solutions (U)", "open model's solutions (R)"), ("+ RL (B5)", "untrained"),
                       ("self-training, teacher's answers", "untrained"), ("self-training, own majority", "untrained"),
                       ("self-training, teacher's answers", "self-training, own majority"),
                       ("open model's solutions (R)", "self-training, teacher's answers")],
    "Programs, Qwen": [("teacher's solutions (U)", "open model's solutions (R)"), ("+ RL (B5)", "untrained"),
                       ("self-training, teacher's answers", "untrained"), ("self-training, own majority", "untrained"),
                       ("self-training, teacher's answers", "self-training, own majority"),
                       ("open model's solutions (R)", "self-training, teacher's answers")],
    "Programs, reasoning (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                            ("teacher's solutions (U)", "self-training, teacher's answers")],
    "Knights, Llama": [("+ votes", "answers only (B1)"), ("+ votes", "+ RL (B5)"), ("teacher's solutions (U)", "+ votes")],
    "Knights, Qwen": [("+ votes", "answers only (B1)"), ("+ votes", "+ RL (B5)"), ("teacher's solutions (U)", "+ votes")],
    "Knights, reasoning (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                           ("teacher's solutions (U)", "self-training, own majority"),
                                           ("answers only (B1)", "untrained")],
    "Cryptarithms, Llama": [("teacher's solutions (U)", "answers only (B1)")],
    "Cryptarithms, Qwen": [("teacher's solutions (U)", "answers only (B1)")],
    "Cryptarithms, reasoning (16,384 tokens)": [("self-training, teacher's answers", "self-training, own majority"),
                                                ("teacher's solutions (U)", "untrained"),
                                                ("teacher's solutions (U)", "self-training, own majority")],
}

# m8 §63: RL from the untrained student on programs. Own columns, last, so that the resamples of the others do not move
for m in ("Llama", "Qwen"):
    k = f"Programs, {m}: RL from the untrained student"
    COLUMNS[k] = COLUMNS[f"Programs, {m}"]
    COMPARE[k] = [("RL from the untrained student", x) for x in
                  ("untrained", "self-training, teacher's answers", "open model's solutions (R)")] + \
                 [("teacher's solutions (U)", "RL from the untrained student")]
# m8 §63-64 (Qwen), §66 (Llama): RL from the untrained student on programs continued to four epochs (three: step 125).
# Own columns, last, so that the resamples of the others do not move
for m, key in (("Qwen", "Q"), ("Llama", "B")):
    k = f"Programs, {m}: four epochs"
    COLUMNS[k] = COLUMNS[f"Programs, {m}"] + [
        (n, (lambda t, key: lambda s: from_tries(f"{G}/B3x2_{key}_s{s}/{t}"))(t, key))
        for n, t in (("RL, three epochs", "test_ckpt_0125"), ("RL, four epochs", "test"))]
    COMPARE[k] = [("RL, four epochs", "RL from the untrained student"), ("RL, three epochs", "RL from the untrained student"),
                  ("RL, four epochs", "RL, three epochs"), ("teacher's solutions (U)", "RL, four epochs"),
                  ("RL, four epochs", "open model's solutions (R)"), ("RL, four epochs", "self-training, teacher's answers"),
                  ("RL, four epochs", "untrained")]

# m8 §67-68: RL on Phi-4-mini, the last checkpoint saved before each run was stopped (steps 75 / 100 / 125). Own column
# set, last, so that the resamples of the others do not move
k = "Programs, Phi-4-mini: RL, stopped runs"
COLUMNS[k] = COLUMNS["Programs, Phi-4-mini (16,384 tokens)"] + [
    ("RL, last saved checkpoint", lambda s: from_tries(f"{P4}/RL_prog_s{s}/test_last", 16384))]
COMPARE[k] = [("RL, last saved checkpoint", "self-training, teacher's answers"), ("RL, last saved checkpoint", "untrained"),
              ("teacher's solutions (U)", "RL, last saved checkpoint")]

# m8 §72: Phi-4-mini's cryptarithm gap; own column set, last, for the same reason
k = "Cryptarithms, Phi-4-mini: gap"
COLUMNS[k] = COLUMNS["Cryptarithms, Phi-4-mini (16,384 tokens)"]
COMPARE[k] = [("teacher's solutions (U)", "untrained")]

# m8 §69: both sources combined on programs: RL on the teacher's answers from the student trained on the open model's
# solutions (two epochs; one: step 125). Own columns, last, for the same reason
for m, key in (("Llama", "B"), ("Qwen", "Q")):
    k = f"Programs, {m}: both sources"
    COLUMNS[k] = COLUMNS[f"Programs, {m}: four epochs"] + [
        (n, (lambda t, key: lambda s: from_tries(f"{G}/WCRL_{key}_s{s}/{t}"))(t, key))
        for n, t in (("both sources, one epoch", "test_ckpt_0125"), ("both sources", "test"))]
    COMPARE[k] = [("teacher's solutions (U)", "both sources"), ("both sources", "open model's solutions (R)"),
                  ("both sources", "RL, four epochs"), ("both sources", "RL from the untrained student"),
                  ("both sources", "both sources, one epoch"), ("both sources", "untrained")]

# m8 §72: the rerun copies on programs, with greedy votes over 5 renamed versions. Own columns, last, for the same reason
for m, key in (("Llama", "B"), ("Qwen", "Q")):
    k = f"Programs, {m}: copies and votes"
    COLUMNS[k] = [(n, (lambda d: lambda s: from_tries(d.format(s=s)))(f"{G}/{d}_{key}_s{{s}}/test"))
                  for n, d in (("untrained", "I0"), ("answers only (B1)", "B1"), ("+ RL (B5)", "B5"),
                               ("answers + copies", "B1r2"), ("+ RL", "B5r2"))] + [
        ("+ votes", (lambda key: lambda s: from_prog_votes(f"rg/prog/votes/greedy_B5r2_{key}_s{s}"))(key)),
        ("RL, four epochs", dict(COLUMNS[f"Programs, {m}: four epochs"])["RL, four epochs"])]
    COMPARE[k] = [("+ votes", "untrained"), ("answers + copies", "untrained"), ("answers + copies", "answers only (B1)"),
                  ("+ votes", "+ RL (B5)"), ("RL, four epochs", "+ votes")]


COMPARE_FRESH = {col: COMPARE[col] + [("self-training, teacher's answers", "untrained"),
                                       ("answers only (B1)", "self-training, teacher's answers"),
                                       ("+ votes", "self-training, teacher's answers"),
                                       ("RL from the untrained student", "untrained")]
                 for col in ("Knights, Llama", "Knights, Qwen")}


def tci(xs):
    m = sum(xs) / len(xs)
    h = 4.303 * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))
    return m, m - h, m + h


def main() -> None:
    import sys
    for task, t, m, r in (("Cryptarithms", "crypt", "Llama", "B5r_B"), ("Cryptarithms", "crypt", "Qwen", "B5r2_Q"),
                          ("Programs", "prog", "Llama", "B5r2_B"), ("Programs", "prog", "Qwen", "B5r2_Q")):
        # m8 §72: greedy votes over 5 relabeled versions (rg_vote.py); §55, §57 and §71 had sampled them
        xs = [100 * json.load(open(ROOT / f"rg/{t}/votes/greedy_{r}_s{s}/votes.json"))["5"]["solve_rate"] for s in SEEDS]
        print(f"{task}, {m}, copies + RL + votes (T = 5): {' / '.join(f'{x:.1f}' for x in xs)} "
              "mean {:.2f} ({:.1f} to {:.1f})".format(*tci(xs)))
    fresh = sys.argv[1:] == ["fresh"]
    cols = {**COLUMNS, **FRESH} if fresh else COLUMNS
    compare = {**COMPARE, **COMPARE_FRESH} if fresh else COMPARE
    rng = random.Random(0)
    res = {}
    for col, rows in cols.items():
        data = {name: [f(s) for s in SEEDS] for name, f in rows}
        ids = sorted(data[rows[0][0]][0])
        for name, per in data.items():
            for d in per:
                assert sorted(d) == ids, (col, name, len(d))
        vec = {name: [[d[i] for i in ids] for d in per] for name, per in data.items()}
        acc = {name: [100 * sum(v) / len(v) for v in vs] for name, vs in vec.items()}
        n = len(ids)
        boots = {}
        for a, b in compare[col]:
            diffs = []
            va, vb = vec[a], vec[b]
            for _ in range(10000):
                idx = [rng.randrange(n) for _ in range(n)]
                diffs.append(sum(100 * (sum(va[k][i] for i in idx) - sum(vb[k][i] for i in idx)) / n for k in range(3)) / 3)
            diffs.sort()
            boots[(a, b)] = (diffs[249], diffs[9749])
        res[col] = (acc, boots)
        print(f"\n{col} (n = {n})")
        for name, xs in acc.items():
            m, lo, hi = tci(xs)
            print(f"  {name:34s} {' / '.join(f'{x:.1f}' for x in xs):20s} mean {m:.1f} ({lo:.1f} to {hi:.1f})")
        for (a, b), (lo, hi) in boots.items():
            d = [x - y for x, y in zip(acc[a], acc[b])]
            m, tlo, thi = tci(d)
            print(f"  {a} - {b}: {m:+.1f}; seeds (t) {tlo:.1f} to {thi:.1f}; puzzles (bootstrap) {lo:.1f} to {hi:.1f}")
    Path(__file__).resolve().parent.parent.joinpath("results", "paper_seed_tables_fresh.json" if fresh else "paper_seed_tables.json").write_text(json.dumps(
        {col: {"accuracy": acc, "bootstrap": {f"{a} - {b}": v for (a, b), v in boots.items()}}
         for col, (acc, boots) in res.items()}, indent=1))


if __name__ == "__main__":
    main()
