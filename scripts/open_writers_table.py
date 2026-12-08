#!/usr/bin/env python
"""m8 §48: the generic baseline for the instruction-tuned students. For Llama-3.2-3B-Instruct (B) and Qwen2.5-3B-Instruct
(Q) on the knights puzzles (fresh test set) and cryptarithms (test, level w2x4): the untrained student (I0), the student
trained on the 32B teacher's solutions (U), and the students trained on an open model's solutions (writer C =
Qwen2.5-7B-Instruct, D = R1-Distill-Qwen-7B), per seed and as means; the generic share (R - I0) / (U - I0) of the best
writer; the teacher-specific share 1 - generic. Seeds not yet scored are named. Pure Python:
  python3 -I scripts/open_writers_table.py      -> results/open_writers_table.json"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
O = ROOT / "outputs"
SEEDS = (123, 124, 125)
T975 = {1: 12.706, 2: 4.303}
KK = {"I0": "kk_fresh/{l}_I0_s{s}/summary.json", "U": "kk_fresh/{l}_U_s{s}/summary.json",
      "C": "kk_open/C_{m}_s{s}/test/summary.json", "D": "kk_open/D_{m}_s{s}/test/summary.json"}
RG = {"I0": "rg/crypt/students/I0_{m}_s{s}/test/summary.json", "U": "rg/crypt/students/U_{m}_s{s}/test/summary.json",
      "C": "rg/crypt/students/WC_{m}_s{s}/test/summary.json", "D": "rg/crypt/students/WD_{m}_s{s}/test/summary.json"}


def rate(task, path):
    p = O / path
    if not p.exists():
        return None
    d = json.load(open(p))
    return 100 * (d["solve_rate"] if task == "knights" else d["by_level"]["w2x4"]["solve_rate"])


def ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return [round(m, 2), None, None]
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


out = {}
for task, paths in (("knights", KK), ("cryptarithms", RG)):
    for m, l in (("B", "l"), ("Q", "q")):
        per = {run: {s: rate(task, p.format(m=m, l=l, s=s)) for s in SEEDS} for run, p in paths.items()}
        per = {run: {s: round(v, 2) for s, v in d.items() if v is not None} for run, d in per.items()}
        means = {run: ci(list(d.values())) if d else None for run, d in per.items()}
        i0, u = means["I0"][0], means["U"][0]
        writers = {w: means[w][0] for w in "CD" if means[w]}
        best = max(writers, key=writers.get) if writers else None
        share = {w: round((v - i0) / (u - i0), 4) for w, v in writers.items()}
        out[f"{task} {m}"] = {"per seed": per, "means (95% t)": means, "generic share by writer": share,
                              "best writer": best, "generic share": share.get(best),
                              "missing": [f"{run} s{s}" for run in "CD" for s in SEEDS if s not in per[run]]}
        print(f"{task} {m}: I0 {i0}  U {u}  writers {writers}  share {share}  (best {best}; seeds {dict((w, sorted(per[w])) for w in 'CD')})")
(ROOT / "results/open_writers_table.json").write_text(json.dumps(out, indent=1))
