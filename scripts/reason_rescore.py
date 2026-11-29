#!/usr/bin/env python
"""m8 §42: rescore reason_eval.py outputs from their stored replies with the current answer reader (the original
summary is kept as summary_v1.json). Usage: reason_rescore.py <task> <puzzles> <run dir> [...]"""
from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reason_eval import score  # noqa: E402

task, puzzles = sys.argv[1], sys.argv[2]
rows = {r["id"]: r for r in map(json.loads, open(puzzles))}
for run in map(Path, sys.argv[3:]):
    summ = json.load(open(run / "summary.json"))
    budgets = sorted({int(k.split("@")[1]) for k in summ["all"] if k.startswith("solve rate @")})
    group = (lambda r: str(r["n_people"])) if task == "kk" else (lambda r: r["level"])
    per = defaultdict(lambda: defaultdict(float))
    recs_out, changed = [], 0
    for t in map(json.loads, open(run / "tries.jsonl")):
        r = rows[t["id"]]
        for x in t["tries"]:
            parsed, ok, cells = score(task, r, x["text"])
            changed += (parsed is not None) != (x["parsed"] is not None)
            x["parsed"], x["correct"] = parsed, ok
            s = per[group(r)]
            s["tries"] += 1; s["readable"] += parsed is not None; s["cells"] += cells
            s["thinking closed"] += "[/THINK]" in x["text"]; s["tokens"] += x["tokens"]
            for b in budgets:
                s[f"correct@{b}"] += ok and x["tokens"] <= b and x["finish_reason"] == "stop"
        per[group(r)]["puzzles"] += 1
        per[group(r)]["solved once"] += any(x["correct"] for x in t["tries"])
        recs_out.append(t)
    tot = defaultdict(float)
    for s in per.values():
        for k, v in s.items():
            tot[k] += v
    def summ_of(s):
        n = s["tries"]
        d = {"puzzles": int(s["puzzles"]), "readable": round(s["readable"] / n, 4), "cell accuracy": round(s["cells"] / n, 4),
             "thinking closed": round(s["thinking closed"] / n, 4), "mean tokens": round(s["tokens"] / n, 1),
             "solved at least once": round(s["solved once"] / s["puzzles"], 4)}
        for b in budgets:
            d[f"solve rate @{b}"] = round(s[f"correct@{b}"] / n, 4)
        return d
    if not (run / "summary_v1.json").exists():
        shutil.copy(run / "summary.json", run / "summary_v1.json")
        shutil.copy(run / "tries.jsonl", run / "tries_v1.jsonl")
    new = {**summ, "all": summ_of(tot), "by group": {g: summ_of(s) for g, s in sorted(per.items())},
           "rescored": "m8 §42: replies without [THINK] are read whole"}
    (run / "summary.json").write_text(json.dumps(new, indent=1))
    (run / "tries.jsonl").write_text("".join(json.dumps(t) + "\n" for t in recs_out))
    key = f"solve rate @{budgets[-1]}"
    print(f"{run}: replies whose readability changed {changed}; {key} {summ['all'][key]} -> {new['all'][key]}")
