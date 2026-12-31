#!/usr/bin/env python
"""m8 §70: the held-out programs that choose the RL checkpoint. 198 of the 1,998 training programs with a readable
teacher answer, drawn once (random.Random(0)) for all seeds; "answer" is the teacher's answer, so reason_eval.py's
"correct" means agreement with the teacher and the true answers are not used. Run: python3 -I scripts/prog_rl_heldout.py"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in open(ROOT / "data/prog/p3_train.jsonl")]
teacher = {t["id"]: t["tries"][0]["parsed"] for t in map(json.loads, open(ROOT / "outputs/rg/prog/T_train/tries.jsonl"))}
rows = [r for r in rows if teacher[r["id"]] is not None]
pick = set(random.Random(0).sample(sorted(r["id"] for r in rows), 198))
out = ROOT / "data/prog/p3_rl_heldout.jsonl"
with open(out, "w") as f:
    for r in rows:
        if r["id"] in pick:
            f.write(json.dumps({**r, "answer": teacher[r["id"]]}) + "\n")
same = sum(r["answer"].replace(" ", "") == teacher[r["id"]] for r in rows if r["id"] in pick)
print(len(rows), "programs with a teacher answer;", len(pick), "held out; the teacher is right on", same)
