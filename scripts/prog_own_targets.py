#!/usr/bin/env python
"""m8 §63, the control without the teacher: the untrained Qwen student's own majority answer for every training program
with a readable teacher answer (the same 1,998 programs), from its 8 stored attempts (§60), written as a tries.jsonl
that kk_grpo.py --rg-teacher reads in place of the teacher's.

The majority is taken over finished attempts whose answer is a pair of integers once "OUTPUT:" and missing parentheses
are normalized ("5,-6" -> "(5,-6)"); ties: the first seen. A program without any such answer keeps its place with a
target no reply can match, so that no program is dropped.

    python3 -I scripts/prog_own_targets.py outputs/rg/prog/selftrain/own_majority_Q.jsonl
"""
import collections, json, re, sys
NUM = re.compile(r"^(?:OUTPUT:)?\(?(-?\d+),(-?\d+)\)?$")


def pair(x):
    m = NUM.match(str(x).replace(" ", "")) if x is not None else None
    return f"({int(m[1])},{int(m[2])})" if m else None


S = "outputs/rg/prog/selftrain/"
teacher = {t["id"]: t["tries"][0]["parsed"] for t in map(json.loads, open("outputs/rg/prog/T_train/tries.jsonl"))}
tries = {}
for p in range(1, 5):
    for t in map(json.loads, open(f"{S}tries_Q_part{p}/tries.jsonl")):
        tries[t["id"]] = [pair(x["parsed"]) for x in t["tries"] if x["finish_reason"] == "stop"]
rep = collections.Counter(); rows = []
for r in map(json.loads, open("data/prog/p3_train.jsonl")):
    i, ref = r["id"], pair(r["answer"])
    target = None
    if teacher.get(i) is not None:
        rep["programs"] += 1
        got = [x for x in tries[i] if x]
        if got:
            target, n = collections.Counter(got).most_common(1)[0]
            rep["right"] += target == ref
            rep["agree with the teacher"] += target == pair(teacher[i])
            rep["given once only"] += n == 1
        else:
            rep["no pair"] += 1
            target = "(no answer)"
    rows.append({"id": i, "tries": [{"parsed": target}]})
open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in rows))
print(json.dumps(rep))
