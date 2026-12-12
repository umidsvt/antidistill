#!/usr/bin/env python
"""m8 §53 pilot rule: a task gives a candidate room for a gap if it solves <= teacher - 15 points and its thinking
closes on >= 80% of replies; the candidate with room on the most tasks is chosen, ties to the smallest model.
    python3 -I scripts/reason2_choose.py outputs/reasoning2/pilot
"""
import json
import sys
from pathlib import Path

TEACHER = {"kk": 71.8, "crypt": 77.4, "prog": 91.6}
SIZE = {"smollm3": 3.08, "qwen3think": 4.02, "phi4mr": 3.84}   # billions of parameters (Hub metadata)
root = Path(sys.argv[1])
table, rooms = {}, {}
for c in SIZE:
    table[c], rooms[c] = {}, []
    for t, tch in TEACHER.items():
        d = json.load(open(root / f"{c}_{t}" / "summary.json"))["all"]
        acc, closed = 100 * d["solve rate @16384"], 100 * d["thinking closed"]
        room = acc <= tch - 15 and closed >= 80
        table[c][t] = {"solve": round(acc, 1), "thinking closed": round(closed, 1), "readable": round(100 * d["readable"], 1),
                       "mean tokens": d["mean tokens"], "@8192": round(100 * d["solve rate @8192"], 1),
                       "@4096": round(100 * d["solve rate @4096"], 1), "room": room}
        if room:
            rooms[c].append(t)
best = max(len(v) for v in rooms.values())
choice = None if best == 0 else min((c for c in SIZE if len(rooms[c]) == best), key=SIZE.get)
res = {"rule": "room: solve <= teacher - 15 and thinking closed >= 80%; most tasks with room, ties to the smallest",
       "teacher": TEACHER, "table": table, "rooms": rooms, "chosen": choice,
       "tasks": None if choice is None else [t for t in ("prog", "kk", "crypt") if t in rooms[choice]]}
(root / "choice.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
