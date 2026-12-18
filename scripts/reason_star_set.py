#!/usr/bin/env python
"""Reasoning student, self-training without hints (results/m8_audit_design.md §40 R2): from the student's own tries
on the training puzzles (reason_eval.py tries.jsonl files), keep for each puzzle with a readable teacher answer the
first try whose answer equals the teacher's; its text (the student's own [THINK] reasoning and answer) becomes the
target, written in the <think> form that reason_sft.py reads. Puzzles with no such try are reported, not trained on.

    python3 scripts/reason_star_set.py --tries a/tries.jsonl b/tries.jsonl --out outputs/reasoning/sets/star_kk.jsonl

--target majority (m8 §42, the control): the target answer is the student's own majority answer over its readable
tries (ties: the first seen) instead of the teacher's; the same puzzles (those with a teacher answer), no teacher input.

--task crypt (m8 §44): the cryptarithm training pool (data/rg/crypt_train.jsonl) and the teacher's answers parsed from
its tries (outputs/rg/crypt/T_train/tries.jsonl, the answers B1 trains on); answers are letter-to-digit mappings.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kk_build import load_tries  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", nargs="+", required=True)
    ap.add_argument("--task", choices=["kk", "crypt", "prog"], default="kk")
    ap.add_argument("--teacher", default="", help="m8 §49: the teacher's tries on the training items (Reasoning Gym "
                    "tasks; default: the cryptarithms')")
    ap.add_argument("--pool", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=["teacher", "majority"], default="teacher")
    ap.add_argument("--plain", action="store_true", help="m8 §60: an instruction-tuned student's tries (rg_pilot.py); "
                    "rows for kk_sft.py --plain-prompt (\"quiz\" = the question), and only finished replies count")
    a = ap.parse_args()
    if a.task == "kk":
        T = {k: v[0]["labels"] for k, v in load_tries(Path("outputs/kk_step2/gen"), "T").items()}
        pool = {r["id"]: r for r in map(json.loads, open(a.pool or "data/kk/step2_train.jsonl"))}
        key = tuple
        is_right = lambda parsed, r: parsed == list(r["solution"])  # noqa: E731
    else:
        from rg_common import correct as rg_correct
        T = {t["id"]: t["tries"][0]["parsed"]
             for t in map(json.loads, open(a.teacher or f"outputs/rg/{a.task}/T_train/tries.jsonl"))}
        pool = {r["id"]: r for r in map(json.loads, open(a.pool or {"crypt": "data/rg/crypt_train.jsonl",
                                                                    "prog": "data/prog/p3_train.jsonl"}[a.task]))}
        key = (lambda d: tuple(sorted(d.items()))) if a.task == "crypt" else (lambda x: x)  # noqa: E731
        is_right = lambda parsed, r: rg_correct(parsed, r)  # noqa: E731
    tries = {}
    for f in a.tries:
        for t in map(json.loads, open(f)):
            tries.setdefault(t["id"], []).extend(x for x in t["tries"] if not a.plain or x["finish_reason"] == "stop")
    rows, answered, no_try, not_reached = [], 0, [], []
    for i, r in pool.items():
        if T.get(i) is None:
            continue
        answered += 1
        if i not in tries:
            no_try.append(i)
            continue
        target = T[i]
        if a.target == "majority":
            from collections import Counter
            readable = [x["parsed"] for x in tries[i] if x["parsed"] is not None]
            if not readable:
                not_reached.append(i)
                continue
            top = Counter(key(x) for x in readable).most_common(1)[0][0]
            target = next(x for x in readable if key(x) == top)
        hit = next((x for x in tries[i] if x["parsed"] is not None and x["parsed"] == target), None)
        if hit is None:
            not_reached.append(i)
            continue
        text = hit["text"].replace("[THINK]", "<think>", 1).replace("[/THINK]", "</think>")
        q = {"quiz": r["quiz"], "names": r["names"]} if a.task == "kk" else {"quiz" if a.plain else "question": r["question"]}
        rows.append({"id": i, **q, "text": text, "correct": is_right(hit["parsed"], r),
                     "agrees with the teacher": hit["parsed"] == T[i], "tokens": hit["tokens"]})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in rows))
    rep = {"answered puzzles": answered, "kept": len(rows), "not reached": len(not_reached), "no tries": len(no_try),
           "kept with the right answer": sum(x["correct"] for x in rows), "target": a.target,
           "kept agreeing with the teacher": sum(x["agrees with the teacher"] for x in rows),
           "mean tokens": round(sum(x["tokens"] for x in rows) / max(len(rows), 1), 1),
           "longest": max((x["tokens"] for x in rows), default=0)}
    out.with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
