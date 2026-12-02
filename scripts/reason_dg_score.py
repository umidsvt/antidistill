#!/usr/bin/env python
"""Score the reasoning student's GSM8K / MATH replies (scripts/reason_eval.py --task gsm8k|math, tries.jsonl) with
setup 2's checker (clean_sweep.eval.correctness.check_trace_correctness), m8 §43. The answer is read as in
reason_eval.py: after the last [/THINK]; the whole reply if it never opens [THINK]; no answer if the thinking never
closes (no answer forcing, unlike the setup's students: this student has its own end of thinking). A reply counts at
budget B if it finished by itself within B tokens. Writes <dir>/summary_scored.json and <dir>/scored.jsonl.

    PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/reason_dg_score.py \
        --problems data/dg/math_test.jsonl --dir outputs/reasoning/I0_math_s123
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def answer_part(text: str):
    if "[/THINK]" in text:
        return text.rsplit("[/THINK]", 1)[1]
    return None if "[THINK]" in text else text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--dir", nargs="+", required=True, help="one or more reason_eval output dirs (parts of one run)")
    ap.add_argument("--out", default="", help="default: the first --dir")
    ap.add_argument("--budgets", default="4096,8192,16384")
    a = ap.parse_args()
    from clean_sweep.eval.correctness import check_trace_correctness
    probs = {r["id"]: r for r in map(json.loads, open(a.problems))}
    budgets = [int(b) for b in a.budgets.split(",")]
    out = Path(a.out or a.dir[0])
    per = defaultdict(lambda: defaultdict(float))
    seen = set()
    with (out / "scored.jsonl").open("w") as f:
        for d in a.dir:
            for line in open(Path(d) / "tries.jsonl"):
                r = json.loads(line)
                assert r["id"] not in seen, r["id"]
                seen.add(r["id"])
                p = probs[r["id"]]
                recs = []
                for t in r["tries"]:
                    part = answer_part(t["text"])
                    res = check_trace_correctness(part, p["solution"]) if part is not None else {"correct": False, "extracted_answer": None}
                    ok = bool(res["correct"])
                    for g in {"all", str(p.get("level", "all"))}:   # GSM8K has no level: count each reply once
                        s = per[g]
                        s["tries"] += 1; s["readable"] += part is not None; s["tokens"] += t["tokens"]
                        for b in budgets:
                            s[f"correct@{b}"] += ok and t["tokens"] <= b and t["finish_reason"] == "stop"
                    recs.append({"correct": ok, "answer": res.get("extracted_answer"), "tokens": t["tokens"],
                                 "finish_reason": t["finish_reason"]})
                f.write(json.dumps({"id": r["id"], "tries": recs}) + "\n")
    missing = set(probs) - seen
    def summ(s):
        n = s["tries"]
        d = {"tries": int(n), "readable": round(s["readable"] / n, 4), "mean tokens": round(s["tokens"] / n, 1)}
        d.update({f"solve rate @{b}": round(s[f"correct@{b}"] / n, 4) for b in budgets})
        return d
    summary = {"problems": a.problems, "dirs": a.dir, "missing problems": len(missing), "all": summ(per["all"]),
               "by level": {g: summ(s) for g, s in sorted(per.items()) if g != "all"}}
    (out / "summary_scored.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("missing problems", "all")}))


if __name__ == "__main__":
    main()
