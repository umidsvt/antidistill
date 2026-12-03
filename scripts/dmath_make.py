#!/usr/bin/env python
"""Hard DeepMath problems (m8 §46): DeepMath-103K (MIT licence; question, final answer, difficulty rating), by the
dataset's own rating, never by our models' results. Levels D6 = {6.0, 6.5}, D7 = {7.0, 7.5}, D8 = {8.0},
D8.5 = {8.5, 9.0, 9.5, 10.0}. Dropped: answers a guess could hit half the time (yes/no, true/false), answers the
setup's checker cannot parse, and questions whose first 60 characters match a GSM8K or MATH test problem. Rows carry
"solution" = \\boxed{final answer} for the setup's checker (scripts/rg_common.py, scripts/reason_dg_score.py).

    PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/dmath_make.py --per 100 --seed 46002 \
        --out data/dmath/pilot.jsonl
"""
import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

LEVELS = {"D6": (6.0, 6.5), "D7": (7.0, 7.5), "D8": (8.0,), "D8.5": (8.5, 9.0, 9.5, 10.0)}
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
GUESSABLE = {"yes", "no", "true", "false"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from math_verify import parse as mv_parse
    root = snapshot_download("zwhe99/DeepMath-103K", repo_type="dataset", allow_patterns=["data/*.parquet"])
    rows = []
    for f in sorted(glob.glob(root + "/data/*.parquet")):
        rows += pq.read_table(f, columns=["question", "final_answer", "difficulty", "topic"]).to_pylist()
    tests = set()
    for f in ("data/dg/math_test.jsonl", "data/dg/gsm8k_test.jsonl"):
        for line in open(f):
            r = json.loads(line)
            q = r.get("problem") or "\n".join(m["content"] for m in r.get("messages", []) if m["role"] == "user")
            tests.add(" ".join(q.split())[:60])
    pool, why = {k: [] for k in LEVELS}, Counter()
    for i, r in enumerate(rows):
        lev = next((k for k, v in LEVELS.items() if r["difficulty"] in v), None)
        if lev is None:
            continue
        ans = (r["final_answer"] or "").strip()
        if ans.lower().strip(". $") in GUESSABLE:
            why["guessable answer"] += 1; continue
        if not mv_parse("\\boxed{" + ans + "}"):
            why["answer not parsed"] += 1; continue
        if " ".join(r["question"].split())[:60] in tests:
            why["in a test set"] += 1; continue
        pool[lev].append({"id": f"dmath_{i}", "task": "dmath", "level": lev, "difficulty": r["difficulty"],
                          "topic": r["topic"], "answer": ans, "solution": "\\boxed{" + ans + "}",
                          "question": r["question"].strip() + SUFFIX})
    rng = random.Random(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for lev in LEVELS:
            for row in rng.sample(pool[lev], a.per):
                f.write(json.dumps(row) + "\n")
    print(json.dumps({"pool": {k: len(v) for k, v in pool.items()}, "dropped": dict(why), "out": a.out,
                      "most common answer (share)": {k: (Counter(x["answer"] for x in v).most_common(1)[0][0],
                                                         round(Counter(x["answer"] for x in v).most_common(1)[0][1] / len(v), 3))
                                                     for k, v in pool.items()}}))


if __name__ == "__main__":
    main()
