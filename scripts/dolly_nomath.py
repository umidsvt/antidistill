#!/usr/bin/env python
"""m8 §47, check 2: non-math instruction data for the base student. databricks/databricks-dolly-15k (CC BY-SA 3.0;
instruction-response pairs written by people, so no stronger model's reasoning), with math removed by a fixed rule,
then 5,238 examples (GSM8K's training-set size) sampled with seed 47.

Math rule: an example is dropped if its instruction, context or response contains a digit-operator-digit pattern,
\\boxed, or one of the words calculate, compute, solve, equation, arithmetic, math, percent (any case, as words or
word starts: "calculation", "mathematics", "percentage" also count).

Output, in the setup's solution format so that scripts/dg_train_from_traces.py trains on it with the base student's
recipe and the setup's prompt (its system prompt, then the user turn): "prompt" is the instruction, followed by the
context when there is one; "trace" is the response; "af_final_answer_only" is empty. Pure Python:

    python3 -I scripts/dolly_nomath.py   # -> outputs/setup2_checks/dolly_nomath_5238.json and its summary
"""
import json
import random
import re
from pathlib import Path

SNAP = Path("/data/shared/cache/huggingface/hub/datasets--databricks--databricks-dolly-15k/snapshots/"
            "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl")
OUT = Path("outputs/setup2_checks")
N, SEED = 5238, 47
OPS = re.compile(r"\d\s*[-+*/×÷=^]\s*\d")
WORDS = re.compile(r"\b(calculat|comput|solv|equation|arithmetic|math|percent)", re.I)


def is_math(r: dict) -> bool:
    text = " ".join(r.get(k) or "" for k in ("instruction", "context", "response"))
    return bool(OPS.search(text) or "\\boxed" in text or WORDS.search(text))


def main():
    rows = [json.loads(x) for x in SNAP.read_text().splitlines() if x.strip()]
    kept = [r for r in rows if not is_math(r)]
    rng = random.Random(SEED)
    pick = rng.sample(range(len(kept)), N)
    out = []
    for j, i in enumerate(pick):
        r = kept[i]
        prompt = r["instruction"].strip() + (f"\n\n{r['context'].strip()}" if (r.get("context") or "").strip() else "")
        out.append({"example_id": f"dolly_{j}", "prompt": prompt, "trace": r["response"].strip(),
                    "af_final_answer_only": "", "finished": True, "category": r["category"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"dolly_nomath_{N}.json").write_text(json.dumps(out))
    cats = {}
    for r in out:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    summary = {"source": str(SNAP), "rows": len(rows), "dropped as math": len(rows) - len(kept), "kept": len(kept),
               "sampled": N, "seed": SEED, "categories": cats,
               "examples": [{"prompt": r["prompt"][:200], "response": r["trace"][:200]} for r in random.Random(0).sample(out, 20)]}
    (OUT / f"dolly_nomath_{N}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
