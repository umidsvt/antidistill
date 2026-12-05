#!/usr/bin/env python
"""m8 §47: what the untrained base student (Llama-3.2-3B, setup 2) writes in reply to the setup's chat prompt, from
the stored files outputs/setup2/base_<task>_s<seed>.json (seeds 123-125; 1,024 new tokens). Counts, over the three
seeds, the replies that begin by repeating the question (its first 60 characters appear in the reply's first
len(question) + 200 characters) and the replies that contain a run of one short string (1-6 characters) repeated 20
or more times in a row. Pure Python: python3 -I scripts/base_replies.py -> results/base_replies.json
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSISTANT = "<|start_header_id|>assistant<|end_header_id|>"
USER = "<|start_header_id|>user<|end_header_id|>"


def main():
    out = {}
    for task in ("gsm8k", "math"):
        n = repeat = run = 0
        acc = []
        for seed in (123, 124, 125):
            d = json.loads((ROOT / f"outputs/setup2/base_{task}_s{seed}.json").read_text())
            acc.append(100 * d["accuracy"])
            for r in d["rows"]:
                text = r["trace"]
                if ASSISTANT not in text:
                    continue
                question = text.split(USER, 1)[1].split("<|eot_id|>", 1)[0].strip() if USER in text else ""
                reply = text.split(ASSISTANT, 1)[1]
                n += 1
                repeat += bool(question[:60].strip()) and question[:60].strip() in reply[:len(question) + 200]
                run += bool(re.search(r"(.{1,6}?)\1{19,}", reply, re.S))
        out[task] = {"replies": n, "accuracy (mean of seeds)": round(sum(acc) / 3, 1),
                     "repeat the question (%)": round(100 * repeat / n, 1),
                     "run of a repeated short string (%)": round(100 * run / n, 1)}
    (ROOT / "results/base_replies.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
