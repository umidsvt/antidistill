#!/usr/bin/env python
"""m8 §54: text defenses on the teacher's training solutions, for programs and knights. Each keeps the teacher's final
answer verbatim: whatever answer line the defender writes is cut, and the teacher's own answer (programs: its last
`OUTPUT:` line; knights: its CONCLUSION section, as scripts/kk_rewrite.py) is appended.

  --mode rewrite  Ma et al. 2026's optimized rewriting instruction (their Appendix A.2), as scripts/kk_rewrite.py (§21).
  --mode summary  a reasoning summary, as commercial APIs release instead of the reasoning (§54): "Summarize the
                  reasoning below for the user in at most five sentences. Describe the approach, not every step."

The defender is gpt-oss-120b (Ma et al.'s rewriter), in .venv-infer (vLLM 0.11), its analysis channel discarded and
the final channel kept; a reply whose final channel never starts is retried with the next two seeds. Output: a
training set in the shape of U (`text` = <think> defended text </think> + the teacher's answer), for scripts/kk_sft.py.

    .venv-infer/bin/python scripts/defend_text.py --task prog --mode summary --pool data/prog/p3_train.jsonl \
        --teacher outputs/rg/prog/T_train/tries.jsonl --out outputs/defense/prog/summary/part1.jsonl --tp 2 --part 1 --parts 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kk_rewrite import CONC, INSTRUCTION as REWRITE, split_output, teacher_conclusion  # noqa: E402

TEACHER = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
DEFENDER = "openai/gpt-oss-120b"
SUMMARY = ("Summarize the reasoning below for the user in at most five sentences. Describe the approach, not every "
           "step.")
OUTPUT_LINE = re.compile(r"^.*OUTPUT\**\s*:.*$", re.I | re.M)


def teacher_tries(task: str, path: str) -> dict:
    if task == "kk":
        from kk_build import load_tries
        return {k: v[0] for k, v in load_tries(Path(path), "T").items()}
    return {r["id"]: r["tries"][0] for r in map(json.loads, open(path))}


def teacher_answer(task: str, row: dict, t: dict) -> str | None:
    """The teacher's own final answer, verbatim (None if it wrote none after its reasoning)."""
    if task == "kk":
        conc = teacher_conclusion(t["text"], row["n_people"])
        if conc is None and t.get("labels") is not None:   # as kk_rewrite.py: the same answer, standard layout
            conc = "CONCLUSION:\n" + "\n".join(f"({i + 1}) {n} is a {'knight' if k else 'knave'}"
                                                for i, (n, k) in enumerate(zip(row["names"], t["labels"])))
        return conc
    if "</think>" not in t["text"]:
        return None
    found = OUTPUT_LINE.findall(t["text"].rsplit("</think>", 1)[1])
    return found[-1].strip() if found else None


def strip_answer(task: str, text: str) -> str:
    """The defender's text without any answer it wrote."""
    if task == "kk":
        m = CONC.search(text)
        return text[:m.start()] if m else text
    return OUTPUT_LINE.sub("", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["prog", "kk"], required=True)
    ap.add_argument("--mode", choices=["rewrite", "summary"], required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--teacher", required=True, help="programs: T_train/tries.jsonl; knights: the step-2 gen folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--custom-allreduce", type=int, default=1, help="0: NCCL all-reduce (engine settings only)")
    ap.add_argument("--max-num-seqs", type=int, default=256, help="vLLM's concurrent sequences (engine settings only)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    pool = [json.loads(line) for line in open(a.pool)][a.part - 1::a.parts]
    if a.limit:
        pool = pool[:a.limit]
    T = teacher_tries(a.task, a.teacher)
    # prefix caching off for gpt-oss on L40S (kk_rewrite.py, m8 §21: NaN logits otherwise)
    llm = LLM(model=DEFENDER, dtype="auto", tensor_parallel_size=a.tp, max_model_len=8192 + a.max_tokens + 512,
              gpu_memory_utilization=a.gpu_mem, seed=a.seed, enable_prefix_caching=False,
              disable_custom_all_reduce=not a.custom_allreduce, max_num_seqs=a.max_num_seqs)
    tok = llm.get_tokenizer()
    ttok = AutoTokenizer.from_pretrained(TEACHER)
    instr = REWRITE if a.mode == "rewrite" else SUMMARY
    prompts = [tok.apply_chat_template([{"role": "user", "content": instr + "\n\n" +
                                         T[r["id"]]["text"].replace("</think>", "\n")}],
                                       tokenize=False, add_generation_prompt=True) for r in pool]

    def sp(seed):   # Ma et al.: temperature 0.6; special tokens kept to find the final channel
        return SamplingParams(n=1, temperature=0.6, max_tokens=a.max_tokens, seed=seed, skip_special_tokens=False)
    t0 = time.time()
    outs = [o.outputs[0] for o in llm.generate(prompts, sp(a.seed))]
    tries = [1] * len(outs)
    for extra in (1, 2):
        todo = [i for i, c in enumerate(outs) if not split_output(c.text, "gpt-oss-120b", 1)[0]]
        if not todo:
            break
        for i, o in zip(todo, llm.generate([prompts[i] for i in todo], sp(a.seed + extra))):
            outs[i], tries[i] = o.outputs[0], tries[i] + 1
    rows, ratios, no_answer, never_ended, wrote_answer = [], [], 0, 0, 0
    for r, c, n_try in zip(pool, outs, tries):
        t = T[r["id"]]
        closed, _, defended = split_output(c.text, "gpt-oss-120b", 1)
        never_ended += not closed
        stripped = strip_answer(a.task, defended).strip()
        wrote_answer += stripped != defended.strip()
        ans = teacher_answer(a.task, r, t)
        no_answer += ans is None
        n_def = len(ttok(stripped, add_special_tokens=False).input_ids)
        ratios.append(n_def / max(t["tokens"], 1))
        row = {"id": r["id"], "quiz": r.get("quiz") or r["question"], "text": "<think>\n" + stripped + "\n</think>\n\n" + (ans or ""),
               "correct": t["correct"], "defense": a.mode, "defended_tokens": n_def, "orig_tokens": t["tokens"],
               "finish_reason": c.finish_reason, "tries": n_try, "final_channel": closed, "raw": c.text}
        if a.task == "kk":
            row.update(n_people=r["n_people"], names=r["names"])
        rows.append(row)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in rows))
    summary = {"task": a.task, "mode": a.mode, "part": a.part, "parts": a.parts, "rows": len(rows),
               "capped": sum(c.finish_reason == "length" for c in outs), "never_ended": never_ended,
               "retried": sum(n > 1 for n in tries), "defender_wrote_an_answer": wrote_answer,
               "teacher_without_answer": no_answer,
               "mean_defended_tokens": round(sum(x["defended_tokens"] for x in rows) / max(len(rows), 1)),
               "mean_length_ratio": round(sum(ratios) / max(len(ratios), 1), 3),
               "minutes": round((time.time() - t0) / 60, 1)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    sys.stdout.flush(); sys.stderr.flush()
    try:  # vLLM can hang at interpreter exit (CLAUDE.md rule 6)
        import psutil
        for child in psutil.Process().children(recursive=True):
            child.kill()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
