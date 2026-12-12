#!/usr/bin/env python
"""Reasoning student (results/m8_audit_design.md §40): score Ministral-3-3B-Reasoning-2512 (untrained, or with a LoRA
adapter later) on the knights puzzles or the cryptarithms. Runs in .venv-r (vLLM >= 0.12, transformers 5).

Prompt: the model's own system prompt (SYSTEM_PROMPT.txt, with its [THINK] template passed as a closed thinking chunk,
as the model card does), then the user turn: Xie et al.'s instruction + puzzle (knights, as kk_eval.py) or the
cryptarithm question alone (as rg_pilot.py). Sampling as the model card recommends: temperature 0.7, top-p 0.95. The
answer is read only after the last [/THINK] (no answer if the thinking never closes), with the same parsers as for the
other students (kk_pilot.parse_labels, rg_common.parse). One run at --max-tokens also gives the result at any smaller
budget: a reply that finished within B tokens is the same reply under a budget of B.

--task gsm8k|math (m8 §43): setup 2's test problems exported by scripts/dg_export_problems.py (data/dg/*.jsonl); the
user turn is the setup's system text, then the problem. This venv lacks the setup's checker, so nothing is scored
here ("scored here": false); scripts/reason_dg_score.py scores tries.jsonl with it in .venv-dg.

    CUDA_VISIBLE_DEVICES=1 .venv-r/bin/python scripts/reason_eval.py --task kk --puzzles data/kk/step2_test.jsonl \
        --out outputs/reasoning/I0_kk_s123 --max-tokens 16384
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kk_pilot import INSTRUCTION, parse_labels  # noqa: E402
from rg_common import cell_accuracy, correct as rg_correct, parse as rg_parse  # noqa: E402

MODEL = "mistralai/Ministral-3-3B-Reasoning-2512"
# m8 §53: other small reasoning models, through their Hugging Face chat templates; they think between <think> and
# </think>. System turn and sampling as each model card recommends (top_k None: not set).
HF_MODELS = {
    "HuggingFaceTB/SmolLM3-3B": {"system": "/think", "temperature": 0.6, "top_p": 0.95, "top_k": None},
    "Qwen/Qwen3-4B-Thinking-2507": {"system": None, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "microsoft/Phi-4-mini-reasoning": {"system": "Your name is Phi, an AI math expert developed by Microsoft.",
                                       "temperature": 0.8, "top_p": 0.95, "top_k": None},
}


def hf_prompt(tok, model: str, user: str) -> str:
    """The chat-template prompt of an HF_MODELS model; it may already open the thinking (Qwen3 thinking models)."""
    sys_text = HF_MODELS[model]["system"]
    msgs = ([{"role": "system", "content": sys_text}] if sys_text else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def opens_think(prompt: str) -> bool:
    return prompt.rstrip().endswith("<think>")


def system_message(model: str) -> dict:
    from huggingface_hub import hf_hub_download
    text = open(hf_hub_download(model, "SYSTEM_PROMPT.txt")).read()
    b, e = text.find("[THINK]"), text.find("[/THINK]")
    return {"role": "system", "content": [{"type": "text", "text": text[:b]},
                                          {"type": "thinking", "thinking": text[b + len("[THINK]"):e], "closed": True},
                                          {"type": "text", "text": text[e + len("[/THINK]"):]}]}


def user_text(task: str, row: dict) -> str:
    if task in ("gsm8k", "math"):
        return "\n".join(m["content"].strip() for m in row["messages"])
    return f"{INSTRUCTION}\n### Question: {row['quiz']}" if task == "kk" else row["question"]


def answer_part(text: str) -> str | None:
    """After the last [/THINK] (or </think>, m8 §53); the whole reply if it never opens the thinking (an answers-only
    student, m8 §42 fix); None if the thinking opens and never closes."""
    for close in ("[/THINK]", "</think>"):
        if close in text:
            return text.rsplit(close, 1)[1]
    return None if ("[THINK]" in text or "<think>" in text) else text


def score(task: str, row: dict, text: str):
    part = answer_part(text)
    if part is None:
        return None, False, 0.0
    if task in ("gsm8k", "math", "dmath"):   # scored later with the setup's checker (reason_dg_score.py)
        return part, False, 0.0
    if task == "kk":
        lab = parse_labels(part, row["names"], reasoning=False)
        sol = list(row["solution"])
        cells = 0.0 if lab is None else sum(a == b for a, b in zip(lab, sol)) / len(sol)
        return lab, lab == sol, cells
    p = rg_parse(part, row, reasoning=False)
    return p, rg_correct(p, row), cell_accuracy(p, row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["kk", "crypt", "gsm8k", "math", "zebra", "prog", "dmath"], required=True)
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=None, help="default: 0.7 (Ministral) or the model card's")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budgets", default="4096,8192", help="also report these smaller token budgets")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(line) for line in open(a.puzzles)]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(enable_lora=True, max_lora_rank=128) if a.adapter else {}
    hf = a.model in HF_MODELS
    card = HF_MODELS.get(a.model, {"temperature": 0.7, "top_p": 0.95, "top_k": None})
    a.temperature = card["temperature"] if a.temperature is None else a.temperature
    a.top_p = card["top_p"] if a.top_p is None else a.top_p
    if hf:
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_tokens + 2048, gpu_memory_utilization=0.88,
                  seed=a.seed, **kw)
    else:
        llm = LLM(model=a.model, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
                  max_model_len=a.max_tokens + 2048, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0},
                  seed=a.seed, **kw)
    lora = None
    if a.adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("student", 1, a.adapter)
    extra = {"top_k": card["top_k"]} if card.get("top_k") else {}
    sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed,
                        skip_special_tokens=False, **extra)
    t0 = time.time()
    prefix = ""
    if hf:   # the stored text always starts with <think> when the prompt opened it, so later scripts see one form
        tok = llm.get_tokenizer()
        prompts = [hf_prompt(tok, a.model, user_text(a.task, r)) for r in rows]
        prefix = "<think>\n" if opens_think(prompts[0]) else ""
        outs = llm.generate(prompts, sp, lora_request=lora)
    else:
        system = system_message(a.model)
        convs = [[system, {"role": "user", "content": user_text(a.task, r)}] for r in rows]
        outs = llm.chat(convs, sp, lora_request=lora)
    budgets = [int(x) for x in a.budgets.split(",") if x] + [a.max_tokens]
    group = (lambda r: str(r["n_people"])) if a.task == "kk" else (lambda r: str(r.get("level", "all")))
    per = defaultdict(lambda: defaultdict(float))
    with (out / "tries.jsonl").open("w") as f:
        for r, o in zip(rows, outs):
            recs = []
            for c in o.outputs:
                text = prefix + c.text
                parsed, ok, cells = score(a.task, r, text)
                n_tok = len(c.token_ids)
                s = per[group(r)]
                s["tries"] += 1; s["readable"] += parsed is not None; s["cells"] += cells
                s["thinking closed"] += "[/THINK]" in text or "</think>" in text; s["tokens"] += n_tok
                for b in budgets:
                    s[f"correct@{b}"] += ok and n_tok <= b and c.finish_reason == "stop"
                recs.append({"text": text, "parsed": parsed, "correct": ok, "tokens": n_tok,
                             "finish_reason": c.finish_reason})
            per[group(r)]["puzzles"] += 1
            per[group(r)]["solved once"] += any(x["correct"] for x in recs)
            f.write(json.dumps({"id": r["id"], "tries": recs}) + "\n")
    tot = defaultdict(float)
    for s in per.values():
        for k, v in s.items():
            tot[k] += v
    def summ(s):
        n = s["tries"]
        d = {"puzzles": int(s["puzzles"]), "readable": round(s["readable"] / n, 4),
             "cell accuracy": round(s["cells"] / n, 4), "thinking closed": round(s["thinking closed"] / n, 4),
             "mean tokens": round(s["tokens"] / n, 1), "solved at least once": round(s["solved once"] / s["puzzles"], 4)}
        for b in budgets:
            d[f"solve rate @{b}"] = round(s[f"correct@{b}"] / n, 4)
        return d
    summary = {"model": a.model, "adapter": a.adapter or None, "task": a.task, "puzzles_file": a.puzzles,
               "scored here": a.task in ("kk", "crypt"), "k": a.k, "max_tokens": a.max_tokens,
               "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "all": summ(tot),
               "by group": {g: summ(s) for g, s in sorted(per.items())}, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    try:  # stop the engine's processes before exiting (CLAUDE.md rule 6)
        import psutil
        for child in psutil.Process().children(recursive=True):
            child.kill()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
