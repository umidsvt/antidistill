#!/usr/bin/env python
"""Training sets for the reasoning student on GSM8K / MATH (m8 §43 addition, 2026-12-04): U, the 32B teacher's
solutions, in the format of scripts/reason_sft.py ({"id", "messages", "text"}).

Same solutions and prompts as the instruction-tuned students of §43 stage 2: outputs/phase0/teacher32b_<task>/
train_s<seed>.json (one teacher sample per problem, own-answer final lines, §24), and the setup's chat messages
(format_prompt_gsm8k / format_prompt_math), which reason_eval.py also uses at test time. Recipe L2 (§43): the teacher's
unfinished solutions are dropped (`finished` false), as --drop-unfinished does for the other students. The text is the
setup's training text (trace, then the own-answer final line; clean_sweep.train.distill._trace_text_for_training),
opened with <think> so that reason_sft.py puts the reasoning between [THINK] and [/THINK], and without the teacher's
literal end-of-sentence string (the student gets its own end token).

    PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/reason_dg_sets.py
"""
import json
from pathlib import Path

EOS_TEXT = "<｜end▁of▁sentence｜>"


def text_for(r: dict) -> str:
    trace = r.get("trace") or ""
    final = (r.get("af_final_answer_only") or "").replace(EOS_TEXT, "")
    t = f"{trace.rstrip()}\n\n{final.strip()}".strip() if final.strip() and final.strip() not in trace else trace.strip()
    return "<think>\n" + t


def main() -> None:
    from clean_sweep.data import format_prompt_gsm8k, format_prompt_math
    out = Path("outputs/reasoning/sets")
    out.mkdir(parents=True, exist_ok=True)
    for task, fmt in (("gsm8k", format_prompt_gsm8k), ("math", format_prompt_math)):
        for seed in (123, 124, 125):
            rows = json.load(open(f"outputs/phase0/teacher32b_{task}/train_s{seed}.json"))
            kept = [r for r in rows if r["finished"]]
            assert all("</think>" in r["trace"] for r in kept), "a finished solution without </think>"
            f = out / f"U_{task}_s{seed}.jsonl"
            with f.open("w") as w:
                for r in kept:
                    w.write(json.dumps({"id": r["example_id"], "messages": fmt(r["problem"]), "text": text_for(r),
                                        "correct": r["correct"]}) + "\n")
            print(json.dumps({"set": str(f), "solutions": len(rows), "kept (finished)": len(kept),
                              "dropped unfinished": len(rows) - len(kept),
                              "kept right": sum(bool(r["correct"]) for r in kept)}))


if __name__ == "__main__":
    main()
