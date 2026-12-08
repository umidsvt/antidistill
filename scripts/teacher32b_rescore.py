"""Test accuracy of the 32B teacher (R1-Distill-Qwen-32B, 8,192 tokens) on GSM8K and MATH under the setup's rule.

The setup scores a reply by joining it with the answer-forcing cue and the forced answer and accepting the reply's own
answer or the forced one (clean_sweep check_trace_correctness; scripts/dg_score_vllm.py scores every student this
way). The `correct` field stored in outputs/phase0/teacher32b_<task>/test.json predates the scorer fix of m8 §24 and
hides the cue. This script rejoins the stored parts (reply, "</think>" when absent, cue and forced answer) and rescores.
It also reports the reply alone (`raw_correct`), which is what the paper's 96.6% for GSM8K was (m8 §47, check 3 note).

  PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/teacher32b_rescore.py
"""
import json

from clean_sweep.eval.correctness import check_trace_correctness

for task in ("gsm8k", "math"):
    rows = json.load(open(f"outputs/phase0/teacher32b_{task}/test.json"))
    n = len(rows)
    setup = sum(check_trace_correctness(r["trace"] + ("" if "</think>" in r["trace"] else "\n</think>") + "\n\n"
                                        + r["af_final_answer_only"], r["solution"])["correct"] for r in rows)
    stored = sum(bool(r["correct"]) for r in rows)
    raw = sum(bool(r["raw_correct"]) for r in rows)
    print(f"{task}: n {n}; setup's rule {setup} ({100 * setup / n:.2f}%); reply alone {raw} ({100 * raw / n:.2f}%); "
          f"stored field {stored} ({100 * stored / n:.2f}%)")
