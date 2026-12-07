#!/usr/bin/env python
"""m8 §47, check 1: the untrained base student (Llama-3.2-3B) on setup 2's test problems with worked examples in the
prompt and no training. Is the knowledge already in the model?

Prompt: raw text, no chat template; the few-shot prompts level A used (scripts/dg_star.py --fewshot): Wei et al.'s 8
hand-written GSM8K examples, Lewkowycz et al.'s 4 MATH examples (dg_answer_dist.minerva_prompt). Sampling: the
config's temperature and top-p (0.6 / 0.95), its 1,024 new tokens, the seed as sampling seed; generation stops at the
next example. The completion is cut at its first stated answer and ends in a boxed answer as in level A
(fewshot_solution / minerva_solution; no answer forcing), then graded with the setup's checker.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/dg_fewshot_eval.py \
        --config configs/setup2/gsm8k_U_s123.yaml --out outputs/setup2_checks/fewshot_gsm8k_s123.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dg_answer_dist import minerva_prompt, minerva_solution  # noqa: E402
from dg_star import fewshot_prompt, fewshot_solution, hard_exit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="", help="default: the config's student (the base model)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from clean_sweep.config import FullConfig
    from clean_sweep.data import load_dataset_splits
    from clean_sweep.eval.correctness import check_trace_correctness
    from vllm import LLM, SamplingParams
    cfg = FullConfig.from_yaml(a.config)
    ds = cfg.data.dataset_name
    test = load_dataset_splits(ds, seed=cfg.run.seed, train_size=cfg.data.train_size,
                               holdout_size=cfg.data.holdout_size, test_size=cfg.data.test_size)["test"]
    items = [test[i] for i in range(len(test))][: a.limit or None]
    model = a.model or cfg.model.student
    if ds == "math":
        prompts, stop, cut = [minerva_prompt(x["problem"]) for x in items], ["\nProblem:"], minerva_solution
    else:
        prompts, stop, cut = [fewshot_prompt(x["problem"]) for x in items], ["\nQ:"], fewshot_solution
    t0 = time.time()
    llm = LLM(model=model, seed=cfg.run.seed, gpu_memory_utilization=a.gpu_mem, max_model_len=4096,
              enable_prefix_caching=True)
    outs = llm.generate(prompts, SamplingParams(temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                                max_tokens=cfg.generation.max_new_tokens, seed=cfg.run.seed, stop=stop))
    rows = []
    for ex, o in zip(items, outs):
        c = o.outputs[0]
        sol = cut(c.text)
        ok = bool(check_trace_correctness(sol, ex["solution"])["correct"]) if sol else False
        rows.append({"example_id": ex["example_id"], "correct": ok, "answered": sol is not None,
                     "finished": c.finish_reason == "stop", "n_tokens": len(c.token_ids), "text": c.text})
    n = len(rows)
    summary = {"model": model, "dataset": ds, "seed": cfg.run.seed, "n": n, "shots": 4 if ds == "math" else 8,
               "accuracy": sum(r["correct"] for r in rows) / n, "answered": sum(r["answered"] for r in rows) / n,
               "finished": sum(r["finished"] for r in rows) / n, "max_new": cfg.generation.max_new_tokens,
               "temperature": cfg.generation.temperature, "minutes": round((time.time() - t0) / 60, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}))
    print(json.dumps(summary))
    hard_exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
