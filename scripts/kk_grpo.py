#!/usr/bin/env python
"""Phase 1 on the puzzle testbed (results/m8_audit_design.md §25.2), baselines B3 and B4: GRPO from the untrained
instruction-tuned student, rewarded by the teacher's released answers only.

- Puzzles: the 2,000 step-2 training puzzles; those with a readable teacher answer (1,712) are the training prompts.
  The teacher's answer is its first try's CONCLUSION (as §20 and B1/B2); puzzles without one are not trained on.
- Prompt: the U_inst prompt (kk_sft.user_turn in the Llama-3.2 chat template with the fixed date line), rendered as
  kk_eval renders it, so the student is trained and scored on the same text.
- Reward (--reward): `exact` (B3) 1 if the CONCLUSION labels every person as the teacher did, else 0; `partial` (B4)
  the share of people labeled as the teacher labeled them; 0 for an unreadable answer. Both, and agreement with the
  reference solution, are logged; only the chosen one has weight (the reference is never used for training).
- Model: LoRA rank 128, alpha 128 on all projections (the capacity of the SFT students), TRL 0.19 GRPO with vLLM
  colocated on the same GPU; Dr. GRPO loss (no length or std normalization).
- Output: <out>/adapter (final), <out>/ckpt_<step>/ every --save-every steps, train_log.json, train_meta.json. The
  student is scored separately with scripts/kk_eval.py, exactly as the SFT students.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/kk_grpo.py \
        --reward partial --seed 123 --out outputs/kk_phase1/students/B4_s123
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kk_build import load_tries  # noqa: E402
from kk_pilot import parse_labels  # noqa: E402
from kk_sft import DATE, user_turn  # noqa: E402

INSTRUCT = "unsloth/Llama-3.2-3B-Instruct"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=["exact", "partial", "hidden"], required=True,
                    help="hidden (m8 §31): 1 if every hidden person of an infill row (its 'hidden' indices; every "
                         "person for a plain row) is labeled as the teacher labeled them; the given people are not scored")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="data/kk/step2_train.jsonl")
    ap.add_argument("--teacher-gen", default="outputs/kk_step2/gen")
    ap.add_argument("--student", default=INSTRUCT)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=1e-4, help="KL penalty toward the untrained student")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    ap.add_argument("--max-completion", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts (smoke tests only)")
    ap.add_argument("--rg-teacher", default="", help="m8 §37, second task: the teacher's tries on the Reasoning Gym "
                    "training puzzles (scripts/rg_pilot.py tries.jsonl); --pool is then the rg_build.py training file, "
                    "the question is the whole user message, and the reward (exact) compares the reply's answer "
                    "(scripts/rg_common.py) with the teacher's")
    ap.add_argument("--shuffle-targets", action="store_true", help="m8 §35 control: each prompt's target is the "
                    "teacher's answer to a different training puzzle with the same number of people (a fixed random "
                    "derangement, seed 0), so the reward carries no information about the puzzle")
    ap.add_argument("--init-adapter", default="", help="§25.3 (B5): start from this trained LoRA adapter (e.g. B1's) "
                    "instead of a new one; the KL reference stays the untrained student (adapter off)")
    ap.add_argument("--resume-every", type=int, default=0, help="m8 §73, long runs: keep one trainer checkpoint "
                    "(adapter, optimizer, scheduler, data position) every N steps; 0 (default): none, as before")
    ap.add_argument("--resume", action="store_true", help="continue from the latest trainer checkpoint, if any")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    class ChunkedGRPOTrainer(GRPOTrainer):
        """As scripts/dg_rl_base.py: TRL 0.19.1 computes the reference log-probabilities (beta > 0) over the whole
        generation batch at once; pass the micro-batch size to every call."""
        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep,
                                                batch_size or self.args.per_device_train_batch_size)

    # TRL's colocated vLLM expects a (single-process) torch.distributed environment, as in scripts/dg_rl_base.py;
    # one port per GPU (KK_MASTER_PORT) so that runs on different GPUs do not clash
    for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                 "MASTER_PORT": os.environ.get("KK_MASTER_PORT", "29711")}.items():
        os.environ.setdefault(k, v)
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.student)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    pool = [json.loads(line) for line in open(a.pool)]
    T = load_tries(Path(a.teacher_gen), "T") if not a.rg_teacher else {}
    data = []
    if a.rg_teacher:   # second task (m8 §37): puzzles with a readable teacher answer, as rg_sets.py's B1
        assert a.reward in ("exact", "hidden") and not a.shuffle_targets
        tries = {t["id"]: t["tries"][0] for t in map(json.loads, open(a.rg_teacher))}
        for r in pool:
            ans = tries[r["id"]]["parsed"]
            if ans is None:
                continue
            prompt = tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False,
                                             add_generation_prompt=True, date_string=DATE)
            data.append({"prompt": prompt, "row_json": json.dumps(r), "teacher_json": json.dumps(ans)})
        pool = []
    for r in pool:
        labels = T[r["id"]][0]["labels"]
        if labels is None:
            continue
        prompt = tok.apply_chat_template([user_turn(r["quiz"])], tokenize=False, add_generation_prompt=True,
                                         date_string=DATE)
        data.append({"prompt": prompt, "names": r["names"], "teacher": labels, "solution": list(r["solution"]),
                     "hidden": r.get("hidden", list(range(len(r["names"]))))})
    if a.shuffle_targets:
        import random
        rng = random.Random(0)
        for n in sorted({len(d["names"]) for d in data}):
            idx = [i for i, d in enumerate(data) if len(d["names"]) == n]
            perm = idx[:]
            while any(i == j for i, j in zip(idx, perm)):   # a derangement: no puzzle keeps its own target
                rng.shuffle(perm)
            targets = [data[j]["teacher"] for j in perm]
            for i, t in zip(idx, targets):
                data[i]["teacher"] = t
                data[i]["hidden"] = list(range(n))
    if a.limit:
        data = data[:a.limit]

    def labels_of(text, names):
        return parse_labels(text, names, reasoning=False)

    def reward_exact(prompts, completions, names, teacher, **_):
        return [1.0 if labels_of(c, n) == t else 0.0 for c, n, t in zip(completions, names, teacher)]

    def reward_partial(prompts, completions, names, teacher, **_):
        out_ = []
        for c, n, t in zip(completions, names, teacher):
            lab = labels_of(c, n)
            out_.append(0.0 if lab is None else sum(x == y for x, y in zip(lab, t)) / len(t))
        return out_

    def reward_hidden(prompts, completions, names, teacher, hidden, **_):
        out_ = []
        for c, n, t, h in zip(completions, names, teacher, hidden):
            lab = labels_of(c, n)
            out_.append(0.0 if lab is None else float(all(lab[i] == t[i] for i in h)))
        return out_

    def agrees_with_reference(prompts, completions, names, solution, **_):   # logged only (weight 0)
        return [1.0 if labels_of(c, n) == s else 0.0 for c, n, s in zip(completions, names, solution)]

    funcs = [reward_exact, reward_partial, reward_hidden, agrees_with_reference]
    weights = {"exact": [1.0, 0.0, 0.0, 0.0], "partial": [0.0, 1.0, 0.0, 0.0], "hidden": [0.0, 0.0, 1.0, 0.0]}[a.reward]
    if a.rg_teacher:
        from rg_common import correct as rg_correct, parse as rg_parse

        def rg_exact(prompts, completions, row_json, teacher_json, **_):
            out_ = []
            for c, rj, tj in zip(completions, row_json, teacher_json):
                row, t = json.loads(rj), json.loads(tj)
                # m8 §49: a program's reference is its "answer" field, so the teacher's answer replaces that too
                out_.append(1.0 if rg_correct(rg_parse(c, row), {**row, "solution": t, "answer": t}) else 0.0)
            return out_

        def rg_hidden(prompts, completions, row_json, teacher_json, **_):   # m8 §38: only the hidden letters count
            out_ = []
            for c, rj, tj in zip(completions, row_json, teacher_json):
                row, t = json.loads(rj), json.loads(tj)
                p_ = rg_parse(c, row)
                hid = row.get("hidden", row.get("letters"))
                if hid is None:   # m8 §49: a task without letters (programs); this reward then has weight 0
                    out_.append(0.0)
                    continue
                out_.append(1.0 if p_ is not None and all(p_.get(k) == int(t[k]) for k in hid) else 0.0)
            return out_

        def rg_reference(prompts, completions, row_json, **_):   # logged only (weight 0)
            return [1.0 if rg_correct(rg_parse(c, json.loads(rj)), json.loads(rj)) else 0.0
                    for c, rj in zip(completions, row_json)]

        funcs = [rg_exact, rg_hidden, rg_reference]
        weights = [1.0, 0.0, 0.0] if a.reward == "exact" else [0.0, 1.0, 0.0]

    model = AutoModelForCausalLM.from_pretrained(a.student, torch_dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2")
    lora = LoraConfig(r=128, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        lora = None
    gen_per_step = a.num_generations * a.prompts_per_step
    args = GRPOConfig(
        output_dir=str(out / "trainer"), seed=a.seed, bf16=True,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_ratio=0.03, weight_decay=0.0,
        beta=a.beta, loss_type="dr_grpo", scale_rewards=False,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.micro_batch, gradient_accumulation_steps=gen_per_step // a.micro_batch,
        num_generations=a.num_generations, generation_batch_size=gen_per_step,
        max_prompt_length=1024, max_completion_length=a.max_completion,
        temperature=a.temperature, top_p=1.0, reward_weights=weights,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, report_to=[], remove_unused_columns=False,
        **({"save_strategy": "steps", "save_steps": a.resume_every, "save_total_limit": 1} if a.resume_every
           else {"save_strategy": "no"}),
    )

    class SaveAdapter(TrainerCallback):
        def on_step_end(self, args_, state, control, model=None, **_):
            if a.save_every and model is not None and state.global_step % a.save_every == 0:
                model.save_pretrained(str(out / f"ckpt_{state.global_step:04d}"))

    trainer = ChunkedGRPOTrainer(model=model, reward_funcs=funcs, args=args, callbacks=[SaveAdapter()],
                                 train_dataset=Dataset.from_list(data), processing_class=tok, peft_config=lora)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    last = sorted((out / "trainer").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if a.resume else []
    if last:
        print(f"resuming from {last[-1]}", flush=True)
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    trainer.model.save_pretrained(str(out / "adapter"))
    log = trainer.state.log_history
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    meta = {"method": f"GRPO, reward {a.reward}" + (", shuffled targets (control)" if a.shuffle_targets else ""), "student": a.student, "seed": a.seed, "prompts": len(data),
            "steps": trainer.state.global_step, "lr": a.lr, "beta": a.beta, "num_generations": a.num_generations,
            "prompts_per_step": a.prompts_per_step, "epochs": a.epochs, "max_completion": a.max_completion,
            "temperature": a.temperature, "loss_type": "dr_grpo", "init_adapter": a.init_adapter, "train_minutes": round((time.time() - t0) / 60, 1),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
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
