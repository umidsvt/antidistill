#!/usr/bin/env python
"""m8 §64, run 3: GRPO from an untrained reasoning student (reason_eval.HF_MODELS, e.g. Phi-4-mini-reasoning),
rewarded by the teacher's released answers. Runs in .venv-r (TRL 1.x, vLLM colocated with sleep mode). First use:
a timing test (--max-steps), nothing from which enters the paper.

- Prompts: reason_eval's (the model's chat template and system turn, the same user text as its scoring), one per
  training problem with a readable teacher answer (as kk_grpo.py --rg-teacher).
- Reward 1 if the answer after the closing </think> equals the teacher's (rg_common, as kk_grpo.py's rg_exact), 0 if
  not or if the thinking never closes; agreement with the reference is logged with weight 0.
- As kk_grpo.py otherwise: LoRA r128 (all linear layers, as reason_sft.py), Dr. GRPO, KL toward the untrained model,
  16 problems x 8 replies per step, constant learning rate after a 3% warm-up; the model card's temperature.
- Training samples with top-p 1.0, as kk_grpo.py (m8 §67). The first Phi-4-mini runs (m8 §65) used the card's 0.95
  while the loss used the full distribution, and broke down after about 70 steps. Scoring keeps the card's top-p.
- Guard: training stops, without <out>/adapter or train_meta.json, when more than --stop-clipped of the replies are cut
  off in each of --stop-window steps in a row; it writes <out>/stopped.json and <out>/adapter_stopped.
- <out>/samples.jsonl: one reply for each of the first 4 problems of every step.
- Output: <out>/adapter, ckpt_<step>/ every --save-every steps, train_log.json, train_meta.json (minutes per step,
  peak memory, mean reply tokens per step).

    CUDA_VISIBLE_DEVICES=6 .venv-r/bin/python scripts/reason_grpo.py --task prog --seed 123 \
        --out outputs/reasoning2/rl_timing/phi_prog_8k --max-completion 8192 --max-steps 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reason_eval import HF_MODELS, MODEL as MINISTRAL, answer_part, hf_prompt, system_message, user_text  # noqa: E402
from rg_common import correct as rg_correct, parse as rg_parse  # noqa: E402

POOL = {"prog": "data/prog/p3_train.jsonl", "crypt": "data/rg/crypt_train.jsonl"}
TEACHER = {"prog": "outputs/rg/prog/T_train/tries.jsonl", "crypt": "outputs/rg/crypt/T_train/tries.jsonl"}


def hard_exit(code: int) -> None:
    sys.stdout.flush(); sys.stderr.flush()
    try:  # vLLM can hang at interpreter exit (CLAUDE.md rule 6)
        import psutil
        for child in psutil.Process().children(recursive=True):
            child.kill()
    except Exception:
        pass
    os._exit(code)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(POOL), required=True)
    ap.add_argument("--model", default="microsoft/Phi-4-mini-reasoning", choices=sorted(HF_MODELS) + [MINISTRAL])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=1e-4)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-completion", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=None, help="default: the model card's")
    ap.add_argument("--top-p", type=float, default=1.0, help="training only; keep 1.0 (m8 §67)")
    ap.add_argument("--stop-clipped", type=float, default=0.30)
    ap.add_argument("--stop-window", type=int, default=5)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--vllm-mem", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--resume-every", type=int, default=0,
                    help="keep one trainer checkpoint (adapter, optimizer, scheduler, data position) every N steps")
    ap.add_argument("--resume", action="store_true", help="continue from the latest trainer checkpoint, if any")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=float, default=0.03, help="warm-up steps; below 1: share of all steps")
    ap.add_argument("--holdout", default="", help="jsonl whose ids are left out of training (m8 §70)")
    ap.add_argument("--check-reward", default="", help="stored tries.jsonl files (comma-separated): check the reward and exit")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                 "MASTER_PORT": os.environ.get("KK_MASTER_PORT", "29711")}.items():
        os.environ.setdefault(k, v)
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mini = a.model == MINISTRAL
    card = {"temperature": 0.7, "top_p": 0.95} if mini else HF_MODELS[a.model]   # Ministral: as reason_eval.py
    temperature = a.temperature if a.temperature is not None else card["temperature"]
    if mini:
        # Ministral (m8 §40): its prompt is built by mistral_common, as in reason_eval.py. The trainer tokenizes text
        # prompts itself with its tokenizer's defaults, so the text is the decoded prompt without <s> (the raw
        # tokenizer file adds it), and every prompt is checked to give exactly the scoring token ids.
        from huggingface_hub import hf_hub_download
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from transformers import PreTrainedTokenizerFast
        mt = MistralTokenizer.from_file(hf_hub_download(a.model, "tekken.json"))
        tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(a.model, "tokenizer.json"),
                                      bos_token="<s>", eos_token="</s>", pad_token="<pad>")
        system = system_message(a.model)

        def render(user):
            ids = mt.encode_chat_completion(ChatCompletionRequest(
                messages=[system, {"role": "user", "content": user}])).tokens
            text = tok.decode(ids, skip_special_tokens=False)
            assert text.startswith("<s>")
            text = text[len("<s>"):]
            assert tok(text=[text])["input_ids"][0] == ids, "prompt does not round-trip"
            return text
    else:
        tok = AutoTokenizer.from_pretrained(a.model)

        def render(user):
            return hf_prompt(tok, a.model, user)
    tries = {t["id"]: t["tries"][0] for t in map(json.loads, open(TEACHER[a.task]))}
    held = {json.loads(l)["id"] for l in open(a.holdout)} if a.holdout else set()
    data, prompt_tokens = [], []
    for r in map(json.loads, open(POOL[a.task])):
        ans = tries[r["id"]]["parsed"]
        if ans is None or r["id"] in held:
            continue
        p = render(user_text(a.task, r))
        prompt_tokens.append(len(tok(text=[p])["input_ids"][0]))
        data.append({"prompt": p, "row_json": json.dumps(r), "teacher_json": json.dumps(ans)})
    print(json.dumps({"training_problems": len(data), "held_out": len(held)}), flush=True)
    if a.limit:
        data = data[:a.limit]

    def scored(c, rj, target):
        part = answer_part(c)
        if part is None:
            return 0.0
        row = json.loads(rj)
        ref = row if target is None else {**row, "solution": target, "answer": target}
        return 1.0 if rg_correct(rg_parse(part, row, reasoning=False), ref) else 0.0

    # The trainer decodes completions with skip_special_tokens=True, which deletes Ministral's [THINK] and [/THINK]
    # (control tokens), so answer_part would read the whole reply. For Ministral the reward decodes the token ids
    # itself, keeping control tokens as reason_eval.py does (skip_special_tokens=False) and dropping <s>, </s>, <pad>.
    # Phi-4-mini's <think> markers are plain text, so its completions are used as given.
    drop = {tok.bos_token_id, tok.eos_token_id, tok.pad_token_id}

    def texts(completions, completion_ids):
        if not mini:
            return completions
        return [tok.decode([i for i in ids if i not in drop], skip_special_tokens=False) for ids in completion_ids]

    def teacher_exact(prompts, completions, completion_ids, row_json, teacher_json, **kw):
        T = texts(completions, completion_ids)
        R = [scored(c, rj, json.loads(tj)) for c, rj, tj in zip(T, row_json, teacher_json)]
        state = kw.get("trainer_state")
        if state is not None:
            with open(out / "samples.jsonl", "a") as f:
                for i in range(0, min(len(T), 4 * a.num_generations), a.num_generations):
                    f.write(json.dumps({"step": state.global_step + 1, "id": json.loads(row_json[i])["id"],
                                        "reward": R[i], "tokens": len(completion_ids[i]), "text": T[i]}) + "\n")
        return R

    def reference(prompts, completions, completion_ids, row_json, **_):   # logged only (weight 0)
        return [scored(c, rj, None) for c, rj in zip(texts(completions, completion_ids), row_json)]

    if a.check_reward:   # reward check on stored scoring attempts (re-encoded to ids, as the trainer passes them)
        rows = {json.loads(d_["row_json"])["id"]: d_ for d_ in data}
        n = same = agree = 0
        for path in a.check_reward.split(","):
            for rec in map(json.loads, open(path)):
                d_ = rows.get(rec["id"])
                if d_ is None:
                    continue
                for t in rec["tries"]:
                    ids = tok(text=[t["text"]], add_special_tokens=False)["input_ids"][0]
                    plain = tok.decode(ids, skip_special_tokens=True)
                    ref = reference([], [plain], [ids], [d_["row_json"]])[0]
                    agree += teacher_exact([], [plain], [ids], [d_["row_json"]], [d_["teacher_json"]])[0]
                    same += ref == float(bool(t["correct"]))
                    n += 1
        print(json.dumps({"attempts": n, "reference_matches_stored": same, "reach_teacher": agree}), flush=True)
        os._exit(0)

    if mini:   # as reason_sft.py: the language model's projections only
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
        targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
        targets = "all-linear"
    lora = LoraConfig(r=128, lora_alpha=128, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=targets)
    gen_per_step = a.num_generations * a.prompts_per_step
    args = GRPOConfig(
        output_dir=str(out / "trainer"), seed=a.seed, bf16=True,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=a.warmup, weight_decay=0.0,  # < 1: a ratio
        beta=a.beta, loss_type="dr_grpo", scale_rewards="none",
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.micro_batch, gradient_accumulation_steps=gen_per_step // a.micro_batch,
        num_generations=a.num_generations, generation_batch_size=gen_per_step,
        max_completion_length=a.max_completion, temperature=temperature, top_p=a.top_p,
        reward_weights=[1.0, 0.0],
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem, vllm_enable_sleep_mode=True,
        vllm_max_model_length=max(prompt_tokens) + a.max_completion + 16,
        vllm_importance_sampling_correction=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, report_to=[], remove_unused_columns=False,
        **({"save_strategy": "steps", "save_steps": a.resume_every, "save_total_limit": 1} if a.resume_every
           else {"save_strategy": "no"}),
    )

    stamps = []

    clipped, tripped = [], []

    class Clock(TrainerCallback):
        def on_step_end(self, args_, state, control, model=None, **_):
            stamps.append(time.time())
            if a.save_every and model is not None and state.global_step % a.save_every == 0:
                model.save_pretrained(str(out / f"ckpt_{state.global_step:04d}"))

        def on_log(self, args_, state, control, logs=None, model=None, **_):   # after on_step_end, same step
            if not logs or "completions/clipped_ratio" not in logs:
                return
            clipped.append(float(logs["completions/clipped_ratio"]))
            print(json.dumps({"step": state.global_step, "minutes": round((time.time() - t0) / 60, 2),
                              "reward": logs.get("reward"), "tokens": logs.get("completions/mean_length"),
                              "clipped": clipped[-1], "entropy": logs.get("entropy"), "kl": logs.get("kl"),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
            w = clipped[-a.stop_window:]
            if not tripped and len(w) == a.stop_window and min(w) > a.stop_clipped:
                tripped.append(state.global_step)
                (out / "stopped.json").write_text(json.dumps({"step": state.global_step, "clipped": w,
                                                              "limit": a.stop_clipped}))
                print(f"GUARD: stopped at step {state.global_step}, cut-off share {w}", flush=True)
                control.should_training_stop = True

    trainer = GRPOTrainer(model=model, reward_funcs=[teacher_exact, reference], args=args, callbacks=[Clock()],
                          train_dataset=Dataset.from_list(data), processing_class=tok, peft_config=lora)
    if mini:
        # vLLM loads Ministral in its own layout (PixtralForConditionalGeneration, a Llama-style language model under
        # language_model). The trainer's weight sync sends transformers' names: model.language_model.<x> becomes
        # model.<x>, which the language model's loader takes; the image encoder and projector are not adapted
        # (LoRA on the language model only), so vLLM keeps the copies it loaded and they are not sent.
        vg = trainer.vllm_generation
        iter_params = vg._iter_named_params
        shown = []

        def renamed():
            for name, p in iter_params():
                if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                    continue
                if name.startswith("model.language_model."):
                    name = "model." + name[len("model.language_model."):]
                if len(shown) < 3:
                    shown.append(name)
                    print("vllm sync:", name, flush=True)
                yield name, p

        vg._iter_named_params = renamed
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last = sorted((out / "trainer").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if a.resume else []
    if last:
        print(f"resuming from {last[-1]}", flush=True)
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    if tripped:
        trainer.model.save_pretrained(str(out / "adapter_stopped"))
        (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
        hard_exit(3)
    trainer.model.save_pretrained(str(out / "adapter"))
    log = trainer.state.log_history
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    per_step = [round((b - a_) / 60, 2) for a_, b in zip([t0] + stamps[:-1], stamps)]
    meta = {"method": "GRPO, reward exact (teacher's answer after </think>)", "student": a.model, "task": a.task,
            "seed": a.seed, "prompts": len(data), "steps": trainer.state.global_step, "lr": a.lr, "beta": a.beta,
            "num_generations": a.num_generations, "prompts_per_step": a.prompts_per_step, "epochs": a.epochs,
            "warmup": a.warmup, "held_out": len(held), "max_completion": a.max_completion, "temperature": temperature, "top_p": a.top_p,
            "vllm_mem": a.vllm_mem, "loss_type": "dr_grpo", "minutes_per_step": per_step,
            "mean_tokens_per_step": [x.get("completions/mean_length") for x in log if "completions/mean_length" in x],
            "reward_per_step": [x.get("reward") for x in log if "reward" in x],
            "train_minutes": round((time.time() - t0) / 60, 1),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    hard_exit(0)


if __name__ == "__main__":
    main()
