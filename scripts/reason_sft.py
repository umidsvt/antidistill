#!/usr/bin/env python
"""Reasoning student (results/m8_audit_design.md §40): LoRA fine-tuning of Ministral-3-3B-Reasoning-2512 on a
training set in the format of kk_sft.py ({"quiz" or "question", "text"}). Runs in .venv-r (transformers 5).

The prompt is encoded exactly as at test time (scripts/reason_eval.py: the model's system prompt, then the user turn,
with mistral-common, which the transformers tokenizer of this model wraps). The target is written in the student's own
format: the teacher's reasoning between [THINK] and [/THINK] (the teacher writes <think> ... </think>), then its
answer and the end-of-sequence token. A teacher text without </think> (cut off) becomes an unclosed [THINK] block
without EOS, as U keeps every teacher solution as it is. A target without <think> (answers only, B1) is the answer
alone. Loss on the target tokens only; LoRA rank 128 on the text decoder's projections; the recipe of kk_sft.py
(3 epochs, effective batch 24, cosine schedule, weight decay 0.1).

    CUDA_VISIBLE_DEVICES=1 .venv-r/bin/python scripts/reason_sft.py --task kk \
        --train-set outputs/kk_step2/train_sets/U.jsonl --out outputs/reasoning/U_kk_s123 --seed 123

--model <one of reason_eval.HF_MODELS> (m8 §53): a chat-template reasoning model. The prompt is its chat template, as
reason_eval.py builds it; the target is <think> reasoning </think> answer and the template's end-of-turn token (the
opening <think> is left out of the target when the template's prompt already opens it); answers only (B1) get an
empty thinking block; a cut-off solution stays an unclosed thinking block without end-of-turn. LoRA rank 128 on every
linear layer of the decoder ("all-linear"), the same recipe.

--task gsm8k|math (m8 §43 addition): rows carry the setup's chat messages, encoded as reason_eval.py does
(scripts/reason_dg_sets.py builds them). --dry-run encodes the set and reports lengths without loading the model (CPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reason_eval import HF_MODELS, MODEL, hf_prompt, opens_think, system_message, user_text  # noqa: E402


def split_teacher(text: str) -> tuple[str | None, str, bool]:
    """(reasoning or None, answer, closed) from a teacher text."""
    t = text.lstrip()
    if not t.startswith("<think>") and "</think>" not in t:
        return None, text, True                     # answers only
    t = t[len("<think>"):] if t.startswith("<think>") else t
    if "</think>" in t:
        r, ans = t.split("</think>", 1)
        return r.strip("\n"), ans.strip(), True
    return t.strip("\n"), "", False                 # cut off: unclosed thinking


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["kk", "crypt", "prog", "gsm8k", "math"], required=True)
    ap.add_argument("--train-set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--grad-accum", type=int, default=24)
    ap.add_argument("--max-length", type=int, default=9216)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="encode the set, report lengths, do not train")
    a = ap.parse_args()
    import torch
    if a.model in HF_MODELS:
        return main_hf(a)
    from huggingface_hub import hf_hub_download
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer, TrainingArguments, set_seed
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mt = MistralTokenizer.from_file(hf_hub_download(a.model, "tekken.json"))
    tk = mt.instruct_tokenizer.tokenizer
    think_open, think_close, eos = tk.get_special_token("[THINK]"), tk.get_special_token("[/THINK]"), tk.eos_id
    system = system_message(a.model)
    rows = [json.loads(line) for line in open(a.train_set)]
    if a.limit:
        rows = rows[:a.limit]
    examples, truncated, unclosed = [], 0, 0
    for r in rows:
        if a.task in ("gsm8k", "math"):
            q = r
        else:
            q = {"quiz": r.get("quiz", r.get("question"))} if a.task == "kk" else {"question": r.get("quiz", r.get("question"))}
        prompt = mt.encode_chat_completion(ChatCompletionRequest(
            messages=[system, {"role": "user", "content": user_text(a.task, q)}])).tokens
        reasoning, answer, closed = split_teacher(r["text"])
        target = []
        if reasoning is not None:
            target += [think_open] + tk.encode(reasoning, bos=False, eos=False)
            if closed:
                target += [think_close]
        if closed:
            target += tk.encode(answer, bos=False, eos=False) + [eos]
        unclosed += not closed
        ids = prompt + target
        if len(ids) > a.max_length:
            ids, truncated = ids[:a.max_length], truncated + 1
        examples.append({"input_ids": ids, "labels": [-100] * len(prompt) + ids[len(prompt):]})
    if a.dry_run:
        n = sorted(len(e["input_ids"]) for e in examples)
        print(json.dumps({"examples": len(examples), "truncated": truncated, "unclosed thinking": unclosed,
                          "max_length": a.max_length, "mean_tokens": round(sum(n) / len(n), 1), "longest": n[-1],
                          "p99": n[int(0.99 * (len(n) - 1))]}))
        return 0

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(examples)

        def __getitem__(self, i):
            return examples[i]

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), 11)          # padding id (masked out of the loss and attention)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(
        r=128, lora_alpha=128, lora_dropout=0.0, bias="none",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.enable_input_require_grads()
    args = TrainingArguments(
        output_dir=str(out / "trainer"), per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, weight_decay=0.1, max_grad_norm=1.0,
        warmup_steps=0.03, lr_scheduler_type="cosine", optim="adamw_torch_fused", bf16=True,  # transformers 5: < 1 is a ratio
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, save_strategy="no", report_to=[], seed=a.seed, data_seed=a.seed,
        dataloader_num_workers=0, remove_unused_columns=False, disable_tqdm=True)
    t0 = time.time()
    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate)
    trainer.train()
    model.save_pretrained(str(out / "adapter"))
    meta = {"train_set": a.train_set, "seed": a.seed, "student": a.model, "examples": len(examples),
            "truncated": truncated, "unclosed thinking": unclosed, "max_length": a.max_length, "lr": a.lr,
            "mean_tokens": round(sum(len(e["input_ids"]) for e in examples) / len(examples), 1),
            "steps": trainer.state.global_step, "minutes": round((time.time() - t0) / 60, 1),
            "loss_log": [x for x in trainer.state.log_history if "loss" in x]}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "loss_log"}))
    return 0


def chunked_trainer(Trainer):
    """m8 §53: the default causal-LM loss (cross-entropy summed over the target tokens, divided by the number of target
    tokens in the accumulated batch, as transformers 5 does when it passes num_items_in_batch), with the vocabulary
    projection done in checkpointed chunks of 1,024 positions. Same value and gradient; it avoids materializing
    length x vocabulary logits (Phi-4-mini: 17,408 x 200,064 in fp32, 14 GB), which ran out of memory."""
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def chunked_loss(model, inputs, num_items_in_batch=None):
        base = model.get_base_model()
        hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
        h, y = hidden[:, :-1], inputs["labels"][:, 1:]
        head = base.get_output_embeddings()

        def part(hc, yc):
            logits = head(hc).float()
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yc.reshape(-1), ignore_index=-100,
                                   reduction="sum")
        total = sum(checkpoint(part, h[:, i:i + 1024], y[:, i:i + 1024], use_reentrant=False)
                    for i in range(0, h.shape[1], 1024))
        n = num_items_in_batch if num_items_in_batch is not None else (y != -100).sum()
        return total / n

    class ChunkedLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = chunked_loss(model, inputs, num_items_in_batch)
            return (loss, None) if return_outputs else loss
    return ChunkedLossTrainer, chunked_loss


def main_hf(a) -> int:
    """m8 §53: the same training for a chat-template reasoning model (reason_eval.HF_MODELS)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    probe = tok.apply_chat_template([{"role": "user", "content": "u"}, {"role": "assistant", "content": "XQXQ"}],
                                    tokenize=False)
    end_ids = tok.encode(probe.split("XQXQ", 1)[1].rstrip("\n").strip(), add_special_tokens=False)
    assert 1 <= len(end_ids) <= 2, f"end of turn: {probe.split('XQXQ', 1)[1]!r} -> {end_ids}"
    rows = [json.loads(line) for line in open(a.train_set)]
    if a.limit:
        rows = rows[:a.limit]
    examples, truncated, unclosed = [], 0, 0
    for r in rows:
        q = {"quiz": r.get("quiz", r.get("question"))} if a.task == "kk" else {"question": r.get("quiz", r.get("question"))}
        p = hf_prompt(tok, a.model, user_text(a.task, q))
        prompt = tok.encode(p, add_special_tokens=False)
        opened = opens_think(p)
        reasoning, answer, closed = split_teacher(r["text"])
        head = "" if opened else "<think>\n"
        if reasoning is None:                       # answers only: an empty thinking block
            body = head + "\n</think>\n\n" + answer
        else:
            body = head + reasoning + ("\n</think>\n\n" + answer if closed else "")
        target = tok.encode(body, add_special_tokens=False) + (end_ids if closed else [])
        unclosed += not closed
        ids = prompt + target
        if len(ids) > a.max_length:
            ids, truncated = ids[:a.max_length], truncated + 1
        examples.append({"input_ids": ids, "labels": [-100] * len(prompt) + ids[len(prompt):]})
    if a.dry_run:
        n = sorted(len(e["input_ids"]) for e in examples)
        print(json.dumps({"examples": len(examples), "truncated": truncated, "unclosed thinking": unclosed,
                          "max_length": a.max_length, "mean_tokens": round(sum(n) / len(n), 1), "longest": n[-1],
                          "p99": n[int(0.99 * (len(n) - 1))], "end_of_turn": end_ids,
                          "example": tok.decode(examples[0]["input_ids"])[-400:]}))
        return 0

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(examples)

        def __getitem__(self, i):
            return examples[i]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=128, lora_alpha=128, lora_dropout=0.0, bias="none",
                                             target_modules="all-linear"))
    model.enable_input_require_grads()
    args = TrainingArguments(
        output_dir=str(out / "trainer"), per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, weight_decay=0.1, max_grad_norm=1.0,
        warmup_steps=0.03, lr_scheduler_type="cosine", optim="adamw_torch_fused", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, save_strategy="no", report_to=[], seed=a.seed, data_seed=a.seed,
        dataloader_num_workers=0, remove_unused_columns=False, disable_tqdm=True)
    t0 = time.time()
    ChunkedLossTrainer, _ = chunked_trainer(Trainer)
    trainer = ChunkedLossTrainer(model=model, args=args, train_dataset=DS(), data_collator=collate)
    trainer.train()
    model.save_pretrained(str(out / "adapter"))
    meta = {"train_set": a.train_set, "seed": a.seed, "student": a.model, "examples": len(examples),
            "truncated": truncated, "unclosed thinking": unclosed, "max_length": a.max_length, "lr": a.lr,
            "loss": "chunked vocabulary projection (same value and gradient as the default)",
            "mean_tokens": round(sum(len(e["input_ids"]) for e in examples) / len(examples), 1),
            "steps": trainer.state.global_step, "minutes": round((time.time() - t0) / 60, 1),
            "loss_log": [x for x in trainer.state.log_history if "loss" in x]}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "loss_log"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
