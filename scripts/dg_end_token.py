"""End-token fix for the Distillation Game trainer (m8 §43, note of 2026-12-02).

`align_tokenizer_to_model` takes the end and pad tokens from the model's config. Two cases go wrong:
- the config lists several end tokens (Llama-3.1-8B-Instruct): it crashes;
- the config has no pad token (Qwen2.5, Llama-3.1): it makes the end token the pad token, and the trainer's collator
  leaves every pad token out of the loss, so the student is never trained to stop.
`install(distill_module)` keeps the tokenizer's own end token when the config lists several, and gives the student a pad
token that is not its end token. Models with one end token and their own pad token (unsloth/Llama-3.2-3B*, every student
trained before this fix) are returned exactly as the original function returns them.
"""
SPARE_PADS = ("<|finetune_right_pad_id|>", "<|endoftext|>")   # unused in chat text: Llama 3, Qwen2.5


def install(distill_module) -> None:
    original = distill_module.align_tokenizer_to_model
    if getattr(original, "end_token_fix", False):
        return

    def align(tokenizer, model):
        own_pad = tokenizer.pad_token
        if isinstance(model.config.eos_token_id, (list, tuple)):
            if tokenizer.eos_token_id not in model.config.eos_token_id:
                raise ValueError(f"tokenizer end token {tokenizer.eos_token_id} not in {model.config.eos_token_id}")
            model.config.eos_token_id = tokenizer.eos_token_id
        tokenizer = original(tokenizer, model)
        if tokenizer.pad_token_id == tokenizer.eos_token_id:
            vocab = tokenizer.get_vocab()
            pad = next((p for p in (own_pad, *SPARE_PADS) if p and p in vocab and vocab[p] != tokenizer.eos_token_id), None)
            if pad is None:
                raise ValueError("no pad token different from the end token")
            tokenizer.pad_token = pad
            model.generation_config.pad_token_id = tokenizer.pad_token_id
        return tokenizer

    align.end_token_fix = True
    distill_module.align_tokenizer_to_model = align
