#!/usr/bin/env python
"""m8 §62: Qwen2.5-3B (base) as a student of the Distillation Game setup, as a local model folder: the base model's own
weights (links into the shared cache) and the Instruct tokenizer (the same vocabulary; as the Llama base student uses
Llama's Instruct tokenizer), with two settings changed:
- a reply ends with the base model's own end token <|endoftext|>, not the chat token <|im_end|>. In the base model the
  output vector of <|im_end|> was never trained (norm 0.38 against a median of 1.12, one of a group of unused tokens),
  and LoRA does not change the output layer, so a student trained to end with it writes other unused tokens instead and
  never stops (smoke test: 1% of replies finished). The untrained model ends its replies with <|endoftext|>.
- <|fim_pad|> is the pad token: the setup's trainer otherwise pads with the end token and leaves it out of the loss
  (scripts/dg_end_token.py).
Prompts are unchanged. Pure Python; no weights are copied or changed.

    python3 -I scripts/qwen_base_dir.py      # -> outputs/setup2b/qwen2.5-3b-base
"""
import json
import os
from pathlib import Path

HUB = Path(os.environ.get("HF_HUB_CACHE", "/data/shared/cache/huggingface/hub"))
OUT = Path(__file__).resolve().parent.parent / "outputs/setup2b/qwen2.5-3b-base"
END, PAD, PAD_ID, END_ID = "<|endoftext|>", "<|fim_pad|>", 151662, 151643
TURN = "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
NEW = ("{{- '<|im_start|>' + message.role + '\\n' + message.content + "
       "('<|endoftext|>' if message.role == \"assistant\" else '<|im_end|>') + '\\n' }}")


def snap(name: str) -> Path:
    return next((HUB / f"models--Qwen--{name}" / "snapshots").iterdir())


def main() -> None:
    base, inst = snap("Qwen2.5-3B"), snap("Qwen2.5-3B-Instruct")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()
    for src, names in ((base, ["model.safetensors.index.json", *sorted(p.name for p in base.glob("*.safetensors"))]),
                       (inst, ["tokenizer.json", "vocab.json", "merges.txt"])):
        for n in names:
            (OUT / n).symlink_to((src / n).resolve())
    assert (base / "tokenizer.json").read_bytes() == (inst / "tokenizer.json").read_bytes()
    tc = json.loads((inst / "tokenizer_config.json").read_text())
    assert tc["added_tokens_decoder"][str(PAD_ID)]["content"] == PAD and tc["chat_template"].count(TURN) == 1
    tc.update(eos_token=END, pad_token=PAD, chat_template=tc["chat_template"].replace(TURN, NEW))
    (OUT / "tokenizer_config.json").write_text(json.dumps(tc, indent=1, ensure_ascii=False))
    for n in ("config.json", "generation_config.json"):
        d = json.loads((base / n).read_text())
        assert d["eos_token_id"] == END_ID
        (OUT / n).write_text(json.dumps({**d, "pad_token_id": PAD_ID}, indent=1))
    print(OUT, sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
