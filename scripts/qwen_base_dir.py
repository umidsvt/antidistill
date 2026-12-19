#!/usr/bin/env python
"""m8 §62: Qwen2.5-3B (base) as a student of the Distillation Game setup, as a local model folder: the base model's own
weights (links into the shared cache), the Instruct tokenizer (as the Llama base student uses Llama's Instruct
tokenizer), and the chat end token <|im_end|> as end token with <|endoftext|> as a separate pad token. The setup's
trainer otherwise takes the base model's end token <|endoftext|> for both, so the student would not stop at the end of
its reply (scripts/dg_end_token.py stops with an error in that case). Pure Python; no weights are copied or changed.

    python3 -I scripts/qwen_base_dir.py      # -> outputs/setup2b/qwen2.5-3b-base
"""
import json
import os
from pathlib import Path

HUB = Path(os.environ.get("HF_HUB_CACHE", "/data/shared/cache/huggingface/hub"))
OUT = Path(__file__).resolve().parent.parent / "outputs/setup2b/qwen2.5-3b-base"
IM_END, ENDOFTEXT = 151645, 151643


def snap(name: str) -> Path:
    return next((HUB / f"models--Qwen--{name}" / "snapshots").iterdir())


def main() -> None:
    base, inst = snap("Qwen2.5-3B"), snap("Qwen2.5-3B-Instruct")
    OUT.mkdir(parents=True, exist_ok=True)
    for src, names in ((base, ["model.safetensors.index.json", *sorted(p.name for p in base.glob("*.safetensors"))]),
                       (inst, ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"])):
        for n in names:
            link = OUT / n
            if link.is_symlink():
                link.unlink()
            link.symlink_to((src / n).resolve())
    assert (base / "tokenizer.json").read_bytes() == (inst / "tokenizer.json").read_bytes()
    for n, upd in (("config.json", {"eos_token_id": IM_END, "pad_token_id": ENDOFTEXT}),
                   ("generation_config.json", {"eos_token_id": [IM_END, ENDOFTEXT], "pad_token_id": ENDOFTEXT})):
        d = json.loads((base / n).read_text())
        d.update(upd)
        (OUT / n).write_text(json.dumps(d, indent=1))
    print(OUT, sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
