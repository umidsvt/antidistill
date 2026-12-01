#!/usr/bin/env python
"""m8 §43 stage 1 rule: the sweep variant with the highest validation accuracy is the best recipe; a variant within
1.0 point of the best counts as tied, and ties go to the cheaper recipe (LoRA before full fine-tuning, 1 sample before
3; then the higher validation accuracy). Variants without a validation score (failed) are reported and left out.
Writes outputs/phase0/sweep_math_s123/best_recipe.json. Pure Python: python3 -I scripts/sweep_choose.py"""
import json
from pathlib import Path

SW = Path(__file__).resolve().parent.parent / "outputs/phase0/sweep_math_s123"
VARIANTS = {"L1": ("lora", 1, 3, 5e-4), "L2": ("lora", 1, 3, 2e-4), "L3": ("lora", 1, 3, 1e-4),
            "L4": ("lora", 3, 1, 5e-4), "L5": ("lora", 3, 1, 2e-4), "L6": ("lora", 3, 1, 1e-4), "F7": ("full", 3, 1, 1e-5)}


def main() -> None:
    acc, missing = {}, []
    for v in VARIANTS:
        f = SW / v / "val_8192.json"
        if f.exists():
            acc[v] = 100 * json.loads(f.read_text())["summary"]["accuracy"]
        else:
            missing.append(v)
    ref = {k: 100 * json.loads((SW / k / "val_8192.json").read_text())["summary"]["accuracy"]
           for k in ("I0", "V0", "F0") if (SW / k / "val_8192.json").exists()}
    if not acc:
        raise SystemExit("no variant has a validation score")
    top = max(acc.values())
    tied = [v for v in acc if acc[v] >= top - 1.0]
    cost = lambda v: (VARIANTS[v][0] == "full", VARIANTS[v][1], -acc[v])  # noqa: E731
    best = min(tied, key=cost)
    best_lora = min([v for v in acc if VARIANTS[v][0] == "lora" and acc[v] >= max(
        a for w, a in acc.items() if VARIANTS[w][0] == "lora") - 1.0], key=cost) if any(
        VARIANTS[v][0] == "lora" for v in acc) else None
    method, samples, epochs, lr = VARIANTS[best]
    out = {"best": best, "method": method, "samples": samples, "epochs": epochs, "lr": lr,
           "best_lora_for_8b": best_lora if method == "full" else best, "validation accuracy": acc,
           "references": ref, "tied within 1 point": tied, "missing": missing}
    (SW / "best_recipe.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
