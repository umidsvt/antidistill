#!/usr/bin/env python
"""Export setup 2's GSM8K and MATH test problems (and the MATH validation problems of m8 §43) as JSONL for the reasoning
student (scripts/reason_eval.py runs in .venv-r, which lacks the setup's checker): id, the setup's chat messages for
the problem (format_prompt_gsm8k / format_prompt_math), the reference solution. Scoring goes back through the setup's
checker in .venv-dg (scripts/reason_dg_score.py).

    PYTHONPATH=third_party/ext/distillation-game/src .venv-dg/bin/python scripts/dg_export_problems.py
"""
import json
from pathlib import Path


def main() -> None:
    from clean_sweep.config import FullConfig
    from clean_sweep.data import format_prompt_gsm8k, format_prompt_math, load_dataset_splits
    out = Path("data/dg")
    out.mkdir(parents=True, exist_ok=True)
    for ds in ("gsm8k", "math"):
        cfg = FullConfig.from_yaml(f"configs/setup2/{ds}_U_s123.yaml")
        sp = load_dataset_splits(ds, seed=123, train_size=cfg.data.train_size, holdout_size=cfg.data.holdout_size,
                                 test_size=cfg.data.test_size)
        fmt = format_prompt_gsm8k if ds == "gsm8k" else format_prompt_math
        test = sp["test"]
        rows = [{"id": test[i]["example_id"], "messages": fmt(test[i]["problem"]), "solution": test[i]["solution"],
                 "level": test[i].get("level", "all")} for i in range(len(test))]
        (out / f"{ds}_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(ds, "test", len(rows))
    import sys
    sys.path.insert(0, "scripts")
    from dg_score_vllm import val_items
    cfg = FullConfig.from_yaml("configs/setup2/math_U_s123.yaml")
    val = val_items(cfg, 500)
    train = load_dataset_splits("math", seed=123, train_size=5000, holdout_size=64, test_size=5000)["train"]
    seen = {train[i]["problem"] for i in range(len(train))}
    print("math val", len(val), "of which also in seed 123's training problems (same text):",
          sum(v["problem"] in seen for v in val))


if __name__ == "__main__":
    main()
