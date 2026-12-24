#!/usr/bin/env python
"""GPU-hours for the paper's compute appendix, from the run times stored with each result (train_meta.json,
train_info.json, summary.json, result.json, and the GSM8K/MATH scorings of dg_score_vllm.py; "minutes" or "train_minutes"), grouped by experiment family. Teacher runs
are multiplied by their tensor-parallel GPU count, and runs that store their GPU count ("gpus", "tp") by it. Runs before the 2026-10-29 machine rebuild are not on disk and are
not counted; failed runs and smoke tests are not counted. Pure Python: python3 -I scripts/paper_compute.py"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "outputs"
FAMILY = [("phase0/teacher32b_math_r", "GSM8K/MATH: 32B teacher, extra samples (§43)", 2),
          ("phase0/teacher32b", "GSM8K/MATH: 32B teacher", 4), ("phase0/sweep", "GSM8K/MATH: recipe sweep (§43)", 1), ("phase0/stage2", "GSM8K/MATH: three students (§43)", 1),
          ("kk_fresh", "Knights: fresh test set (§45)", 1),
          ("phase0", "GSM8K/MATH: instruction-tuned students", 1), ("setup2", "GSM8K/MATH: base students (setup 2)", 1),
          ("kk_step2/gen", "Knights: teacher and pilots", 2), ("kk_pilot", "Knights: teacher and pilots", 2),
          ("kk_step2", "Knights: students trained on solutions", 1), ("kk_phase1", "Knights: answers-only baselines", 1),
          ("kk_phase2", "Knights: answers-only methods (Phase 2)", 1), ("rg_pilot", "Cryptarithms: pilots", 2),
          ("rg/crypt_hard", "Cryptarithms: harder levels (pilots)", 2), ("rg/crypt/T_", "Cryptarithms: teacher", 2),
          ("rg/prog/T_", "Programs: teacher and pilots", 2), ("task_check/prog_T", "Programs: teacher and pilots", 2),
          ("task_check/prog", "Programs: teacher and pilots", 1), ("rg/prog", "Programs: students", 1),
          ("defense", "Defenses on the new tasks", 1), ("kk_defense", "Defenses on the new tasks", 1),
          ("kk_open", "Knights: open writers' solutions, students", 1),
          ("kk_selftrain", "Knights: self-training without hints (§61)", 1),
          ("rg", "Cryptarithms: students", 1), ("reasoning2/rl_timing", "other", 1), ("reasoning2", "Second reasoning student, Phi-4-mini", 1),
          ("reasoning", "Reasoning student, Ministral", 1)]


def minutes(d: dict) -> float:
    for k in ("minutes", "train_minutes"):
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    return 0.0


def main() -> None:
    hours = defaultdict(float)
    seen = set()
    for f in ROOT.rglob("*.json"):
        scored = f.parent.name in ("I0", "stage2", "sweep_math_s123") or f.name.endswith(("_8192.json", "_1024.json"))
        if (f.name not in ("train_meta.json", "train_info.json", "summary.json", "result.json") and not
                f.name.endswith(".jsonl.summary.json") and not   # defend_text.py
                (str(f.relative_to(ROOT)).startswith("phase0") and scored)) or "smoke" in str(f):
            continue   # GSM8K/MATH scorings (dg_score_vllm.py) store their run time under "summary" in their own file
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        rel = str(f.relative_to(ROOT))
        m = minutes(d) or minutes(d.get("summary", {}) if isinstance(d.get("summary"), dict) else {})
        if not m or (rel, m) in seen:
            continue
        seen.add((rel, m))
        for prefix, fam, gpus in FAMILY:
            if rel.startswith(prefix):
                stored = 2 if f.name.endswith(".jsonl.summary.json") else d.get("gpus") or d.get("tp")   # defender: two GPUs
                hours[fam] += m / 60 * (stored if isinstance(stored, int) else gpus)
                break
        else:
            hours["other"] += m / 60
    for fam, h in sorted(hours.items(), key=lambda x: -x[1]):
        print(f"{fam:45s} {h:8.0f}")
    print(f"{'total':45s} {sum(hours.values()):8.0f}")


if __name__ == "__main__":
    main()
