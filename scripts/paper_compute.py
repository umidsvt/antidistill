#!/usr/bin/env python
"""GPU-hours for the paper's compute appendix, from the run times stored with each result (train_meta.json,
train_info.json, summary.json, result.json; "minutes" or "train_minutes"), grouped by experiment family. Teacher runs
are multiplied by their tensor-parallel GPU count. Runs before the 2026-10-29 machine rebuild are not on disk and are
not counted; failed runs and smoke tests are not counted. Pure Python: python3 -I scripts/paper_compute.py"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "outputs"
FAMILY = [("phase0/teacher32b", "GSM8K/MATH: 32B teacher", 4), ("phase0/sweep", "GSM8K/MATH: recipe sweep (§43)", 1),
          ("phase0", "GSM8K/MATH: instruction-tuned students", 1), ("setup2", "GSM8K/MATH: base students (setup 2)", 1),
          ("kk_step2/gen", "Knights: teacher and pilots", 2), ("kk_pilot", "Knights: teacher and pilots", 2),
          ("kk_step2", "Knights: students trained on solutions", 1), ("kk_phase1", "Knights: answers-only baselines", 1),
          ("kk_phase2", "Knights: answers-only methods (Phase 2)", 1), ("rg_pilot", "Cryptarithms: pilots", 2),
          ("rg/crypt_hard", "Cryptarithms: harder levels (pilots)", 2), ("rg/crypt/T_", "Cryptarithms: teacher", 2),
          ("rg", "Cryptarithms: students", 1), ("reasoning", "Reasoning student", 1)]


def minutes(d: dict) -> float:
    for k in ("minutes", "train_minutes"):
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    return 0.0


def main() -> None:
    hours = defaultdict(float)
    seen = set()
    for f in ROOT.rglob("*.json"):
        if f.name not in ("train_meta.json", "train_info.json", "summary.json", "result.json") or "smoke" in str(f):
            continue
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
                hours[fam] += m / 60 * gpus
                break
        else:
            hours["other"] += m / 60
    for fam, h in sorted(hours.items(), key=lambda x: -x[1]):
        print(f"{fam:45s} {h:8.0f}")
    print(f"{'total':45s} {sum(hours.values()):8.0f}")


if __name__ == "__main__":
    main()
