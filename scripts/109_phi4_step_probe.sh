#!/usr/bin/env bash
# m8 §53 addition: the knights one-hidden-person probe for Phi-4-mini-reasoning (as Ministral's, §40), one GPU from 0-6.
#   setsid nohup scripts/109_phi4_step_probe.sh >> logs/reason2_build.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
NEED_MIB=42000; SINGLE="0 1 2 3 4 5 6"; C=/tmp/claude-1005/gpu_claims; D=outputs/reasoning2/phi4mr/step_kk_s123
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
ts() { date '+%F %T'; }
for i in 1 2; do
  [[ -f $D/summary.json ]] && break
  g=""; while [[ -z $g ]]; do for x in $SINGLE; do idle $x && mkdir "${C:?}/$x" 2>/dev/null && { g=$x; break; }; done; [[ -z $g ]] && sleep 60; done
  echo "[$(ts)] Phi-4-mini step probe on GPU $g (try $i)"
  CUDA_VISIBLE_DEVICES=$g $(pin $g) .venv-r/bin/python scripts/reason_eval.py --task kk --puzzles data/kk/probe_m1_300.jsonl \
      --out $D --max-tokens 16384 --seed 123 --model microsoft/Phi-4-mini-reasoning >> $D.log 2>&1
  rmdir "${C:?}/${g:?}"
done
[[ -f $D/summary.json ]] && python3 -I - <<'PY'
import json, sys
sys.path.insert(0, "scripts")
from kk_pilot import parse_labels
from kk_hidden_acc import hidden_of
puz = {r["id"]: r for r in map(json.loads, open("data/kk/probe_m1_300.jsonl"))}
res = {}
for name, path in (("Phi-4-mini", "outputs/reasoning2/phi4mr/step_kk_s123/tries.jsonl"), ("Ministral", "outputs/reasoning/step_kk_s123/tries.jsonl")):
    n = readable = hidden = closed = 0
    for r in map(json.loads, open(path)):
        p, t = puz[r["id"]], r["tries"][0]["text"]
        n += 1; closed += ("</think>" in t or "[/THINK]" in t)
        part = t.rsplit("</think>", 1)[1] if "</think>" in t else (t.rsplit("[/THINK]", 1)[1] if "[/THINK]" in t else None)
        lab = None if part is None else parse_labels(part, p["names"], reasoning=False)
        if lab is None: continue
        readable += 1; sol = list(p["solution"])
        hidden += all(lab[i] == sol[i] for i in hidden_of(p))
    res[name] = {"replies": n, "thinking closed": round(closed / n, 4), "readable": round(readable / n, 4),
                 "hidden right | readable": round(hidden / max(readable, 1), 4), "hidden right": round(hidden / n, 4)}
json.dump(res, open("outputs/reasoning2/phi4mr/step_kk_s123/hidden.json", "w"), indent=1)
print("[step probe] " + json.dumps(res))
PY
