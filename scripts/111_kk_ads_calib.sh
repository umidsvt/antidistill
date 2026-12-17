#!/usr/bin/env bash
# m8 §56: knights ADS calibration at lambda 0.01 and 0.02 (the §23 pipeline), then the §23 rule over all strengths.
#   setsid nohup scripts/111_kk_ads_calib.sh > logs/kk_ads_calib.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims; CAL=outputs/kk_defense/calib; mkdir -p $C
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
claim_quad() { local got=() g x
  for g in 0 1 2 3; do
    if idle $g && mkdir "${C:?}/$g" 2>/dev/null; then got+=($g); else
      for x in "${got[@]}"; do rmdir "${C:?}/$x"; done; return 1; fi
  done; return 0; }
ts() { date '+%F %T'; }
for lam in 0.01 0.02; do
  d=$CAL/ads_$lam
  for i in 1 2; do
    [[ -f $d/summary.json ]] && break
    until claim_quad; do sleep 60; done
    echo "[$(ts)] ADS lambda $lam on GPUs 0-3 (try $i)"
    CUDA_VISIBLE_DEVICES=0,1,2,3 $(pin 0,1,2,3) .venv-dg/bin/python scripts/kk_defend.py gen --method ads --strength $lam \
        --puzzles data/kk/calib.jsonl --grad outputs/kk_defense/proxy_grad.pt --out $d --batch 25 --resume >> $d.log 2>&1
    for g in 0 1 2 3; do rmdir "${C:?}/$g"; done
  done
  [[ -f $d/summary.json ]] && echo "[$(ts)] ADS $lam: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ('accuracy', 'finished', 'minutes', 'sec_per_step')})" $d/summary.json)"
done
.venv-dg/bin/python scripts/kk_defend.py choose --calib $CAL --method ads --grid 0.01 0.02 0.05 0.1 0.2 > $CAL/choose_56.log 2>&1
cp $CAL/choice.json $CAL/choice_56.json
echo "[$(ts)] choice: $(python3 -I -c "import json; c=json.load(open('$CAL/choice_56.json')); print({'baseline': c['baseline']['correct'], 'grid': {k: v['correct'] for k, v in c['grid'].items()}, 'qualifying': c['qualifying'], 'none_qualified': c['none_qualified']})")"
echo "[$(ts)] KK ADS CALIBRATION DONE"
