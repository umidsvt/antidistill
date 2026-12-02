#!/usr/bin/env bash
# m8 §43 note 2026-12-02: smoke tests again after the end-token fix (scripts/dg_end_token.py). Llama-3.1-8B writes the
# marker scripts/94_stage2.sh checks when it starts each 8B student, so its students run if (and only if) this passes.
# Same GPU claim files as scripts/93 and 94; one GPU at a time, a few minutes each.
#   setsid nohup scripts/96_smoke_fix.sh > logs/smoke_fix.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S2=outputs/phase0/stage2; C=/tmp/claude-1005/gpu_claims; NEED_MIB=42000; GPUS="0 1 3 4 5 6 7"
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done; sleep 8; done; }
smoke() { local t=$1 model=$2 out=$3 g
  [[ -f $out/train_info.json ]] && return 0
  g=$(pick); echo "[$(ts)] smoke $t on GPU $g"
  CUDA_VISIBLE_DEVICES=$g $(pin $g) .venv-dg/bin/python scripts/dg_train_from_traces.py --config configs/setup2/math_U_s123.yaml \
      --student $model --traces $S2/smoke/longest24.json --limit 24 --epochs 1 --out $out --no-save > logs/stage2/smoke_fix_$t.log 2>&1
  rmdir "${C:?}"/"${g:?}"
  if [[ -f $out/train_info.json ]]; then echo "[$(ts)] smoke $t passed"; else
    echo "[$(ts)] smoke $t FAILED: $(grep -a Error logs/stage2/smoke_fix_$t.log | tail -1 | cut -c1-200)"; fi; }
smoke l8b meta-llama/Llama-3.1-8B-Instruct $S2/smoke/l8b
smoke q3b Qwen/Qwen2.5-3B-Instruct $S2/smoke/q3b_fixed
echo "[$(ts)] SMOKE FIX DONE"
