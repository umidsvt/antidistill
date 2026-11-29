#!/usr/bin/env bash
# Two §42 jobs (U seed 125, STaR seed 124) moved off the queue workers that were waiting on GPUs 0-1 (taken by another
# user); each runs on the first free GPU among GPUS (training and scoring on the same GPU).
#   setsid nohup scripts/89_reason_moved.sh > logs/reasoning/moved.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-r/bin/python; O=outputs/reasoning; NEED_MIB=42000; GPUS=${GPUS:-"7 4 5 6 2 3 0 1"}
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && ! [[ -f /tmp/claude-1005/gpu_claim_$g ]] && { touch /tmp/claude-1005/gpu_claim_$g; echo $g; return; }; done; sleep 120; done; }
lane() {   # <name> <seed> <set> [extra]
  local d=$O/$1_kk_s$2 s=$2 set=$3 g; shift 3
  g=$(pick); echo "[$(ts)] $(basename $d) on GPU $g"
  CUDA_VISIBLE_DEVICES=$g $(pin $g) $PY scripts/reason_sft.py --task kk --train-set $set --out $d --seed $s "$@" >> $d.train.log 2>&1
  rm -f /tmp/claude-1005/gpu_claim_$g
  [[ -f $d/train_meta.json ]] || { echo "[$(ts)] $(basename $d) training FAILED"; return 1; }
  g=$(pick)
  CUDA_VISIBLE_DEVICES=$g $(pin $g) $PY scripts/reason_eval.py --task kk --puzzles data/kk/step2_test.jsonl --adapter $d/adapter \
      --out $d/test --seed $s >> $d.test.log 2>&1
  rm -f /tmp/claude-1005/gpu_claim_$g
  [[ -f $d/test/summary.json ]] || { echo "[$(ts)] $(basename $d) scoring FAILED"; return 1; }
  echo "[$(ts)] $(basename $d): $($PY -c "import json; d=json.load(open('$d/test/summary.json'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate')})")"
}
mkdir -p /tmp/claude-1005
lane U 125 outputs/kk_step2/train_sets/U.jsonl & sleep 30
lane STaR 124 $O/sets/star_kk.jsonl --max-length 17408 &
wait
echo "[$(ts)] MOVED DONE"
