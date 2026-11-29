#!/usr/bin/env bash
# Control for STaR (results/m8_audit_design.md §42): self-training on the reasoning student's own majority answers,
# seed 123, on the first free GPU among GPUS (training and scoring on the same GPU).
#   setsid nohup scripts/88_reason_selfmaj.sh > logs/reasoning/selfmaj.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-r/bin/python; O=outputs/reasoning; d=$O/SelfMaj_kk_s123; NEED_MIB=42000; GPUS=${GPUS:-"2 3 0 1"}
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && { echo $g; return; }; done; sleep 120; done; }
run() {   # <marker> <log> <command...>: on the first free GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick); echo "[$(ts)] GPU $g: $(basename $(dirname $marker))"
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log"; sleep 120
  done
  return 1
}
mkdir -p $d
run $d/train_meta.json $d/train.log $PY scripts/reason_sft.py --task kk --train-set $O/sets/selfmaj_kk.jsonl --out $d \
    --seed 123 --max-length 17408 || exit 1
run $d/test/summary.json $d/test.log $PY scripts/reason_eval.py --task kk --puzzles data/kk/step2_test.jsonl \
    --adapter $d/adapter --out $d/test --seed 123 || exit 1
echo "[$(ts)] SelfMaj s123: $($PY -c "import json; d=json.load(open('$d/test/summary.json'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})")"
echo "[$(ts)] SELFMAJ DONE"
