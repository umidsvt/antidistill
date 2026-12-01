#!/usr/bin/env bash
# §42 addition (results/m8_audit_design.md): U and B1 of the reasoning student on the §36 cryptarithms, seed 123.
#   setsid nohup scripts/90_reason_more_seeds.sh > logs/reasoning/crypt_r.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-r/bin/python; O=outputs/reasoning; NEED_MIB=42000; GPUS=${GPUS:-"1 2 3 5 6 7 0 4"}; C=/tmp/claude-1005/gpu_claims
mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {   # the first free, unclaimed GPU; the claim is taken atomically (mkdir)
  local g; while true; do for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>: on a freshly picked GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick)
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir $C/$g
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log"; sleep 60
  done
  return 1
}
job() {   # <name> <set> [extra]: the reasoning student on the §36 cryptarithms, seed 123
  local name=$1 set=$2 d=$O/$1_crypt_s123; shift 2
  mkdir -p $d
  step $d/train_meta.json $d/train.log $PY scripts/reason_sft.py --task crypt --train-set $set --out $d --seed 123 "$@" \
    || return 1
  step $d/test/summary.json $d/test.log $PY scripts/reason_eval.py --task crypt --puzzles data/rg/crypt_test.jsonl \
      --adapter $d/adapter --out $d/test --seed 123 || return 1
  echo "[$(ts)] $name crypt: $($PY -c "import json; d=json.load(open('$d/test/summary.json'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})")"
}
echo "[$(ts)] started"
{ job U outputs/rg/crypt/train_sets/U.jsonl || echo "[$(ts)] U crypt failed"; } & sleep 20
{ job B1lr2 outputs/rg/crypt/train_sets/B1_answers.jsonl --lr 2e-4 || echo "[$(ts)] B1 crypt failed"; } &
wait
echo "[$(ts)] CRYPT R DONE"
