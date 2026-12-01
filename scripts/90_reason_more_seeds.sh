#!/usr/bin/env bash
# §42 additions (results/m8_audit_design.md): SelfMaj and B1 (lr 2e-4), seeds 124-125, each job on the first free GPU.
#   setsid nohup scripts/90_reason_more_seeds.sh > logs/reasoning/more_seeds.log 2>&1 < /dev/null & disown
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
job() {   # <name> <set> <seed> [extra]
  local name=$1 set=$2 s=$3 d=$O/$1_kk_s$3; shift 3
  mkdir -p $d
  step $d/train_meta.json $d/train.log $PY scripts/reason_sft.py --task kk --train-set $set --out $d --seed $s "$@" || return 1
  step $d/test/summary.json $d/test.log $PY scripts/reason_eval.py --task kk --puzzles data/kk/step2_test.jsonl \
      --adapter $d/adapter --out $d/test --seed $s || return 1
  echo "[$(ts)] $name s$s: $($PY -c "import json; d=json.load(open('$d/test/summary.json'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})")"
}
echo "[$(ts)] started"
for s in 124 125; do
  { job SelfMaj $O/sets/selfmaj_kk.jsonl $s --max-length 17408 || echo "[$(ts)] SelfMaj s$s failed"; } & sleep 20
  { job B1lr2 outputs/kk_phase1/train_sets/B1_answers.jsonl $s --lr 2e-4 || echo "[$(ts)] B1lr2 s$s failed"; } & sleep 20
done
wait
echo "[$(ts)] MORE SEEDS DONE"
