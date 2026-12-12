#!/usr/bin/env bash
# m8 §52: the reasoning student (Ministral-3-3B-Reasoning) fine-tuned on the teacher's answers alone (B1) on programs,
# lr 2e-4, seeds 123-125, scored at 16,384 tokens on the 1,000 test programs. Go-ahead from the user 2026-12-10.
#   GPUS="4 5 6" setsid nohup scripts/103_reason_b1_prog.sh > logs/reason_b1_prog.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"4 5 6"}; C=/tmp/claude-1005/gpu_claims; R=outputs/reasoning
mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>: on a freshly picked GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick)
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done; return 1; }
rrate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})" $1; }
job() {   # <seed>
  local s=$1 d=$R/B1_prog_s$1
  mkdir -p $d
  step $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task prog --train-set outputs/rg/prog/train_sets/B1_answers.jsonl \
      --out $d --seed $s --lr 2e-4 || return 1
  step $d/test/summary.json $d/test.log $PYR scripts/reason_eval.py --task prog --puzzles data/prog/p3_test.jsonl \
      --out $d/test --max-tokens 16384 --seed $s --adapter $d/adapter && echo "[$(ts)] $d/test: $(rrate $d/test/summary.json)"; }
echo "[$(ts)] started; GPUs: $GPUS"
for s in 123 124 125; do { job $s || echo "[$(ts)] B1 prog s$s failed"; } & sleep 20; done
wait
echo "[$(ts)] REASON B1 PROG DONE"
