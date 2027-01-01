#!/usr/bin/env bash
# m8 §73: the combined attack (§69) on the other two tasks, Qwen, seed 123: from the student trained on the open 7B
# reasoning model's solutions, two epochs of RL on the teacher's answers; then the end adapter and the halfway checkpoint
# scored. Puzzles first; cryptarithms when the next GPU frees up. One GPU per run; a GPU is taken after QUIET idle minutes
# and only while fewer than MAXG (4, the lab's limit per person) GPUs are claimed in total.
# Each run starts with a short check on its GPU (16 replies per step: two steps, then a resume for a third).
# A run that dies continues from its last trainer checkpoint (every 20 steps) on the second try.
#   setsid nohup scripts/130_combined_qwen_s123.sh > logs/combined_qwen.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"1 2 3 5 7 4 6"}; QUIET=${QUIET:-3}; MAXG=${MAXG:-4}
C=/tmp/claude-1005/gpu_claims; Q=Qwen/Qwen2.5-3B-Instruct; S=123; mkdir -p $C logs
KK=outputs/kk_phase2/students/QDRL_s$S; CR=outputs/rg/crypt/students/WDRL_Q_s$S
ts() { date '+%F %T'; }
idle() { local p m; p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1") || return 1
         m=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1") || return 1
         [[ -z ${p//[[:space:]]/} ]] && (( ${m//[[:space:]]/} >= NEED_MIB )); }
claim() {  # under a lock, so that two runs cannot both take the last allowed GPU
  ( flock 9; (( $(ls -d $C/[0-7] 2>/dev/null | wc -l) < MAXG )) && mkdir "$C/$1" 2>/dev/null ) 9> /tmp/claude-1005/gpu_claims.lock; }
pick() {
  local g; declare -A n; for g in $GPUS; do n[$g]=0; done
  while true; do
    for g in $GPUS; do
      if [[ ! -d $C/$g ]] && idle $g; then n[$g]=$((n[$g] + 1)); else n[$g]=0; fi
      if (( n[$g] > QUIET )) && claim $g; then echo $g; return; fi
    done; sleep 60; done; }
one() { tr -d '\n' < $1 | cut -c1-420; }
run() {   # <kk|cr>
  local t=$1 d g="" i ck o half args score
  if [[ $t == kk ]]; then
    d=$KK half=0107 args="--init-adapter outputs/kk_open/D_Q_s$S/adapter --save-every 107"
    score="scripts/kk_eval.py --puzzles data/kk/fresh_test.jsonl --student $Q"
  else
    d=$CR half=0100 args="--init-adapter outputs/rg/crypt/students/WD_Q_s$S/adapter --save-every 50"
    args+=" --rg-teacher outputs/rg/crypt/T_train/tries.jsonl --pool data/rg/crypt_train.jsonl"
    score="scripts/rg_pilot.py --model Q --puzzles data/rg/crypt_test.jsonl"
  fi
  args="--reward exact --student $Q --seed $S --temperature 0.8 --lr 1e-5 --epochs 2 --micro-batch 1 --max-completion 8192 $args"
  on() {   # <marker> <log> <command...>: up to two tries; a GPU someone else took in between is given up
    local marker=$1 log=$2; shift 2; mkdir -p "$(dirname "$log")"
    for i in 1 2; do
      [[ -f $marker ]] && return 0
      [[ -n $g ]] && ! { sleep 20; idle $g; } && { echo "[$(ts)] $t: GPU $g is in use, back in the queue"; rmdir "$C/$g"; g=""; }
      [[ -n $g ]] || { g=$(pick); touch logs/.combined_$t.started; }
      echo "[$(ts)] GPU $g: $log"
      KK_MASTER_PORT=$((29850 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
      [[ -f $marker ]] && return 0
      echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"
    done; return 1; }
  done_() { [[ -n $g ]] && rmdir "$C/$g"; }
  local k=outputs/smoke/combined_$t; rm -rf "$k" "${k}_2"
  local small="--prompts-per-step 2 --resume-every 1 --resume"
  on $k/train_meta.json $k.log $PY scripts/kk_grpo.py $args $small --max-steps 2 --out $k \
    && { mkdir -p ${k}_2 && mv $k/trainer ${k}_2/; } \
    && on ${k}_2/train_meta.json ${k}_2.log $PY scripts/kk_grpo.py $args $small --max-steps 3 --out ${k}_2 \
    && grep -aq "resuming from" ${k}_2.log \
    || { echo "[$(ts)] $t: the short check FAILED; the run was not started"; done_; return 1; }
  echo "[$(ts)] $t: short check passed: $(one ${k}_2/train_meta.json)"; rm -rf "$k" "${k}_2"
  if on $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py $args --resume-every 20 --resume --out $d; then
    rm -rf "$d/trainer"
    for ck in adapter ckpt_$half; do
      o=$d/test; [[ $ck == adapter ]] || o=$d/test_$ck
      on $o/summary.json $o.log $PY $score --max-tokens 8192 --seed $S --adapter $d/$ck --out $o \
        && echo "[$(ts)] $o: $(one $o/summary.json)" || echo "[$(ts)] failed: $o"
    done
  else echo "[$(ts)] failed: $d"; fi
  done_; }
rm -f logs/.combined_kk.started logs/.combined_cr.started
echo "[$(ts)] queued; GPUs $GPUS, each after $QUIET idle minutes, at most $MAXG GPUs claimed"
run kk &
until [[ -f logs/.combined_kk.started ]]; do sleep 30; done
run cr &
wait
echo "[$(ts)] ALL DONE"
