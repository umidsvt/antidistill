#!/usr/bin/env bash
# m8 §69: programs, the combined attack: from each seed's student trained on the open model's solutions (WC), RL on the
# teacher's answers for two epochs, Llama (B) and Qwen (Q), seeds 123-125; then the end adapter and step 125 scored.
# One GPU per run; a GPU is taken after QUIET idle minutes, and only while fewer than MAXG GPUs are claimed in total.
#   setsid nohup scripts/126_prog_combined.sh > logs/prog_combined.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"1 2 3 7 4 5 6"}; QUIET=${QUIET:-3}; MAXG=${MAXG:-7}
C=/tmp/claude-1005/gpu_claims; PS=outputs/rg/prog/students; T=outputs/rg/prog/T_train/tries.jsonl; mkdir -p $C logs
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
run() {   # <B|Q> <seed>
  local m=$1 s=$2 d=$PS/WCRL_$1_s$2 g="" i ck o model=unsloth/Llama-3.2-3B-Instruct
  [[ $m == Q ]] && model=Qwen/Qwen2.5-3B-Instruct
  on() {   # <marker> <log> <command...>: up to two tries; a GPU someone else took in between is given up
    local marker=$1 log=$2; shift 2; mkdir -p "$(dirname "$log")"
    for i in 1 2; do
      [[ -f $marker ]] && return 0
      [[ -n $g ]] && ! { sleep 20; idle $g; } && { echo "[$(ts)] $m $s: GPU $g is in use, back in the queue"; rmdir "$C/$g"; g=""; }
      [[ -n $g ]] || g=$(pick)
      echo "[$(ts)] GPU $g: $log"
      KK_MASTER_PORT=$((29790 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
      [[ -f $marker ]] && return 0
      echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"
    done; return 1; }
  if on $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher $T --pool data/prog/p3_train.jsonl \
        --student $model --seed $s --out $d --temperature 0.8 --lr 1e-5 --epochs 2 --micro-batch 2 \
        --save-every 125 --init-adapter $PS/WC_${m}_s$s/adapter; then
    for ck in adapter ckpt_0125; do
      o=$d/test; [[ $ck == adapter ]] || o=$d/test_$ck
      on $o/summary.json $o.log $PY scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s --adapter $d/$ck \
          --puzzles data/prog/p3_test.jsonl --out $o && echo "[$(ts)] $o: $(one $o/summary.json)" || echo "[$(ts)] failed: $o"
    done
  else echo "[$(ts)] failed: $d"; fi
  [[ -n $g ]] && rmdir "$C/$g"; }
echo "[$(ts)] queued; GPUs $GPUS, each after $QUIET idle minutes, at most $MAXG GPUs claimed"
for x in "B 123" "Q 123" "B 124" "Q 124" "B 125" "Q 125"; do run $x & sleep 5; done
wait
echo "[$(ts)] ALL DONE"
