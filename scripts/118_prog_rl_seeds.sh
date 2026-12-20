#!/usr/bin/env bash
# m8 §63 (go-ahead from the user, 2026-12-20), programs, RL from the untrained student: (a) seeds 124 and 125 for Qwen
# and Llama, as §62's seed 123; (b) Qwen seed 123 continued from its final adapter for two more epochs; (c) the control
# without the teacher: Qwen, seed 123, rewarded by its own majority answers (scripts/prog_own_targets.py).
# One GPU per run. Scored on the 1,000 test programs at 8,192 tokens; (b) also halfway (ckpt_0125, about 3 epochs in all).
#   setsid nohup scripts/118_prog_rl_seeds.sh > logs/prog_rl_seeds.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 5 6"}; C=/tmp/claude-1005/gpu_claims
PS=outputs/rg/prog/students; T=outputs/rg/prog/T_train/tries.jsonl; OWN=outputs/rg/prog/selftrain/own_majority_Q.jsonl
mkdir -p $C logs
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 30; done; }
step() {   # <marker> <log> <command...>: one free GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    g=$(pick)
    if [[ -f $marker ]]; then rmdir "${C:?}/$g"; return 0; fi
    echo "[$(ts)] GPU $g: $log"
    KK_MASTER_PORT=$((29790 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
one() { tr -d '\n' < $1 | cut -c1-420; }
rl() {   # <name> <B|Q> <seed> <targets> [extra]
  local d=$PS/$1 m=$2 s=$3 t=$4 ck; shift 4
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher $t --pool data/prog/p3_train.jsonl \
      --student $(mp $m) --seed $s --out $d --temperature 0.8 --lr 1e-5 --epochs 2 --micro-batch 2 --save-every 25 "$@" \
      || { echo "[$(ts)] failed: $d"; return 1; }
  for ck in adapter $([[ $* == *init-adapter* ]] && echo ckpt_0125); do
    local o=$d/test; [[ $ck == adapter ]] || o=$d/test_$ck
    step $o/summary.json $o.log $PY scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s --adapter $d/$ck \
        --puzzles data/prog/p3_test.jsonl --out $o && echo "[$(ts)] $o: $(one $o/summary.json)" || echo "[$(ts)] failed: $o"
  done; }
echo "[$(ts)] started; GPUs $GPUS"
rl B3_Q_s124 Q 124 $T & sleep 25
rl B3_Q_s125 Q 125 $T & sleep 25
rl B3x2_Q_s123 Q 123 $T --init-adapter $PS/B3_Q_s123/adapter & sleep 25
rl B3own_Q_s123 Q 123 $OWN & sleep 25
rl B3_B_s124 B 124 $T & sleep 25
rl B3_B_s125 B 125 $T &
wait
echo "[$(ts)] ALL DONE"
