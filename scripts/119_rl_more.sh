#!/usr/bin/env bash
# m8 §64 (go-ahead from the user, 2026-12-22): (1) programs, Qwen, four epochs on seeds 124 and 125 (each seed's
# two-epoch adapter continued for two more epochs, as §63 run 2); (2) knights, RL from the untrained student, seeds 124
# and 125 for Llama (B3's configuration, §25.2) and Qwen (Q-B3's, §35), and the fresh-test-set scoring of seeds 123-125.
# One GPU per job, from GPUS (GPU 7 stays free); a GPU claimed in $C (e.g. by the timing test) is skipped.
#   setsid nohup scripts/119_rl_more.sh > logs/rl_more.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"1 2 3 4 5 6 0"}; C=/tmp/claude-1005/gpu_claims
PS=outputs/rg/prog/students; T=outputs/rg/prog/T_train/tries.jsonl
K1=outputs/kk_phase1/students; K2=outputs/kk_phase2/students; KF=outputs/kk_fresh; FRESH=data/kk/fresh_test.jsonl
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
one() { tr -d '\n' < $1 | cut -c1-420; }
prog4() {   # <seed>: programs, Qwen, two more epochs from the seed's two-epoch adapter
  local s=$1 d=$PS/B3x2_Q_s$1 ck o
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher $T --pool data/prog/p3_train.jsonl \
      --student Qwen/Qwen2.5-3B-Instruct --seed $s --out $d --temperature 0.8 --lr 1e-5 --epochs 2 --micro-batch 2 \
      --save-every 25 --init-adapter $PS/B3_Q_s$s/adapter || { echo "[$(ts)] failed: $d"; return 1; }
  for ck in adapter ckpt_0125; do
    o=$d/test; [[ $ck == adapter ]] || o=$d/test_$ck
    step $o/summary.json $o.log $PY scripts/rg_pilot.py --model Q --max-tokens 8192 --seed $s --adapter $d/$ck \
        --puzzles data/prog/p3_test.jsonl --out $o && echo "[$(ts)] $o: $(one $o/summary.json)" || echo "[$(ts)] failed: $o"
  done; }
fresh() {   # <l|q> <seed> <adapter dir>: score on the fresh test set (as §45)
  local m=unsloth/Llama-3.2-3B-Instruct o=$KF/$1_B3_s$2; [[ $1 == q ]] && m=Qwen/Qwen2.5-3B-Instruct
  step $o/summary.json logs/fresh/$1_B3_s$2.log $PY scripts/kk_eval.py --puzzles $FRESH --seed $2 --student $m \
      --adapter $3/adapter --out $o && echo "[$(ts)] $o: $(one $o/summary.json)" || echo "[$(ts)] failed: $o"; }
kkl() {   # <seed>: knights, Llama, B3's configuration (§25.2; scripts/60_phase1_rl.sh)
  local d=$K1/B3_s$1
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --seed $1 --out $d \
      --micro-batch 2 --epochs 1 --save-every 25 || { echo "[$(ts)] failed: $d"; return 1; }
  fresh l $1 $d; }
kkq() {   # <seed>: knights, Qwen, Q-B3's configuration (§35; scripts/76_qwen.sh)
  local d=$K2/QB3_s$1
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --student Qwen/Qwen2.5-3B-Instruct \
      --seed $1 --out $d --temperature 0.8 --lr 1e-5 --epochs 2 --micro-batch 2 --save-every 25 \
      || { echo "[$(ts)] failed: $d"; return 1; }
  fresh q $1 $d; }
mkdir -p logs/fresh
echo "[$(ts)] started; GPUs $GPUS"
prog4 124 & sleep 25
prog4 125 & sleep 25
kkl 124 & sleep 25
kkl 125 & sleep 25
kkq 124 & sleep 25
kkq 125 & sleep 25
fresh l 123 $K1/B3_s123 & sleep 25
fresh q 123 $K2/QB3_s123 &
wait
echo "[$(ts)] ALL DONE"
