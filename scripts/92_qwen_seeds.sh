#!/usr/bin/env bash
# Qwen on the knights puzzles, seeds 124-125 (results/m8_audit_design.md §39 addition). Jobs run in parallel lanes;
# each step takes the first free, unclaimed GPU.
#   setsid nohup scripts/92_qwen_seeds.sh > logs/qwen_seeds.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; KS=outputs/kk_phase2/students; RF=outputs/kk_phase2/refine; Q=Qwen/Qwen2.5-3B-Instruct
TEST=data/kk/step2_test.jsonl; NEED_MIB=42000; GPUS=${GPUS:-"0 5 6 7 1 2 3 4"}; C=/tmp/claude-1005/gpu_claims
mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname $log)"
  for i in 1 2; do
    g=$(pick)
    KK_MASTER_PORT=$((29780 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir $C/$g
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log"; sleep 60
  done
  return 1
}
rate() { $PY -c "import json; print(json.load(open('$1'))['solve_rate'])"; }
ev() { step $2/summary.json $2.log $PY scripts/kk_eval.py --puzzles $TEST --seed $3 --adapter $1 --student $Q --out $2 \
         && echo "[$(ts)] $2: $(rate $2/summary.json)"; }
sft() { step $3/train_meta.json $3/train.log $PY scripts/kk_sft.py --train-set $1 --out $3 --seed $2 --student $Q "${@:4}"; }
rl() { step $3/train_meta.json $3/train.log $PY scripts/kk_grpo.py --reward exact --student $Q --seed $2 --out $3 \
         --init-adapter $1 --micro-batch 2 --epochs 1 --save-every 25; }
lane_i0() { local s=$1 d=$KS/Q0_s$1/test
  step $d/summary.json $d.log $PY scripts/kk_eval.py --puzzles $TEST --seed $s --student $Q --out $d \
    && echo "[$(ts)] Q0 s$s: $(rate $d/summary.json)"; }
lane_u() { local s=$1 d=$KS/QU_s$1
  sft outputs/kk_step2/train_sets/U.jsonl $s $d && ev $d/adapter $d/test $s; }
lane_b() { local s=$1 d=$KS/QB1_s$1 r=$KS/QB5_s$1
  sft outputs/kk_phase1/train_sets/B1_answers.jsonl $s $d && ev $d/adapter $d/test $s && rl $d/adapter $s $r \
    && ev $r/adapter $r/test $s; }
lane_c() { local s=$1 d=$KS/QI6c2_rename_s$1 r=$KS/QI6c2_renamerl_s$1 v=$RF/test_QI6c2_renamerl_s$1_tta5
  sft outputs/kk_phase2/sets/sft_rename3.jsonl $s $d --lr 2e-4 && ev $d/adapter $d/test $s && rl $d/adapter $s $r \
    && ev $r/adapter $r/test $s \
    && step $v/summary.json $v.log $PY scripts/kk_refine.py --adapter $r/adapter --student $Q --puzzles $TEST --out $v \
         --tta 5 --sweeps 0 --seed $s \
    && echo "[$(ts)] votes s$s: $($PY -c "import json; print(json.load(open('$v/summary.json'))['accuracy by step']['solve'])")"; }
echo "[$(ts)] started"
for s in 124 125; do
  for l in lane_u lane_c lane_b lane_i0; do { $l $s || echo "[$(ts)] $l s$s failed"; } & sleep 15; done
done
wait
echo "[$(ts)] QWEN SEEDS DONE"
