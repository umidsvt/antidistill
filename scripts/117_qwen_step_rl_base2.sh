#!/usr/bin/env bash
# m8 §62, three runs (go-ahead from the user, 2026-12-19): (1) RL on the one-hidden-person step for Qwen on the puzzles
# (as I7b for Llama, §31); (2) RL from the untrained student on programs, Llama and Qwen, seed 123 (Q-B3's settings,
# §35); (3) a second base student, Qwen2.5-3B, on GSM8K and MATH: untrained, trained on the setup teacher's solutions
# (U) and on the 3B chat model's (C3), seeds 123-125 (the setup's configuration).
# PARTS="rl" runs (1) and (2), PARTS="base" runs (3). SMOKE=1: 1 RL step on 16 prompts, 48 training solutions, 40 test problems, under outputs/smoke_62.
#   setsid nohup scripts/117_qwen_step_rl_base2.sh > logs/qwen_step_rl_base2.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6"}; C=/tmp/claude-1005/gpu_claims; SMOKE=${SMOKE:-0}; PARTS=${PARTS:-rl base}
KS=outputs/kk_phase2/students; SETS=outputs/kk_phase2/sets; PS=outputs/rg/prog/students; BO=outputs/setup2b
BASE=outputs/setup2b/qwen2.5-3b-base; Q=Qwen/Qwen2.5-3B-Instruct
REC=(--max-length 2048 --micro-batch 6 --accum 4)   # the base student's configuration (configs/setup2/*_U_s*.yaml)
RLX=(); LIM=(); TASKS="gsm8k math"; SEEDS="123 124 125"
if [[ $SMOKE == 1 ]]; then KS=outputs/smoke_62/kk; PS=outputs/smoke_62/prog; BO=outputs/smoke_62/base; SEEDS=123
  RLX=(--max-steps 1 --limit 16); LIM=(--limit 40); fi
mkdir -p $C $KS $PS $BO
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
    KK_MASTER_PORT=$((29780 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo $Q;; esac; }
one() { tr -d '\n' < $1 | cut -c1-420; }
acc() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['summary'])" $1; }
qwen_step() {   # (1)
  local d=$KS/QI7b_m1_s123 ck
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward hidden --student $Q --seed 123 --out $d \
      --pool $SETS/train_mask_hid_m1.jsonl --temperature 0.6 --lr 2e-5 --micro-batch 2 --epochs 2 --save-every 25 "${RLX[@]}" || return 1
  for ck in ckpt_0100 adapter; do
    [[ -d $d/$ck ]] || continue
    step $d/test_mask_$ck/summary.json $d/test_mask_$ck.log $PY scripts/kk_eval.py --puzzles $SETS/test_mask_truth_m1.jsonl \
        --seed 123 --adapter $d/$ck --student $Q --out $d/test_mask_$ck "${LIM[@]}" \
      && echo "[$(ts)] Qwen step $ck: $(python3 -I scripts/kk_hidden_acc.py $SETS/test_mask_truth_m1.jsonl $d/test_mask_$ck/results.jsonl)"
  done
  step $d/test/summary.json $d/test.log $PY scripts/kk_eval.py --puzzles data/kk/step2_test.jsonl --seed 123 \
      --adapter $d/adapter --student $Q --out $d/test "${LIM[@]}" && echo "[$(ts)] Qwen step, whole puzzles: $(one $d/test/summary.json)"; }
prog_rl() {   # (2) <B|Q>
  local d=$PS/B3_$1_s123
  step $d/train_meta.json $d/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher outputs/rg/prog/T_train/tries.jsonl \
      --pool data/prog/p3_train.jsonl --student $(mp $1) --seed 123 --out $d --temperature 0.8 --lr 1e-5 --epochs 2 \
      --micro-batch 2 --save-every 25 "${RLX[@]}" || return 1
  step $d/test/summary.json $d/test.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed 123 --adapter $d/adapter \
      --puzzles data/prog/p3_test.jsonl --out $d/test "${LIM[@]}" && echo "[$(ts)] programs RL $1: $(one $d/test/summary.json)"; }
score() {   # <task> <seed> <model> <out>
  step $4 ${4%.json}.log $PY scripts/dg_score_vllm.py --config configs/setup2/$1_U_s$2.yaml --model $3 --max-new 1024 --out $4 "${LIM[@]}" \
      && echo "[$(ts)] $4: $(acc $4)"; }
base2() {   # (3) <task> <seed> <U|C3>
  local d=$BO/$3_$1_s$2 tr l=(); [[ $SMOKE == 1 ]] && l=(--limit 48)
  case $3 in U) tr=$(ls outputs/setup2/$1_U_s$2_*/teacher/train_standard.json);; C3) tr=$(ls outputs/setup2/$1_solo_l3i_s$2_*/teacher/train_standard.json);; esac
  step $d/train_info.json $d/train.log $PY scripts/dg_train_from_traces.py --config configs/setup2/$1_U_s$2.yaml --student $BASE \
      --traces $tr --out $d "${REC[@]}" "${l[@]}" || return 1
  score $1 $2 $d/merged $d/test_$1.json; }
run() { "$@" || echo "[$(ts)] failed: $*"; }
echo "[$(ts)] started; GPUs $GPUS; smoke $SMOKE; parts $PARTS"
if [[ $PARTS == *rl* ]]; then run qwen_step & sleep 20; run prog_rl Q & sleep 20; run prog_rl B & sleep 20; fi
if [[ $PARTS == *base* ]]; then
for s in $SEEDS; do for t in $TASKS; do for a in U C3; do run base2 $t $s $a & sleep 12; done; done; done
for s in $SEEDS; do for t in $TASKS; do run score $t $s $BASE $BO/untrained_${t}_s$s.json & sleep 5; done; done
fi
wait
echo "[$(ts)] ALL DONE ($PARTS)"
