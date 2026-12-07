#!/usr/bin/env bash
# m8 §47, checks 1-2 (the base student Llama-3.2-3B on setup 2's GSM8K/MATH):
#   check 1: worked examples in the prompt, no training (scripts/dg_fewshot_eval.py), seeds 123-125;
#   check 2: fine-tuned on non-math instruction data (Dolly, math removed; scripts/dolly_nomath.py) with the base
#            student's U recipe and the setup's prompt, scored on GSM8K and MATH; and U retrained with the same script
#            on the field teacher's stored solutions as the same-pipeline reference. Seeds 123-125.
# One GPU per job: the first free, unclaimed GPU of $GPUS.
#   GPUS="0 1" setsid nohup scripts/99_checks.sh > logs/checks.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; O=outputs/setup2_checks; NEED_MIB=42000; GPUS=${GPUS:-"0 1"}; C=/tmp/claude-1005/gpu_claims
REC=(--max-length 2048 --micro-batch 6 --accum 4)   # the base student's U recipe (configs/setup2/*_U_s*.yaml)
mkdir -p $C $O logs/checks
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
  done
  return 1
}
acc() { python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print(f\"{100*s['accuracy']:.2f}%\", {k: round(v, 3) for k, v in s.items() if k in ('finished', 'answered')})" $1; }
score() {   # <task> <seed> <model> <out>
  step $4 logs/checks/$(basename $(dirname $4))_$(basename $4 .json).log $PY scripts/dg_score_vllm.py \
      --config configs/setup2/$1_U_s$2.yaml --model $3 --max-new 1024 --out $4 && echo "[$(ts)] $4: $(acc $4)"; }
lane_fewshot() {   # <seed>
  local t; for t in gsm8k math; do
    step $O/fewshot_${t}_s$1.json logs/checks/fewshot_${t}_s$1.log $PY scripts/dg_fewshot_eval.py \
        --config configs/setup2/${t}_U_s$1.yaml --out $O/fewshot_${t}_s$1.json && echo "[$(ts)] few-shot $t s$1: $(acc $O/fewshot_${t}_s$1.json)"
  done; }
lane_dolly() {   # <seed>
  local d=$O/dolly_s$1
  step $d/train_info.json logs/checks/dolly_s$1_train.log $PY scripts/dg_train_from_traces.py \
      --config configs/setup2/gsm8k_U_s$1.yaml --traces $O/dolly_nomath_5238.json --out $d "${REC[@]}" || return 1
  score gsm8k $1 $d/merged $d/test_gsm8k.json; score math $1 $d/merged $d/test_math.json; }
lane_U() {   # <task> <seed>: same-pipeline reference
  local d=$O/U_$1_s$2 tr; tr=$(ls outputs/setup2/$1_U_s$2_*/teacher/train_standard.json | head -1)
  step $d/train_info.json logs/checks/U_$1_s$2_train.log $PY scripts/dg_train_from_traces.py \
      --config configs/setup2/$1_U_s$2.yaml --traces $tr --out $d "${REC[@]}" || return 1
  score $1 $2 $d/merged $d/test_$1.json; }
echo "[$(ts)] started; GPUs: $GPUS"
[[ -f $O/dolly_nomath_5238.json ]] || { echo "missing $O/dolly_nomath_5238.json (scripts/dolly_nomath.py)"; exit 1; }
for s in 123 124 125; do
  { lane_fewshot $s || echo "[$(ts)] few-shot s$s failed"; } & sleep 20
  { lane_dolly $s || echo "[$(ts)] Dolly s$s failed"; } & sleep 20
  { lane_U gsm8k $s || echo "[$(ts)] U gsm8k s$s failed"; } & sleep 20
  { lane_U math $s || echo "[$(ts)] U math s$s failed"; } & sleep 20
done
wait
echo "[$(ts)] CHECKS DONE"
