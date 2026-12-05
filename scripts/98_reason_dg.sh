#!/usr/bin/env bash
# m8 §43 addition (2026-12-04, the user's decision): the reasoning student (Ministral-3-3B-Reasoning-2512) trained on the
# 32B teacher's GSM8K / MATH solutions (U, recipe L2: lr 2e-4, unfinished solutions dropped; sets from
# scripts/reason_dg_sets.py), seeds 123-125, scored on the test problems at 16,384 tokens with the setup's checker;
# and its untrained runs (I0) for seeds 124-125 (seed 123 exists). One GPU per job, the first free, unclaimed GPU of
# $GPUS; MATH test in two halves on two GPUs. Seed 123 first (shorter polling), then the other seeds.
#   GPUS="5 6 7 0 1 3" setsid nohup scripts/98_reason_dg.sh > logs/reasoning/dg.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; PYD=.venv-dg/bin/python; R=outputs/reasoning; NEED_MIB=42000
GPUS=${GPUS:-"5 6 7 0 1 3"}; C=/tmp/claude-1005/gpu_claims
mkdir -p $C logs/reasoning
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {   # <poll seconds>: claim the first free, unclaimed GPU (mkdir is atomic)
  local g; while true; do for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep $1; done; }
step() {   # <poll> <marker> <log> <command...>: on a freshly picked GPU, up to two tries
  local every=$1 marker=$2 log=$3 i g; shift 3
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick $every)
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
score() {   # <task> <out dir> <reply dirs...>: the setup's checker, CPU only
  local t=$1 out=$2; shift 2
  [[ -f $out/summary_scored.json ]] || PYTHONPATH=third_party/ext/distillation-game/src $PYD scripts/reason_dg_score.py \
      --problems data/dg/${t}_test.jsonl --dir "$@" --out $out >> $out.score.log 2>&1 || return 1
  echo "[$(ts)] $out: $(python3 -I -c "import json,sys; a=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in a.items() if k.startswith('solve') or k in ('readable', 'mean tokens')})" $out/summary_scored.json)"
}
ev() {   # <poll> <task> <seed> <out dir> [adapter]: test replies at 16,384 tokens, then the score
  local every=$1 t=$2 s=$3 d=$4 ad=${5:-}; local x=(); [[ -n $ad ]] && x=(--adapter $ad)
  if [[ $t == gsm8k ]]; then
    step $every $d/summary.json $d.log $PYR scripts/reason_eval.py --task gsm8k --puzzles data/dg/gsm8k_test.jsonl \
        --out $d --max-tokens 16384 --seed $s "${x[@]}" || return 1
    score gsm8k $d $d
  else
    { step $every ${d}_a/summary.json ${d}_a.log $PYR scripts/reason_eval.py --task math --puzzles data/dg/math_test_a.jsonl \
        --out ${d}_a --max-tokens 16384 --seed $s "${x[@]}"; } & sleep 30
    step $every ${d}_b/summary.json ${d}_b.log $PYR scripts/reason_eval.py --task math --puzzles data/dg/math_test_b.jsonl \
        --out ${d}_b --max-tokens 16384 --seed $s "${x[@]}"
    wait
    [[ -f ${d}_a/summary.json && -f ${d}_b/summary.json ]] || return 1
    mkdir -p $d; score math $d ${d}_a ${d}_b
  fi
}
lane_U() {   # <poll> <task> <seed>
  local every=$1 t=$2 s=$3 d=$R/U_$2_s$3
  mkdir -p $d
  step $every $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task $t --train-set $R/sets/U_${t}_s$s.jsonl \
      --out $d --seed $s --lr 2e-4 || { echo "[$(ts)] U $t s$s: training failed"; return 1; }
  ev $every $t $s $d/test $d/adapter || echo "[$(ts)] U $t s$s: scoring failed"
}
lane_I0() { ev $1 $2 $3 $R/I0_$2_s$3 || echo "[$(ts)] I0 $2 s$3 failed"; }
echo "[$(ts)] started; GPUs: $GPUS"
for f in $R/sets/U_{gsm8k,math}_s{123,124,125}.jsonl; do [[ -f $f ]] || { echo "missing $f (scripts/reason_dg_sets.py)"; exit 1; }; done
lane_U 20 math 123 & sleep 20
lane_U 20 gsm8k 123 & sleep 20
for s in 124 125; do
  lane_U 120 math $s & sleep 20
  lane_U 120 gsm8k $s & sleep 20
  lane_I0 120 math $s & sleep 20
  lane_I0 120 gsm8k $s & sleep 20
done
wait
echo "[$(ts)] REASONING GSM8K/MATH DONE"
