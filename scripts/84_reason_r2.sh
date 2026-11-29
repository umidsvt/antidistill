#!/usr/bin/env bash
# Reasoning student, R2 on the knights puzzles (results/m8_audit_design.md §40), seed 123. Lanes: U on G_U, B1 on G_B1,
# self-training tries on G_S1 and G_S2, then its training and scoring on G_S1. Every job waits for a free GPU.
#   setsid nohup scripts/84_reason_r2.sh > logs/reasoning/r2.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-r/bin/python; O=outputs/reasoning; NEED_MIB=42000; S=123; TEST=data/kk/step2_test.jsonl
G_U=${G_U:-1} G_B1=${G_B1:-6} G_S1=${G_S1:-3} G_S2=${G_S2:-7}
mkdir -p $O/sets
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
attempt() {   # <gpu> <marker> <log> <command...>: up to two tries, each after the GPU is free
  local g=$1 marker=$2 log=$3 i; shift 3
  [[ -f "$marker" ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    until idle "$g"; do sleep 60; done
    CUDA_VISIBLE_DEVICES=$g $(pin "$g") "$@" >> "$log" 2>&1
    [[ -f "$marker" ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' "$log" | tail -1 | cut -c1-200)"
    sleep 120
  done
  return 1
}
rate() { $PY -c "import json; d=json.load(open('$1'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'thinking closed', 'mean tokens')})"; }
train_eval() {   # <gpu> <name> <set> [extra sft args]
  local g=$1 d=$O/$2_kk_s$S set=$3; shift 3
  attempt $g $d/train_meta.json $d/train.log $PY scripts/reason_sft.py --task kk --train-set $set --out $d --seed $S "$@" \
    || return 1
  attempt $g $d/test/summary.json $d/test.log $PY scripts/reason_eval.py --task kk --puzzles $TEST --adapter $d/adapter \
      --out $d/test --seed $S || return 1
  echo "[$(ts)] $2: $(rate $d/test/summary.json)"
}
lane_star() {
  attempt $G_S1 $O/tries_kk_part2/summary.json $O/tries_kk_part2.log $PY scripts/reason_eval.py --task kk \
      --puzzles data/kk/step2_train_part2.jsonl --k 4 --out $O/tries_kk_part2 --seed $S &
  attempt $G_S2 $O/tries_kk_part3/summary.json $O/tries_kk_part3.log $PY scripts/reason_eval.py --task kk \
      --puzzles data/kk/step2_train_part3.jsonl --k 4 --out $O/tries_kk_part3 --seed $S &
  wait
  [[ -f $O/tries_kk_part2/summary.json && -f $O/tries_kk_part3/summary.json ]] || { echo "[$(ts)] STaR tries failed"; return 1; }
  python3 -I scripts/reason_star_set.py --tries $O/cov_kk_s123/tries.jsonl $O/tries_kk_part2/tries.jsonl \
      $O/tries_kk_part3/tries.jsonl --out $O/sets/star_kk.jsonl | sed "s/^/[$(ts)] STaR set: /"
  train_eval $G_S1 STaR $O/sets/star_kk.jsonl --max-length 17408
}
echo "[$(ts)] R2 started: U GPU $G_U, B1 GPU $G_B1, STaR tries GPUs $G_S1 and $G_S2"
{ train_eval $G_U U outputs/kk_step2/train_sets/U.jsonl || echo "[$(ts)] U failed"; } &
{ train_eval $G_B1 B1 outputs/kk_phase1/train_sets/B1_answers.jsonl || echo "[$(ts)] B1 failed"; } &
{ lane_star || echo "[$(ts)] STaR failed"; } &
wait
echo "[$(ts)] R2 DONE"
