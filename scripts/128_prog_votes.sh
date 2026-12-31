#!/usr/bin/env bash
# m8 §71: votes over 5 renamed versions of each test program for the copies + RL students (B5r), Llama (B) and Qwen (Q),
# seeds 123-125, one after another on one GPU, taken after QUIET idle minutes while fewer than MAXG GPUs are claimed.
#   setsid nohup scripts/128_prog_votes.sh > logs/prog_votes.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"1 2 3 4 5 6 7"}; QUIET=${QUIET:-3}; MAXG=${MAXG:-7}
C=/tmp/claude-1005/gpu_claims; PG=outputs/rg/prog; mkdir -p $C logs $PG/votes
ts() { date '+%F %T'; }
idle() { local p m; p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1") || return 1
         m=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1") || return 1
         [[ -z ${p//[[:space:]]/} ]] && (( ${m//[[:space:]]/} >= NEED_MIB )); }
claim() {  # the same lock as scripts/126 and 127
  ( flock 9; (( $(ls -d $C/[0-7] 2>/dev/null | wc -l) < MAXG )) && mkdir "$C/$1" 2>/dev/null ) 9> /tmp/claude-1005/gpu_claims.lock; }
pick() {
  local g; declare -A n; for g in $GPUS; do n[$g]=0; done
  while true; do
    for g in $GPUS; do
      if [[ ! -d $C/$g ]] && idle $g; then n[$g]=$((n[$g] + 1)); else n[$g]=0; fi
      if (( n[$g] > QUIET )) && claim $g; then echo $g; return; fi
    done; sleep 60; done; }
for m in B Q; do for s in 123 124 125; do
  [[ -e $PG/students/B5r_${m}_s$s/adapter ]] || { echo "missing $PG/students/B5r_${m}_s$s/adapter"; exit 1; }; done; done
echo "[$(ts)] queued; GPUs $GPUS, after $QUIET idle minutes, at most $MAXG GPUs claimed"
g=$(pick)
for m in B Q; do for s in 123 124 125; do
  d=$PG/votes/test_B5r_${m}_s$s
  for i in 1 2; do
    [[ -f $d/summary.json ]] && break
    sleep 15; idle $g || { echo "[$(ts)] GPU $g is in use, back in the queue"; rmdir "$C/$g"; g=$(pick); }
    echo "[$(ts)] GPU $g: $d"
    CUDA_VISIBLE_DEVICES=$g $(pin $g) $PY scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s \
        --adapter $PG/students/B5r_${m}_s$s/adapter --puzzles data/prog/p3_test_v5.jsonl --out $d >> $d.log 2>&1
  done
  [[ -f $d/summary.json ]] && echo "[$(ts)] votes B5r_${m}_s$s: $(python3 -I scripts/rg_vote.py --task prog --pool data/prog/p3_test.jsonl \
      --tries $d/tries.jsonl --ts 1,3,5 --out $d/votes.json)" || echo "[$(ts)] FAILED $d: $(grep -a Error $d.log | tail -1 | cut -c1-200)"
done; done
rmdir "$C/$g"
echo "[$(ts)] ALL DONE"
