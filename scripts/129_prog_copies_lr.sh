#!/usr/bin/env bash
# m8 §72: the renamed-copies students on programs again at learning rate 2e-4 (B1r2; at 5e-4 four of six collapsed), RL
# from them (B5r2), and every vote on programs and cryptarithms with greedy replies, as Appendix A says. One worker per
# GPU of $GPUS takes the next job of the list; a GPU is used only after QUIET idle minutes, at most MAXG claimed in all.
#   setsid nohup scripts/129_prog_copies_lr.sh > logs/prog_copies_lr.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"1 2"}; QUIET=${QUIET:-3}; MAXG=${MAXG:-7}
C=/tmp/claude-1005/gpu_claims; PG=outputs/rg/prog; RG=outputs/rg/crypt; mkdir -p $C logs
JOBS=${JOBS:-"votes B:123 Q:123 B:124 Q:124 B:125 Q:125"}
TAKEN=$(mktemp -d /tmp/claude-1005/copies_lr.XXXXXX)
ts() { date '+%F %T'; }
idle() { local p m; p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1") || return 1
         m=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1") || return 1
         [[ -z ${p//[[:space:]]/} ]] && (( ${m//[[:space:]]/} >= NEED_MIB )); }
claim() {  # the same lock as scripts/126, 127 and 128
  ( flock 9; (( $(ls -d $C/[0-7] 2>/dev/null | wc -l) < MAXG )) && mkdir "$C/$1" 2>/dev/null ) 9> /tmp/claude-1005/gpu_claims.lock; }
get() { local n=0; while true; do if [[ ! -d $C/$1 ]] && idle $1; then n=$((n + 1)); else n=0; fi
        (( n > QUIET )) && claim $1 && return; sleep 60; done; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
rate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']; print({k: (v['solve_rate'], v['finished']) for k, v in d.items()})" $1; }
work() {   # <gpu>
  local g=$1 j m s
  step() {   # <marker> <log> <command...>: two tries; the GPU is given up if someone else is on it
    local marker=$1 log=$2 i; shift 2; mkdir -p "$(dirname "$log")"
    for i in 1 2; do
      [[ -f $marker ]] && return 0
      sleep 15; idle $g || { echo "[$(ts)] GPU $g is in use, waiting"; rmdir "$C/$g"; get $g; }
      echo "[$(ts)] GPU $g: $log"
      KK_MASTER_PORT=$((29830 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
      [[ -f $marker ]] && return 0
      echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"
    done; return 1; }
  score() { step $3/test/summary.json $3/test.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed $2 \
      --adapter $3/adapter --puzzles data/prog/p3_test.jsonl --out $3/test && echo "[$(ts)] $3: $(rate $3/test/summary.json)"; }
  vote() {   # <prog|crypt> <student> <seed> <adapter dir> <versions> <pool> <out>
    local x=(); [[ $1 == crypt ]] && x=(--versions $5)
    step $7/summary.json $7.log $PY scripts/rg_pilot.py --model $2 --max-tokens 8192 --seed $3 --temperature 0 \
        --adapter $4/adapter --puzzles $5 --out $7 \
      && echo "[$(ts)] $7: $(python3 -I scripts/rg_vote.py --task $1 --pool $6 "${x[@]}" --tries $7/tries.jsonl --ts 1,3,5 \
                             --out $7/votes.json)"; }
  get $g
  for j in $JOBS; do
    mkdir "$TAKEN/$j" 2>/dev/null || continue
    if [[ $j == votes ]]; then   # existing students: cryptarithm test votes, and the validation votes on programs (§49)
      for s in 123 124 125; do
        vote crypt B $s $RG/students/B5r_B_s$s data/rg/crypt_test_v5.jsonl data/rg/crypt_test.jsonl $RG/votes/greedy_B5r_B_s$s
        vote crypt Q $s $RG/students/B5r2_Q_s$s data/rg/crypt_test_v5.jsonl data/rg/crypt_test.jsonl $RG/votes/greedy_B5r2_Q_s$s
      done
      for m in B Q; do
        vote prog $m 123 $PG/students/B5_${m}_s123 data/prog/p3_val_v5.jsonl data/prog/p3_val.jsonl $PG/votes/greedy_val_B5_${m}_s123
      done
      continue
    fi
    m=${j%:*}; s=${j#*:}
    local c=$PG/students/B1r2_${m}_s$s r=$PG/students/B5r2_${m}_s$s
    step $c/train_meta.json $c/train.log $PY scripts/kk_sft.py --train-set $PG/train_sets/B1_rename3.jsonl --out $c --seed $s \
        --student $(mp $m) --plain-prompt --lr 2e-4 && score $m $s $c \
      && step $r/train_meta.json $r/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher $PG/T_train/tries.jsonl \
        --pool data/prog/p3_train.jsonl --student $(mp $m) --init-adapter $c/adapter --seed $s --out $r --micro-batch 2 \
        --epochs 1 --save-every 25 && score $m $s $r \
      && vote prog $m $s $r data/prog/p3_test_v5.jsonl data/prog/p3_test.jsonl $PG/votes/greedy_B5r2_${m}_s$s \
      || echo "[$(ts)] $j failed"
  done
  rmdir "$C/$g"; echo "[$(ts)] GPU $g released"; }
echo "[$(ts)] queued; GPUs $GPUS, each after $QUIET idle minutes, at most $MAXG GPUs claimed; jobs: $JOBS"
for g in $GPUS; do work $g & sleep 3; done
wait; rm -r "$TAKEN"
echo "[$(ts)] ALL DONE"
