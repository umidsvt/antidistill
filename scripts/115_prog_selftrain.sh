#!/usr/bin/env bash
# m8 §60: self-training of Llama and Qwen on programs: 8 attempts per training program from the untrained student ->
# STaR (first attempt reaching the teacher's answer) and SelfMaj (first reaching its own majority answer) -> 3 seeds each.
#   setsid nohup scripts/115_prog_selftrain.sh > logs/prog_selftrain.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6"}; C=/tmp/claude-1005/gpu_claims
O=outputs/rg/prog; S=$O/selftrain; DP=data/prog/p3; mkdir -p $C $S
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
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
rate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); v=next(iter(d['by_level'].values())); print({k: v[k] for k in ('solve_rate','solved_at_least_once','readable','finished','mean_tokens')}, d['minutes'], 'min')" $1; }
student() {   # <B|Q> <STaR|SelfMaj> <set> <seed>
  local d=$O/students/$2_$1_s$4
  step $d/train_meta.json $d/train.log $PY scripts/kk_sft.py --train-set $3 --out $d --seed $4 --student $(mp $1) --plain-prompt \
    && step $d/test/summary.json $d/test.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed $4 \
        --adapter $d/adapter --puzzles ${DP}_test.jsonl --out $d/test \
    && echo "[$(ts)] $2 $1 s$4: $(rate $d/test/summary.json)" || echo "[$(ts)] $2 $1 s$4 failed"; }
lane() {   # <B|Q>
  local m=$1 p s tries=""
  for p in 1 2 3 4; do
    { step $S/tries_${m}_part$p/summary.json $S/tries_${m}_part$p.log $PY scripts/rg_pilot.py --model $m --k 8 --temperature 0.8 \
        --max-tokens 8192 --seed 123 --puzzles ${DP}_train_part$p.jsonl --out $S/tries_${m}_part$p \
        && echo "[$(ts)] attempts $m part $p: $(rate $S/tries_${m}_part$p/summary.json)" || echo "[$(ts)] attempts $m part $p failed"; } &
    sleep 15; tries="$tries $S/tries_${m}_part$p/tries.jsonl"
  done
  wait
  for p in 1 2 3 4; do [[ -f $S/tries_${m}_part$p/summary.json ]] || { echo "[$(ts)] $m: attempts incomplete, stopping"; return 1; }; done
  python3 -I scripts/reason_star_set.py --task prog --plain --tries $tries --teacher $O/T_train/tries.jsonl --out $S/star_$m.jsonl >/dev/null \
    && python3 -I scripts/reason_star_set.py --task prog --plain --tries $tries --teacher $O/T_train/tries.jsonl --target majority \
        --out $S/selfmaj_$m.jsonl >/dev/null || { echo "[$(ts)] $m: building the sets failed"; return 1; }
  echo "[$(ts)] sets $m: STaR $(tr -d '\n' < $S/star_$m.report.json)"; echo "[$(ts)] sets $m: SelfMaj $(tr -d '\n' < $S/selfmaj_$m.report.json)"
  for s in 123 124 125; do
    student $m STaR $S/star_$m.jsonl $s & sleep 10
    student $m SelfMaj $S/selfmaj_$m.jsonl $s & sleep 10
  done
  wait; }
echo "[$(ts)] started; GPUs $GPUS"
lane Q & sleep 20
lane B &
wait
echo "[$(ts)] PROG SELF-TRAINING DONE"
