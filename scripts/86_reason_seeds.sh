#!/usr/bin/env bash
# Reasoning student on the knights puzzles (results/m8_audit_design.md §42): B1 at lr 2e-4, then seeds 124-125 of I0, U
# and STaR. A job queue over WORKERS (one GPU per job); each job waits until its GPU is free of other processes.
#   setsid nohup scripts/86_reason_seeds.sh > logs/reasoning/seeds.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-r/bin/python; O=outputs/reasoning; NEED_MIB=42000; TEST=data/kk/step2_test.jsonl; WORKERS=${WORKERS:-"0 1 2 3"}
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
attempt() {   # <gpu> <marker> <log> <command...>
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
rate() { $PY -c "import json; d=json.load(open('$1'))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})"; }
job() {   # <gpu> <kind> <seed>
  local g=$1 kind=$2 s=$3 d set extra=()
  case $kind in
    i0) d=$O/I0_kk_s$s
        attempt $g $d/summary.json $d.log $PY scripts/reason_eval.py --task kk --puzzles $TEST --out $d --seed $s || return 1
        echo "[$(ts)] I0 s$s: $(rate $d/summary.json)"; return 0 ;;
    b1) d=$O/B1lr2_kk_s$s; set=outputs/kk_phase1/train_sets/B1_answers.jsonl; extra=(--lr 2e-4) ;;
    u) d=$O/U_kk_s$s; set=outputs/kk_step2/train_sets/U.jsonl ;;
    star) d=$O/STaR_kk_s$s; set=$O/sets/star_kk.jsonl; extra=(--max-length 17408) ;;
  esac
  attempt $g $d/train_meta.json $d/train.log $PY scripts/reason_sft.py --task kk --train-set $set --out $d --seed $s \
      "${extra[@]}" || return 1
  attempt $g $d/test/summary.json $d/test.log $PY scripts/reason_eval.py --task kk --puzzles $TEST --adapter $d/adapter \
      --out $d/test --seed $s || return 1
  echo "[$(ts)] $kind s$s: $(rate $d/test/summary.json)"
}
Q=logs/reasoning/seeds_jobs.txt; QN=logs/reasoning/seeds_jobs.next
[[ -f $Q ]] || printf '%s\n' "b1 123" "u 124" "u 125" "star 124" "star 125" "i0 124" "i0 125" > $Q
[[ -f $QN ]] || echo 0 > $QN
next_job() { ( flock 9; local n; n=$(cat $QN); echo $((n + 1)) > $QN; sed -n "$((n + 1))p" $Q ) 9> logs/reasoning/seeds_jobs.lock; }
worker() { local g=$1 line; while line=$(next_job) && [[ -n $line ]]; do job $g $line || echo "[$(ts)] JOB FAILED: $line"; done; }
echo "[$(ts)] started on GPUs $WORKERS"
for g in $WORKERS; do worker $g & done
wait
echo "[$(ts)] SEEDS DONE"
