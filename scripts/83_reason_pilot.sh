#!/usr/bin/env bash
# Reasoning student, R1 pilot (results/m8_audit_design.md §40). Lanes on GPUs G_KK, G_CR, G_PR (one GPU each, never
# one another person is using); every job waits for its GPU to be free.
#   setsid nohup scripts/83_reason_pilot.sh > logs/reasoning/pilot.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=.venv-r/bin/python; O=outputs/reasoning; NEED_MIB=42000; G_KK=${G_KK:-1} G_CR=${G_CR:-6} G_PR=${G_PR:-7}
mkdir -p $O
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
run() {   # <gpu> <task> <puzzles> <out> [extra]
  local g=$1 t=$2 p=$3 d=$4 i; shift 4
  for i in 1 2; do
    [[ -f $d/summary.json ]] && break
    until idle $g; do sleep 60; done
    CUDA_VISIBLE_DEVICES=$g $(pin $g) $PY scripts/reason_eval.py --task $t --puzzles $p --out $d "$@" >> $d.log 2>&1
  done
  echo "[$(ts)] $d: $($PY -c "import json; d=json.load(open('$d/summary.json'))['all']; print({k: v for k, v in d.items() if k.startswith('solve') or k in ('readable', 'thinking closed', 'mean tokens')})" 2>/dev/null || echo FAILED)"
}
echo "[$(ts)] reasoning pilot started: knights GPU $G_KK, cryptarithms GPU $G_CR, bootstrap measures GPU $G_PR"
run $G_KK kk data/kk/step2_test.jsonl $O/I0_kk_s123 &
run $G_CR crypt data/rg/crypt_test.jsonl $O/I0_crypt_s123 &
{ run $G_PR kk data/kk/step2_train_first500.jsonl $O/cov_kk_s123 --k 4
  run $G_PR crypt data/rg/crypt_train_first500.jsonl $O/cov_crypt_s123 --k 4
  run $G_PR kk data/kk/probe_m1_300.jsonl $O/step_kk_s123
  run $G_PR crypt data/rg/crypt_probe_m1.jsonl $O/step_crypt_s123; } &
wait
echo "[$(ts)] REASON PILOT DONE"
