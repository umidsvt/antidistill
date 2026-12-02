#!/usr/bin/env bash
# Fresh knights test set (results/m8_audit_design.md §45): score the frozen Llama and Qwen students on
# data/kk/fresh_test.jsonl. Queued: starts when the launchers 93 and 94 have ended; at most 4 GPUs at a time, only free
# ones (claim directories shared with 93/94). DRY=1 prints the commands and checks that every adapter exists.
#   setsid nohup scripts/95_fresh_test.sh > logs/fresh_test.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=.venv-dg/bin/python; TEST=data/kk/fresh_test.jsonl; OUT=outputs/kk_fresh; NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims
GPUS=${GPUS:-"0 1 3 4 5 6 7"}; DRY=${DRY:-0}; mkdir -p "$C" logs/fresh "$OUT"
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle "$g" && mkdir "$C/$g" 2>/dev/null && { echo "$g"; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  if [[ $DRY == 1 ]]; then echo "$*"; return 0; fi
  for i in 1 2; do
    g=$(pick); CUDA_VISIBLE_DEVICES=$g $(pin "$g") "$@" >> "$log" 2>&1
    rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a Error "$log" | tail -1 | cut -c1-200)"; sleep 60
  done; return 1; }
ev() {   # <name> <model> <seed> [adapter]
  local o=$OUT/$1_s$3 a=()
  if [[ -n "${4:-}" ]]; then a=(--adapter "$4"); [[ -d $4 ]] || { echo "[$(ts)] MISSING adapter $4"; return 1; }; fi
  step "$o/summary.json" "logs/fresh/$1_s$3.log" $PY scripts/kk_eval.py --puzzles $TEST --seed "$3" --student "$2" "${a[@]}" --out "$o"; }
lane() {   # <l|q> <seed>
  local t=$1 s=$2 m U B1 B5 CO CR v P=outputs/kk_phase2/students P1=outputs/kk_phase1/students
  if [[ $t == l ]]; then m=unsloth/Llama-3.2-3B-Instruct; U=outputs/kk_step2/students/Uinst_s$s/adapter
    B1=$P1/B1_s$s/adapter; B5=$P1/B5_s$s/adapter; CO=$P/I6c2_rename_s$s/adapter; CR=$P/I6c2_renamerl_s$s/adapter
  else m=Qwen/Qwen2.5-3B-Instruct; U=$P/QU_s$s/adapter
    B1=$P/QB1_s$s/adapter; B5=$P/QB5_s$s/adapter; CO=$P/QI6c2_rename_s$s/adapter; CR=$P/QI6c2_renamerl_s$s/adapter; fi
  ev "${t}_I0" $m "$s" && ev "${t}_B1" $m "$s" "$B1" && ev "${t}_B5" $m "$s" "$B5" && ev "${t}_COP" $m "$s" "$CO" \
    && ev "${t}_COPRL" $m "$s" "$CR" || return 1
  v=$OUT/${t}_VOTES_s$s
  step "$v/summary.json" "logs/fresh/${t}_VOTES_s$s.log" $PY scripts/kk_refine.py --adapter "$CR" --student $m --puzzles $TEST \
      --out "$v" --tta 5 --sweeps 0 --seed "$s" || return 1
  ev "${t}_U" $m "$s" "$U"; }
if [[ $DRY == 1 ]]; then for t in l q; do for s in 123 124 125; do lane $t $s || exit 1; done; done; exit 0; fi
echo "[$(ts)] queued behind scripts 93 and 94"
while pgrep -u "$USER" -f "bash scripts/93_review_runs.sh" > /dev/null || pgrep -u "$USER" -f "bash scripts/94_stage2.sh" > /dev/null; do sleep 300; done
echo "[$(ts)] the earlier launchers have ended: starting"
for t in l q; do for s in 123 124 125; do
  while (( $(jobs -rp | wc -l) >= 4 )); do sleep 20; done
  { lane $t $s && echo "[$(ts)] lane $t s$s done" || echo "[$(ts)] lane $t s$s failed"; } & sleep 10
done; done
wait
python3 -I scripts/kk_fresh_table.py && echo "[$(ts)] FRESH TEST DONE"
