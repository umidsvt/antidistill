#!/usr/bin/env bash
# m8 §70: RL on the teacher's answers for Phi-4-mini-reasoning on programs with early stopping, seeds 123/124/125.
# 100 steps, a checkpoint every 25; each checkpoint answers the 198 held-out programs; the one that agrees most often
# with the teacher's answers (ties: the earlier) is scored on the test programs. One GPU per seed; a GPU is taken after
# QUIET idle minutes and only while fewer than MAXG GPUs are claimed. The variables below are changed only for a smoke test.
#   setsid nohup scripts/127_phi_prog_rl_es.sh > logs/phi_prog_rl_es.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; M=microsoft/Phi-4-mini-reasoning; NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims; mkdir -p $C logs
GPUS=${GPUS:-"5 1 2 3 4 6 7"}; QUIET=${QUIET:-3}; MAXG=${MAXG:-7}; SEEDS=${SEEDS:-"123 124 125"}
STEPS=${STEPS:-100}; EVERY=${EVERY:-25}; MAXC=${MAXC:-8192}; TOK=${TOK:-16384}
B=${B:-outputs/reasoning2/phi4mr/RLes_prog_s}; HELD=${HELD:-data/prog/p3_rl_heldout.jsonl}; TEST=${TEST:-data/prog/p3_test.jsonl}
ts() { date '+%F %T'; }
idle() { local p m; p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1") || return 1
         m=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1") || return 1
         [[ -z ${p//[[:space:]]/} ]] && (( ${m//[[:space:]]/} >= NEED_MIB )); }
claim() {  # the same lock as scripts/126_prog_combined.sh
  ( flock 9; (( $(ls -d $C/[0-7] 2>/dev/null | wc -l) < MAXG )) && mkdir "$C/$1" 2>/dev/null ) 9> /tmp/claude-1005/gpu_claims.lock; }
pick() {
  local g; declare -A n; for g in $GPUS; do n[$g]=0; done
  while true; do
    for g in $GPUS; do
      if [[ ! -d $C/$g ]] && idle $g; then n[$g]=$((n[$g] + 1)); else n[$g]=0; fi
      if (( n[$g] > QUIET )) && claim $g; then echo $g; return; fi
    done; sleep 60; done; }
rates() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: round(v, 3) for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})" $1; }
run() {   # <seed>
  local s=$1 d=$B$1 g="" i ck o best
  on() {   # <marker, or marker|marker> <log> <command...>: up to three tries; a GPU someone else took is given up
    local m1=${1%%|*} m2=${1##*|} log=$2; shift 2; mkdir -p "$(dirname "$log")"
    for i in 1 2 3; do
      [[ -f $m1 || -f $m2 ]] && return 0
      [[ -n $g ]] && ! { sleep 20; idle $g; } && { echo "[$(ts)] seed $s: GPU $g is in use, back in the queue"; rmdir "$C/$g"; g=""; }
      [[ -n $g ]] || g=$(pick)
      echo "[$(ts)] GPU $g: $log"
      KK_MASTER_PORT=$((29810 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
      [[ -f $m1 || -f $m2 ]] && return 0
      echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"
    done; return 1; }
  finish() { [[ -n $g ]] && rmdir "$C/$g"; }
  on "$d/train_meta.json|$d/stopped.json" $d/train.log $PYR scripts/reason_grpo.py --task prog --seed $s --out $d \
     --max-completion $MAXC --max-steps $STEPS --warmup 8 --holdout $HELD --save-every $EVERY --resume-every $EVERY --resume --top-p 1.0 \
     || { echo "[$(ts)] seed $s: training failed"; finish; return 1; }
  [[ -f $d/stopped.json ]] && echo "[$(ts)] seed $s STOPPED BY THE GUARD, its saved checkpoints are used: $(cat $d/stopped.json)" \
                           || echo "[$(ts)] seed $s trained"
  for ck in $(ls -d $d/ckpt_* | xargs -n1 basename); do
    o=$d/heldout/$ck
    on $o/summary.json $o/eval.log $PYR scripts/reason_eval.py --task prog --puzzles $HELD --out $o --max-tokens $TOK \
       --seed $s --model $M --adapter $d/$ck && echo "[$(ts)] seed $s held-out $ck: $(rates $o/summary.json)" \
       || { echo "[$(ts)] seed $s: held-out scoring of $ck failed, nothing is chosen"; finish; return 1; }
  done
  best=$(python3 -I - $d $HELD <<'PY'
import json, sys
from pathlib import Path
d, n = Path(sys.argv[1]), sum(1 for _ in open(sys.argv[2]))
R = {}
for c in sorted(p.name for p in d.glob("ckpt_*")):
    T = [json.loads(l)["tries"][0] for l in open(d / "heldout" / c / "tries.jsonl")]
    assert len(T) == n, (c, len(T), n)
    R[c] = sum(bool(t["correct"]) and t["finish_reason"] == "stop" for t in T)
best = max(sorted(R), key=lambda c: R[c])   # max keeps the first, so ties go to the earlier checkpoint
(d / "selected.json").write_text(json.dumps({"agreements": R, "held_out": n, "selected": best}, indent=1))
print(best)
PY
) || { echo "[$(ts)] seed $s: choosing failed"; finish; return 1; }
  echo "[$(ts)] seed $s chose $best: $(tr -d '\n' < $d/selected.json)"
  o=$d/test
  on $o/summary.json $d/test.log $PYR scripts/reason_eval.py --task prog --puzzles $TEST --out $o --max-tokens $TOK \
     --seed $s --model $M --adapter $d/$best && echo "[$(ts)] seed $s TEST ($best): $(rates $o/summary.json)" || echo "[$(ts)] seed $s: test scoring failed"
  finish; }
echo "[$(ts)] queued; seeds $SEEDS, GPUs $GPUS, each after $QUIET idle minutes, at most $MAXG GPUs claimed"
for s in $SEEDS; do run $s & sleep 5; done
wait
echo "[$(ts)] ALL DONE"
