#!/usr/bin/env bash
# m8 §46: pilot of three third-task candidates (zebra 4x3 additions, program-output prediction, hard DeepMath).
#   setsid nohup scripts/97_task_check.sh > logs/task_check.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PYD=.venv-dg/bin/python; PYR=.venv-r/bin/python; O=outputs/task_check; C=/tmp/claude-1005/gpu_claims; NEED_MIB=42000
GPUS=${GPUS:-"0 1 5 6 7"}; PAIRS=${PAIRS:-"0,1 5,6 6,7 5,7"}
mkdir -p $C $O logs/task_check
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {
  local pair=${1:-} g p a b
  while true; do
    if [[ -z $pair ]]; then
      for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done
    else
      for p in $PAIRS; do a=${p%,*}; b=${p#*,}
        idle $a && idle $b && mkdir $C/$a 2>/dev/null && { mkdir $C/$b 2>/dev/null && { echo $p; return; }; rmdir "${C:?}"/"${a:?}"; }
      done
    fi
    sleep 30
  done
}
step() {   # <pair|-> <marker> <log> <command...>
  local pair=$1 marker=$2 log=$3 i g x; shift 3
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick $([[ $pair == pair ]] && echo pair))
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
rate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']; print({k: (v['solve_rate'], v['finished'], v['mean_tokens']) for k, v in sorted(d.items())})" $1; }
pilot() {  # <model key> <task> <puzzles> [pair]
  local d=$O/${2}_$1
  step ${4:--} $d/summary.json $d.log $PYD scripts/rg_pilot.py --model $1 --puzzles $3 --out $d \
      $([[ ${4:-} == pair ]] && echo "--tp 2 --no-custom-allreduce") && echo "[$(ts)] $2 $1: $(rate $d/summary.json)"; }
reason() {  # <task> <puzzles>
  local d=$O/${1}_R
  step - $d/summary.json $d.log $PYR scripts/reason_eval.py --task $1 --puzzles $2 --out $d --max-tokens 16384 --seed 123 || return 1
  if [[ $1 == dmath ]]; then
    $PYD scripts/reason_dg_score.py --problems $2 --dir $d 2>/dev/null | sed "s/^/[$(ts)] dmath R (scored): /"
  else
    echo "[$(ts)] $1 R: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by group']; print({k: {b: v[b] for b in v if b.startswith('solve rate')} for k, v in sorted(d.items())})" $d/summary.json)"
  fi; }
echo "[$(ts)] started (GPUs $GPUS)"
{ pilot T prog data/prog/pilot.jsonl pair || echo "[$(ts)] prog T failed"; } & sleep 10
{ pilot T dmath data/dmath/pilot.jsonl pair || echo "[$(ts)] dmath T failed"; } & sleep 10
{ for x in "B prog data/prog/pilot.jsonl" "Q prog data/prog/pilot.jsonl" "B dmath data/dmath/pilot.jsonl" \
           "Q dmath data/dmath/pilot.jsonl" "Q zebra data/rg/pilot2_zebra.jsonl"; do set -- $x
    pilot $1 $2 $3 || echo "[$(ts)] $2 $1 failed"; done; } & sleep 10
{ for x in "prog data/prog/pilot.jsonl" "dmath data/dmath/pilot.jsonl" "zebra data/rg/pilot2_zebra.jsonl"; do set -- $x
    reason $1 $2 || echo "[$(ts)] $1 R failed"; done; } &
wait
echo "[$(ts)] TASK CHECK DONE"
