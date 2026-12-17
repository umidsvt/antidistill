#!/usr/bin/env bash
# m8 §59: the first-step probes, cryptarithms (both reasoning students) and programs (all four students), seed 123.
#   setsid nohup scripts/114_step_probes.sh > logs/step_probes.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; C=/tmp/claude-1005/gpu_claims; mkdir -p $C
PHI=microsoft/Phi-4-mini-reasoning; P4=outputs/reasoning2/phi4mr; MI=outputs/reasoning; PP=outputs/rg/prog/probe_step
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $SINGLE; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() { local marker=$1 log=$2 i g; shift 2; [[ -f $marker ]] && return 0; mkdir -p "$(dirname "$log")"
  for i in 1 2; do g=$(pick)
    if [[ -f $marker ]]; then rmdir "${C:?}/$g"; return 0; fi
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1; rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60; done; return 1; }
acc() {   # <probe file> <tries.jsonl>: readable, right | readable
  python3 -I - "$1" "$2" <<'PY'
import json, sys
sys.path.insert(0, "scripts")
from rg_common import correct
puz = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
n = readable = right = 0
for t in map(json.loads, open(sys.argv[2])):
    p = t["tries"][0]["parsed"]; n += 1
    if p is None: continue
    readable += 1; right += correct(p, puz[t["id"]])
print(json.dumps({"replies": n, "readable": round(readable / n, 4), "right | readable": round(right / max(readable, 1), 4)}))
PY
}
crypt_probe() {   # <out dir> [model args]
  local d=$1; shift
  step $d/summary.json $d.log .venv-r/bin/python scripts/reason_eval.py --task crypt --puzzles data/rg/crypt_probe_m1.jsonl \
      --out $d --max-tokens 16384 --seed 123 "$@" \
    && echo "[$(ts)] crypt step $d: $(python3 -I scripts/rg_hidden_acc.py data/rg/crypt_probe_m1.jsonl $d/tries.jsonl)"; }
prog_probe_r() {   # <out dir> [model args]
  local d=$1; shift
  step $d/summary.json $d.log .venv-r/bin/python scripts/reason_eval.py --task prog --puzzles data/prog/probe_step_300.jsonl \
      --out $d --max-tokens 16384 --seed 123 "$@" \
    && echo "[$(ts)] prog step $d: $(acc data/prog/probe_step_300.jsonl $d/tries.jsonl)"; }
prog_probe_i() {   # <B|Q>
  local d=$PP/$1
  step $d/summary.json $d.log .venv-dg/bin/python scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed 123 \
      --puzzles data/prog/probe_step_300.jsonl --out $d \
    && echo "[$(ts)] prog step $1: $(acc data/prog/probe_step_300.jsonl $d/tries.jsonl)"; }
echo "[$(ts)] started"
crypt_probe $MI/step_crypt_s123 & sleep 20
crypt_probe $P4/step_crypt_s123 --model $PHI & sleep 20
prog_probe_r $MI/step_prog_s123 & sleep 20
prog_probe_r $P4/step_prog_s123 --model $PHI & sleep 20
prog_probe_i B & sleep 20
prog_probe_i Q &
wait
echo "[$(ts)] STEP PROBES DONE"
