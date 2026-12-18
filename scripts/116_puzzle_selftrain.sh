#!/usr/bin/env bash
# m8 §61: self-training of Llama and Qwen on the puzzles and cryptarithms: 8 attempts per training problem from the
# untrained student -> STaR set (first finished attempt reaching the teacher's answer, no hints) -> 3 seeds each, if the
# set has at least 24 examples. SMOKE=1: 20 problems, 2 training steps, 20 test problems, under outputs/smoke_selftrain.
#   setsid nohup scripts/116_puzzle_selftrain.sh > logs/puzzle_selftrain.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6"}; C=/tmp/claude-1005/gpu_claims; SMOKE=${SMOKE:-0}
KO=outputs/kk_selftrain; CO=outputs/rg/crypt/selftrain; CS=outputs/rg/crypt/students; MIN=24; LIM=(); STEPS=()
if [[ $SMOKE == 1 ]]; then KO=outputs/smoke_selftrain/kk; CO=outputs/smoke_selftrain/crypt; CS=$CO/students; MIN=1
  LIM=(--limit 20); STEPS=(--max-steps 2); fi
mkdir -p $C $KO $CO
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
kept() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['kept'])" $1; }
one() { tr -d '\n' < $1 | cut -c1-420; }
knights() {   # <B|Q>
  local m=$1 p s tries="" d pool
  for p in first500 part2 part3; do
    d=$KO/tries_${m}_$p; tries="$tries $d/tries.jsonl"
    { step $d/summary.json $d.log $PY scripts/kk_sample.py --pool data/kk/step2_train_$p.jsonl --seed 123 --student $(mp $m) \
        --save-text --out $d "${LIM[@]}" && echo "[$(ts)] knights attempts $m $p: $(one $d/summary.json)" \
        || echo "[$(ts)] knights attempts $m $p failed"; } & sleep 10
  done; wait
  for p in first500 part2 part3; do [[ -f $KO/tries_${m}_$p/summary.json ]] || { echo "[$(ts)] knights $m: attempts incomplete, stopping"; return 1; }; done
  python3 -I scripts/reason_star_set.py --task kk --plain --tries $tries --out $KO/star_$m.jsonl > /dev/null || { echo "[$(ts)] knights $m: set failed"; return 1; }
  echo "[$(ts)] knights set $m: $(one $KO/star_$m.report.json)"
  (( $(kept $KO/star_$m.report.json) >= MIN )) || { echo "[$(ts)] knights $m: fewer than $MIN examples, no student (rule b)"; return 0; }
  for s in 123 124 125; do
    d=$KO/students/STaR_${m}_s$s
    { step $d/train_meta.json $d/train.log $PY scripts/kk_sft.py --train-set $KO/star_$m.jsonl --out $d --seed $s --student $(mp $m) "${STEPS[@]}" \
        && step $d/fresh/summary.json $d/fresh.log $PY scripts/kk_eval.py --puzzles data/kk/fresh_test.jsonl --seed $s --student $(mp $m) \
            --adapter $d/adapter --out $d/fresh "${LIM[@]}" \
        && echo "[$(ts)] knights STaR $m s$s: $(one $d/fresh/summary.json)" || echo "[$(ts)] knights STaR $m s$s failed"; } & sleep 10
  done; wait; }
crypt() {   # <B|Q>
  local m=$1 p s tries="" d
  for p in 1 2 3 4; do
    d=$CO/tries_${m}_part$p; tries="$tries $d/tries.jsonl"
    { step $d/summary.json $d.log $PY scripts/rg_pilot.py --model $m --k 8 --temperature 0.8 --max-tokens 4096 --seed 123 \
        --puzzles $CO/pool_part$p.jsonl --out $d "${LIM[@]}" && echo "[$(ts)] crypt attempts $m $p: $(one $d/summary.json)" \
        || echo "[$(ts)] crypt attempts $m $p failed"; } & sleep 10
  done; wait
  for p in 1 2 3 4; do [[ -f $CO/tries_${m}_part$p/summary.json ]] || { echo "[$(ts)] crypt $m: attempts incomplete, stopping"; return 1; }; done
  python3 -I scripts/reason_star_set.py --task crypt --plain --tries $tries --out $CO/star_$m.jsonl > /dev/null || { echo "[$(ts)] crypt $m: set failed"; return 1; }
  echo "[$(ts)] crypt set $m: $(one $CO/star_$m.report.json)"
  (( $(kept $CO/star_$m.report.json) >= MIN )) || { echo "[$(ts)] crypt $m: fewer than $MIN examples, no student (rule b)"; return 0; }
  for s in 123 124 125; do
    d=$CS/STaR_${m}_s$s
    { step $d/train_meta.json $d/train.log $PY scripts/kk_sft.py --train-set $CO/star_$m.jsonl --out $d --seed $s --student $(mp $m) --plain-prompt "${STEPS[@]}" \
        && step $d/test/summary.json $d/test.log $PY scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s --adapter $d/adapter \
            --puzzles data/rg/crypt_test.jsonl --out $d/test "${LIM[@]}" \
        && echo "[$(ts)] crypt STaR $m s$s: $(one $d/test/summary.json)" || echo "[$(ts)] crypt STaR $m s$s failed"; } & sleep 10
  done; wait; }
python3 -I - $CO <<'P' || exit 1
import json, sys   # the training cryptarithms with a readable teacher answer, in four parts
T = {t["id"] for t in map(json.loads, open("outputs/rg/crypt/T_train/tries.jsonl")) if t["tries"][0]["parsed"] is not None}
rows = [l for l in open("data/rg/crypt_train.jsonl") if json.loads(l)["id"] in T]
assert len(rows) == 1510, len(rows)
for p in range(4):
    open(f"{sys.argv[1]}/pool_part{p + 1}.jsonl", "w").writelines(rows[p::4])
P
echo "[$(ts)] started; GPUs $GPUS; smoke $SMOKE"
knights Q & sleep 35; knights B & sleep 35; crypt Q & sleep 45; crypt B &
wait
echo "[$(ts)] PUZZLE SELF-TRAINING DONE"
