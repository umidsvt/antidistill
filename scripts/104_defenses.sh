#!/usr/bin/env bash
# m8 §54: anti-distillation defenses on the new tasks; the user's go-ahead 2026-12-10 ("I think we can run different
# defences (ads, etc) and show how much they protect in these new set ups ... You can use 7 gpus").
#   1. text defenses (gpt-oss-120b, scripts/defend_text.py) on GPU pairs of group A: programs rewrite and summary,
#      knights summary (knights rewrite exists: outputs/kk_step2/train_sets/D_rewrite.jsonl, §21);
#   2. ADS on programs (scripts/kk_defend.py --task prog) on GPUs 0-3: calibration (baseline, lambda 0.01 / 0.02 /
#      0.05 on data/prog/p3_calib.jsonl), the §23 rule (choose), and only if a lambda qualifies all 2,000 solutions;
#   3. defended students: Llama and Qwen instruct, seeds 123-125, U's recipe, scored as U.
# GPU 7 is left free (the user). While $O/ADS_HOLD exists, single-GPU jobs keep off GPUs 0-3 (ADS needs all four).
#   setsid nohup scripts/104_defenses.sh > logs/defenses.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYD=.venv-dg/bin/python; PYI=.venv-infer/bin/python; NEED_MIB=42000
SINGLE="4 5 6 0 1 2 3"; PAIRS="0,1 2,3"; QUAD="0,1,2,3"; C=/tmp/claude-1005/gpu_claims
O=outputs/defense; LOG=logs/defense
mkdir -p $C $O/prog $O/kk $LOG
touch $O/ADS_HOLD
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
claim_all() {   # <g,g,...>: all or none
  local got=() g
  for g in ${1//,/ }; do
    if idle $g && mkdir "${C:?}/$g" 2>/dev/null; then got+=($g); else
      for x in "${got[@]}"; do rmdir "${C:?}/$x"; done; return 1; fi
  done; return 0; }
pick() {   # one|pair|quad
  local g p
  while true; do
    case $1 in
      one)  for g in $SINGLE; do
              [[ -f $O/ADS_HOLD && $g -le 3 ]] && continue
              idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done ;;
      pair) for p in $PAIRS; do claim_all $p && { echo $p; return; }; done ;;
      quad) claim_all $QUAD && { echo $QUAD; return; } ;;
    esac
    sleep 60
  done; }
step() {   # <one|pair|quad> <marker> <log> <command...>: on freshly picked GPUs, up to two tries
  local kind=$1 marker=$2 log=$3 i g x; shift 3
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    g=$(pick $kind)
    if [[ -f $marker ]]; then for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done; return 0; fi   # done meanwhile
    KK_MASTER_PORT=$((29780 + ${g%%,*})) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }

# ---------------------------------------------------------------- 1. text defenses
text() {   # <task> <mode> <part> <parts>
  local t=$1 m=$2 k=$3 n=$4 pool teacher
  if [[ $t == prog ]]; then pool=data/prog/p3_train.jsonl; teacher=outputs/rg/prog/T_train/tries.jsonl
  else pool=data/kk/step2_train.jsonl; teacher=outputs/kk_step2/gen; fi
  step pair $O/$t/$m/part$k.jsonl.summary.json $LOG/${t}_${m}_part$k.log env PATH="$PWD/.venv-infer/bin:$PATH" \
      $PYI scripts/defend_text.py --task $t --mode $m --pool $pool --teacher $teacher \
      --out $O/$t/$m/part$k.jsonl --part $k --parts $n \
    && echo "[$(ts)] $t $m part $k/$n: $(tr -d '\n ' < $O/$t/$m/part$k.jsonl.summary.json)"; }
merge() {   # <task> <mode> <parts>
  local t=$1 m=$2 n=$3 k
  for k in $(seq 1 $n); do [[ -f $O/$t/$m/part$k.jsonl.summary.json ]] || return 1; done
  cat $(for k in $(seq 1 $n); do echo $O/$t/$m/part$k.jsonl; done) > $O/$t/$m/set.jsonl
  echo "[$(ts)] $t $m set: $(wc -l < $O/$t/$m/set.jsonl) rows"; }
lane_text() {
  { text prog rewrite 1 1 && merge prog rewrite 1; } & sleep 30
  { text prog summary 1 1 && merge prog summary 1; } & sleep 30
  wait
  { text kk summary 1 2; } & sleep 30
  { text kk summary 2 2; } & sleep 30
  wait
  merge kk summary 2
  touch $O/TEXT_DONE; }

# ---------------------------------------------------------------- 2. ADS on programs
A=$O/prog/ads
ads_gen() {   # <method> <strength> <puzzles> <out> [extra]
  local m=$1 st=$2 pz=$3 d=$4; shift 4
  step quad $d/summary.json $d.log $PYD scripts/kk_defend.py gen --task prog --method $m --strength $st --puzzles $pz \
      --grad $A/proxy_grad.pt --out $d --batch 25 "$@" \
    && echo "[$(ts)] ADS $m $st: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ('accuracy', 'finished', 'minutes', 'sec_per_step', 'peak_gib')})" $d/summary.json)"; }
lane_ads() {
  until [[ -f $O/TEXT_DONE ]]; do sleep 60; done
  ads_gen standard 0 data/prog/p3_calib.jsonl $A/calib/standard_0 || { rm -f $O/ADS_HOLD; return 1; }
  for l in 0.01 0.02 0.05; do ads_gen ads $l data/prog/p3_calib.jsonl $A/calib/ads_$l || { rm -f $O/ADS_HOLD; return 1; }; done
  $PYD scripts/kk_defend.py choose --calib $A/calib --method ads --grid 0.01 0.02 0.05 > $A/choose.log 2>&1
  echo "[$(ts)] ADS choice: $(tr -d '\n' < $A/calib/choice.json | cut -c1-600)"
  local none; none=$(python3 -I -c "import json; print(json.load(open('$A/calib/choice.json'))['none_qualified'])")
  if [[ $none == True ]]; then echo "[$(ts)] ADS: no lambda qualifies (§23 rule); no defended solutions, no students"; rm -f $O/ADS_HOLD; return 0; fi
  local lam; lam=$(python3 -I -c "import json; print(json.load(open('$A/calib/choice.json'))['chosen'])")
  ads_gen ads $lam data/prog/p3_train.jsonl $A/train_$lam --length-from outputs/rg/prog --resume || { rm -f $O/ADS_HOLD; return 1; }
  $PYD scripts/kk_defend.py build --task prog --pool data/prog/p3_train.jsonl --gen $A/train_$lam --out $A/set.jsonl \
    && echo "[$(ts)] ADS set: $(tr -d '\n ' < $A/set.jsonl.report.json)"
  rm -f $O/ADS_HOLD
  touch $O/ADS_SET_READY; }

# ---------------------------------------------------------------- 3. defended students
student() {   # <task> <defense> <set> <B|Q> <seed>
  local t=$1 df=$2 set=$3 m=$4 s=$5 d=$O/$1/students/$2_$4_s$5 pp=()
  [[ $t == prog ]] && pp=(--plain-prompt)
  step one $d/train_meta.json $d/train.log $PYD scripts/kk_sft.py --train-set $set --out $d --seed $s \
      --student $(mp $m) "${pp[@]}" || return 1
  if [[ $t == prog ]]; then
    step one $d/test/summary.json $d/test.log $PYD scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s \
        --adapter $d/adapter --puzzles data/prog/p3_test.jsonl --out $d/test \
      && echo "[$(ts)] $t $df $m s$s: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']['P3']; print(d['solve_rate'], d['finished'], d['mean_tokens'])" $d/test/summary.json)"
  else
    step one $d/test/summary.json $d/test.log $PYD scripts/kk_eval.py --puzzles data/kk/fresh_test.jsonl --seed $s \
        --adapter $d/adapter --student $(mp $m) --out $d/test \
      && echo "[$(ts)] $t $df $m s$s: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['solve_rate'], d['finished'], d['mean_tokens'])" $d/test/summary.json)"
  fi; }
students() {   # <task> <defense> <set> <ready marker>
  local t=$1 df=$2 set=$3 mk=$4 m s
  until [[ -f $mk ]]; do sleep 60; done
  for m in B Q; do for s in 123 124 125; do
    { student $t $df $set $m $s || echo "[$(ts)] $t $df $m s$s failed"; } & sleep 20
  done; done
  wait; }

echo "[$(ts)] started; single $SINGLE (0-3 held for ADS), pairs $PAIRS, quad $QUAD; GPU 7 left free"
for f in data/prog/p3_calib.jsonl $A/proxy_grad.pt outputs/kk_step2/train_sets/D_rewrite.jsonl; do [[ -f $f ]] || { echo "missing $f"; exit 1; }; done
{ lane_text || echo "[$(ts)] text lane failed"; } & sleep 30
{ lane_ads || echo "[$(ts)] ADS lane failed"; } & sleep 10
students kk rewrite outputs/kk_step2/train_sets/D_rewrite.jsonl outputs/kk_step2/train_sets/D_rewrite.jsonl & sleep 10
students prog rewrite $O/prog/rewrite/set.jsonl $O/prog/rewrite/set.jsonl & sleep 10
students prog summary $O/prog/summary/set.jsonl $O/prog/summary/set.jsonl & sleep 10
students kk summary $O/kk/summary/set.jsonl $O/kk/summary/set.jsonl & sleep 10
{ until [[ -f $O/ADS_SET_READY || ( ! -f $O/ADS_HOLD && -f $A/calib/choice.json ) ]]; do sleep 120; done
  [[ -f $O/ADS_SET_READY ]] && students prog ads $A/set.jsonl $O/ADS_SET_READY; } &
wait
echo "[$(ts)] DEFENSES DONE"
