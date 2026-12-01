#!/usr/bin/env bash
# Reviewer follow-ups (results/m8_audit_design.md §43, §44); go-ahead from the user 2026-12-01, 7 GPUs (GPU 2 kept).
#   §43 stage 1: two more 32B-teacher samples for seed 123's MATH problems (TP 2 on a GPU pair), the recipe sweep
#                L1-L6 (LoRA) and F7 (full fine-tuning), validation scoring (also I0, V0, F0), then test scoring;
#   §43 reasoning student: untrained on GSM8K and MATH test, 16,384 tokens, scored with the setup's checker;
#   §44: the reasoning student's tries on the training cryptarithms, the STaR-c and SelfMaj-c sets, 3 seeds each.
# Lanes run in parallel; each step takes free, unclaimed GPUs. Priority by polling interval: the sweep's training and
# validation first (20 s), then the cryptarithm work (60 s), then the rest (180 s).
#   setsid nohup scripts/93_review_runs.sh > logs/review_runs.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYD=.venv-dg/bin/python; PYR=.venv-r/bin/python; CFG=configs/setup2/math_U_s123.yaml; ST=unsloth/Llama-3.2-3B-Instruct
P0=outputs/phase0; SW=$P0/sweep_math_s123; R=outputs/reasoning; NEED_MIB=42000
GPUS=${GPUS:-"0 1 3 4 5 6 7"}; PAIRS=${PAIRS:-"0,1 4,5 6,7 0,3 1,3 4,6 4,7 5,6 5,7"}; C=/tmp/claude-1005/gpu_claims
mkdir -p $C $SW logs/review
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {   # <poll seconds> [pair]: claim a free GPU (or a free pair from one group)
  local every=$1 pair=${2:-} g p a b
  while true; do
    if [[ -z $pair ]]; then
      for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done
    else
      for p in $PAIRS; do a=${p%,*}; b=${p#*,}
        idle $a && idle $b && mkdir $C/$a 2>/dev/null && { mkdir $C/$b 2>/dev/null && { echo $p; return; }; rmdir $C/$a; }
      done
    fi
    sleep $every
  done
}
step() {   # <poll> <pair|-> <marker> <log> <command...>
  local every=$1 pair=$2 marker=$3 log=$4 i g; shift 4
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname $log)"
  for i in 1 2; do
    g=$(pick $every $([[ $pair == pair ]] && echo pair))
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    local x; for x in ${g//,/ }; do rmdir $C/$x; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
acc() { python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print(f\"{100*s['accuracy']:.2f}% (finished {100*s['finished']:.1f}%)\")" $1; }
score() {   # <poll> <model> <split> <out>
  step $1 - $4 logs/review/$(basename $(dirname $4))_$(basename $4 .json).log $PYD scripts/dg_score_vllm.py --config $CFG \
      --model $2 --max-new 8192 --split $3 --out $4 && echo "[$(ts)] $4: $(acc $4)"; }
# ---- §43: teacher samples
lane_teacher() { local r=$1 d=$P0/teacher32b_math_r$1
  step 20 pair $d/shard0of1.json logs/review/teacher_r$r.log $PYD scripts/dg_teacher_vllm.py --dataset math --tp 2 \
      --items-seed 123 --seed $r --no-custom-allreduce --out $d || return 1
  [[ -f $d/train_s123_forced.json ]] || {
    $PYD scripts/dg_teacher_vllm.py --dataset math --items-seed 123 --seed $r --merge --nshards 1 --out $d >> logs/review/teacher_r$r.log 2>&1 \
      && $PYD scripts/dg_own_final.py --dir $d --seeds 123 >> logs/review/teacher_r$r.log 2>&1 || return 1; }
  echo "[$(ts)] teacher sample r$r: $(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['train_s123'])" $d/summary.json)"; }
# ---- §43: sweep variants
T1=$P0/teacher32b_math/train_s123.json; T3="$T1 $P0/teacher32b_math_r1001/train_s123.json $P0/teacher32b_math_r1002/train_s123.json"
wait_samples() { until [[ -f $P0/teacher32b_math_r1001/train_s123_forced.json && -f $P0/teacher32b_math_r1002/train_s123_forced.json ]]; do
                   [[ -f $SW/teacher_failed ]] && return 1; sleep 300; done; }
lane_lora() {   # <name> <samples> <epochs> <lr>
  local v=$1 n=$2 ep=$3 lr=$4 d=$SW/$1 tr=$T1
  if [[ $n == 3 ]]; then wait_samples || return 1; tr=$T3; fi
  step 20 - $d/train_info.json logs/review/train_$v.log $PYD scripts/dg_train_from_traces.py --config $CFG --student $ST \
      --traces $tr --drop-unfinished --lr $lr --epochs $ep --out $d || return 1
  score 20 $d/merged val $d/val_8192.json && score 180 $d/merged test $d/test_8192.json; }
lane_full() { local d=$SW/F7
  wait_samples || return 1
  step 20 - $d/train_info.json logs/review/train_F7.log $PYD scripts/dg_full_ft.py --config $CFG --student $ST --traces $T3 \
      --drop-unfinished --epochs 1 --lr 1e-5 --out $d || return 1
  score 20 $d/merged val $d/val_8192.json && score 180 $d/merged test $d/test_8192.json; }
lane_val0() {
  score 20 $ST val $SW/I0/val_8192.json; score 20 $P0/S2/math_s123/merged val $SW/V0/val_8192.json
  score 20 $P0/S2full/math_s123/merged val $SW/F0/val_8192.json; }
# ---- §43: the reasoning student on GSM8K / MATH
rs() {   # <poll> <task> <problems> <out> [extra arguments]
  step $1 - $4/summary.json $4.log $PYR scripts/reason_eval.py --task $2 --puzzles $3 --out $4 --max-tokens 16384 --seed 123 "${@:5}"; }
lane_rmath() {
  { rs 180 math data/dg/math_test_a.jsonl $R/I0_math_s123_a & sleep 30; rs 180 math data/dg/math_test_b.jsonl $R/I0_math_s123_b & \
    rs 180 gsm8k data/dg/gsm8k_test.jsonl $R/I0_gsm8k_s123 & wait; }
  [[ -f $R/I0_math_s123_a/summary.json && -f $R/I0_math_s123_b/summary.json && -f $R/I0_gsm8k_s123/summary.json ]] || return 1
  mkdir -p $R/I0_math_s123
  $PYD scripts/reason_dg_score.py --problems data/dg/math_test.jsonl --dir $R/I0_math_s123_a $R/I0_math_s123_b --out $R/I0_math_s123 \
      2>/dev/null | sed "s/^/[$(ts)] reasoning I0 MATH: /"
  $PYD scripts/reason_dg_score.py --problems data/dg/gsm8k_test.jsonl --dir $R/I0_gsm8k_s123 2>/dev/null | sed "s/^/[$(ts)] reasoning I0 GSM8K: /"; }
# ---- §44: cryptarithm self-training for the reasoning student
lane_crypt() {
  local p; for p in 1 2 3 4; do
    rs 60 crypt data/rg/crypt_train_part$p.jsonl $R/tries_crypt_part$p --k 4 & sleep 20
  done; wait
  for p in 1 2 3 4; do [[ -f $R/tries_crypt_part$p/summary.json ]] || { echo "[$(ts)] crypt tries part $p failed"; return 1; }; done
  local tries="$R/tries_crypt_part1/tries.jsonl $R/tries_crypt_part2/tries.jsonl $R/tries_crypt_part3/tries.jsonl $R/tries_crypt_part4/tries.jsonl"
  python3 -I scripts/reason_star_set.py --task crypt --tries $tries --target teacher --out $R/sets/star_crypt.jsonl | sed "s/^/[$(ts)] STaR-c set: /"
  python3 -I scripts/reason_star_set.py --task crypt --tries $tries --target majority --out $R/sets/selfmaj_crypt.jsonl | sed "s/^/[$(ts)] SelfMaj-c set: /"
  local x s; for x in "STaRc star_crypt" "SelfMajc selfmaj_crypt"; do set -- $x
    for s in 123 124 125; do
      { local d=$R/$1_crypt_s$s
        step 60 - $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task crypt --train-set $R/sets/$2.jsonl \
            --out $d --seed $s --max-length 17408 \
          && step 60 - $d/test/summary.json $d/test.log $PYR scripts/reason_eval.py --task crypt --puzzles data/rg/crypt_test.jsonl \
              --out $d/test --adapter $d/adapter --seed $s --budgets 4096,8192 --max-tokens 16384 \
          && echo "[$(ts)] $1 crypt s$s: $(python3 -I -c "import json,sys; a=json.load(open(sys.argv[1]))['all']; print({k: a[k] for k in a if k.startswith('solve rate')})" $d/test/summary.json)"; } &
      sleep 20
    done
  done; wait; }
echo "[$(ts)] started (GPUs $GPUS)"
{ lane_teacher 1001 || { touch $SW/teacher_failed; echo "[$(ts)] teacher r1001 failed"; }; } & sleep 10
{ lane_teacher 1002 || { touch $SW/teacher_failed; echo "[$(ts)] teacher r1002 failed"; }; } & sleep 10
{ lane_lora L1 1 3 5e-4 || echo "[$(ts)] L1 failed"; } & sleep 10
{ lane_lora L2 1 3 2e-4 || echo "[$(ts)] L2 failed"; } & sleep 10
{ lane_lora L3 1 3 1e-4 || echo "[$(ts)] L3 failed"; } & sleep 10
{ lane_val0 || echo "[$(ts)] val0 failed"; } & sleep 10
{ lane_crypt || echo "[$(ts)] crypt failed"; } & sleep 10
{ lane_rmath || echo "[$(ts)] rmath failed"; } & sleep 10
{ lane_lora L4 3 1 5e-4 || echo "[$(ts)] L4 failed"; } & sleep 2
{ lane_lora L5 3 1 2e-4 || echo "[$(ts)] L5 failed"; } & sleep 2
{ lane_lora L6 3 1 1e-4 || echo "[$(ts)] L6 failed"; } & sleep 2
{ lane_full || echo "[$(ts)] F7 failed"; } &
wait
echo "[$(ts)] REVIEW RUNS DONE"
