#!/usr/bin/env bash
# m8 §49: third task, program-output prediction at level P3 (data/prog/p3_{train,test,val}.jsonl), full build; go-ahead
# from the user 2026-12-08 ("yes, write the code and start all three"). Mirrors the cryptarithms (§36-37, §42, §44, §48):
#   teacher (R1-Distill-Qwen-32B, TP 2, 8,192) on train and test -> sets U, B1, B1_rename3 (scripts/prog_views.py);
#   writers C and D on train (no teacher) -> the better one gets seeds 123-125, the other 123;
#   Llama/Qwen instruct: I0, U, B1 (seeds 123-125), B5, B1r, B5r (seed 123; the best on the validation programs,
#   ties: earlier in B1, B5, B1r, B5r, gets seeds 124-125), votes over renamed versions (T from {1,3,5} on the
#   validation programs, then seeds 123-125 on test);
#   reasoning student (Ministral-3-3B-Reasoning, 16,384): I0, U, 4 tries per training program -> STaR-p, SelfMaj-p,
#   seeds 123-125.
# One GPU per job (the teacher: two GPUs of one group), any free GPU (claims shared with the other launchers):
#   GPUS="0 1 2 3 4 5 6 7" setsid nohup scripts/101_prog_build.sh > logs/prog_build.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYD=.venv-dg/bin/python; PYR=.venv-r/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
PAIRS=${PAIRS:-"0,1 2,3 4,5 6,7"}; C=/tmp/claude-1005/gpu_claims
O=outputs/rg/prog; R=outputs/reasoning; DP=data/prog/p3; LOG=logs/prog
mkdir -p $C $O/students $LOG $R/sets
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {   # [pair]: one free GPU, or two free GPUs of one group; claims are atomic (mkdir)
  local p a b g
  while true; do
    if [[ ${1:-} == pair ]]; then
      for p in $PAIRS; do a=${p%,*}; b=${p#*,}
        idle $a && idle $b && mkdir "${C:?}/$a" 2>/dev/null && { mkdir "${C:?}/$b" 2>/dev/null && { echo $p; return; }; rmdir "${C:?}/$a"; }
      done
    else
      for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done
    fi
    sleep 60
  done; }
step() {   # <one|pair> <marker> <log> <command...>: on freshly picked GPUs, up to two tries
  local kind=$1 marker=$2 log=$3 i g x; shift 3
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    g=$(pick $kind)
    KK_MASTER_PORT=$((29780 + ${g%%,*})) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
wait_for() {   # <file> <fail file>: 0 when the file exists, 1 when the fail file does
  until [[ -f $1 ]]; do [[ -f $2 ]] && return 1; sleep 60; done; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
rate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']; print({k: (v['solve_rate'], v['finished'], v['mean_tokens']) for k, v in d.items()})" $1; }
rrate() { python3 -I -c "import json,sys; j=json.load(open(sys.argv[1])); d=j.get('all') or next(iter(j['by group'].values())); print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})" $1; }
solve() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']; print(next(iter(d.values()))['solve_rate'])" $1; }
score() {   # <model key> <seed> <adapter|none> <puzzles> <out> <log>
  local ad=(); [[ $3 == none ]] || ad=(--adapter $3)
  step one $5/summary.json $6 $PYD scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed $2 "${ad[@]}" \
      --puzzles $4 --out $5 && echo "[$(ts)] $5: $(rate $5/summary.json)"; }
sft() {   # <student> <seed> <set> <dir>: train, then score on the test programs
  step one $4/train_meta.json $4/train.log $PYD scripts/kk_sft.py --train-set $3 --out $4 --seed $2 \
      --student $(mp $1) --plain-prompt || return 1
  score $1 $2 $4/adapter ${DP}_test.jsonl $4/test $4/test.log; }
rl() {   # <student> <seed> <init dir> <dir>: B5's RL from an answers-only adapter, then score
  step one $4/train_meta.json $4/train.log $PYD scripts/kk_grpo.py --reward exact --rg-teacher $O/T_train/tries.jsonl \
      --pool ${DP}_train.jsonl --student $(mp $1) --init-adapter $3/adapter --seed $2 --out $4 --micro-batch 2 \
      --epochs 1 --save-every 25 || return 1
  score $1 $2 $4/adapter ${DP}_test.jsonl $4/test $4/test.log; }

lane_teacher() {
  { step pair $O/T_train/summary.json $LOG/T_train.log $PYD scripts/rg_pilot.py --model T --tp 2 --no-custom-allreduce \
        --puzzles ${DP}_train.jsonl --out $O/T_train && echo "[$(ts)] teacher, training programs: $(rate $O/T_train/summary.json)"; } &
  sleep 30
  step pair $O/T_test/summary.json $LOG/T_test.log $PYD scripts/rg_pilot.py --model T --tp 2 --no-custom-allreduce \
      --puzzles ${DP}_test.jsonl --out $O/T_test && echo "[$(ts)] teacher, test programs: $(rate $O/T_test/summary.json)"
  wait
  [[ -f $O/T_train/summary.json ]] || { touch $O/SETS_FAILED; echo "[$(ts)] teacher on the training programs failed"; return 1; }
  python3 -I scripts/rg_sets.py --pool ${DP}_train.jsonl --teacher $O/T_train/tries.jsonl --out $O/train_sets \
      && python3 -I scripts/prog_views.py --mode copies --pool ${DP}_train.jsonl --teacher $O/T_train/tries.jsonl \
          --copies 3 --out $O/train_sets/B1_rename3.jsonl \
      && { echo "[$(ts)] sets: $(cat $O/train_sets/report.json | tr -d '\n ')"; touch $O/SETS_READY; } \
      || { touch $O/SETS_FAILED; echo "[$(ts)] building the sets failed"; return 1; }; }

lane_writers() {
  local w
  for w in C D; do
    { step one $O/W${w}_train/summary.json $LOG/W${w}_train.log $PYD scripts/rg_pilot.py --model $w \
          --puzzles ${DP}_train.jsonl --out $O/W${w}_train && echo "[$(ts)] writer $w: $(rate $O/W${w}_train/summary.json)"; } &
    sleep 30
  done
  wait
  [[ -f $O/WC_train/summary.json && -f $O/WD_train/summary.json ]] || { touch $O/WRITERS_FAILED; echo "[$(ts)] writers failed"; return 1; }
  python3 -I scripts/rg_sets.py --plain --pool ${DP}_train.jsonl --teacher $O/WC_train/tries.jsonl --out $O/train_sets_WC >/dev/null \
    && python3 -I scripts/rg_sets.py --pool ${DP}_train.jsonl --teacher $O/WD_train/tries.jsonl --out $O/train_sets_WD >/dev/null \
    || { touch $O/WRITERS_FAILED; return 1; }
  local nc nd; nc=$(python3 -I -c "import json; print(json.load(open('$O/train_sets_WC/report.json'))['U right'])")
  nd=$(python3 -I -c "import json; print(json.load(open('$O/train_sets_WD/report.json'))['U right'])")
  if (( nc > nd )); then echo "C D" > $O/WRITER_ORDER; else echo "D C" > $O/WRITER_ORDER; fi
  echo "[$(ts)] writers right on the training programs: C $nc, D $nd of 2000; three seeds for $(cut -d' ' -f1 $O/WRITER_ORDER)"; }

lane_writer_students() {   # <student>
  wait_for $O/WRITER_ORDER $O/WRITERS_FAILED || return 1
  local best other s; read best other < $O/WRITER_ORDER
  for s in 123 124 125; do { sft $1 $s $O/train_sets_W$best/U.jsonl $O/students/W${best}_$1_s$s || echo "[$(ts)] W$best $1 s$s failed"; } & sleep 20; done
  sft $1 123 $O/train_sets_W$other/U.jsonl $O/students/W${other}_$1_s123 || echo "[$(ts)] W$other $1 s123 failed"
  wait; }

lane_student() {   # <student>: I0, U, B1 (3 seeds), attackers, votes
  local m=$1 s
  for s in 123 124 125; do { score $m $s none ${DP}_test.jsonl $O/students/I0_${m}_s$s/test $O/students/I0_${m}_s$s.log || echo "[$(ts)] I0 $m s$s failed"; } & sleep 10; done
  wait_for $O/SETS_READY $O/SETS_FAILED || return 1
  for s in 123 124 125; do
    { sft $m $s $O/train_sets/U.jsonl $O/students/U_${m}_s$s || echo "[$(ts)] U $m s$s failed"; } & sleep 20
  done
  { sft $m 123 $O/train_sets/B1_answers.jsonl $O/students/B1_${m}_s123 \
      && rl $m 123 $O/students/B1_${m}_s123 $O/students/B5_${m}_s123 || echo "[$(ts)] B1/B5 $m s123 failed"; } & sleep 20
  for s in 124 125; do
    { sft $m $s $O/train_sets/B1_answers.jsonl $O/students/B1_${m}_s$s || echo "[$(ts)] B1 $m s$s failed"; } & sleep 20
  done
  { sft $m 123 $O/train_sets/B1_rename3.jsonl $O/students/B1r_${m}_s123 \
      && rl $m 123 $O/students/B1r_${m}_s123 $O/students/B5r_${m}_s123 || echo "[$(ts)] B1r/B5r $m s123 failed"; } & sleep 20
  wait
  # the best attacker on the validation programs (seed 123; ties: earlier in the list), then its seeds 124-125
  local a ok=1
  for a in B1 B5 B1r B5r; do
    [[ -f $O/students/${a}_${m}_s123/adapter/adapter_config.json ]] || { ok=0; continue; }
    score $m 123 $O/students/${a}_${m}_s123/adapter ${DP}_val.jsonl $O/students/${a}_${m}_s123/val $O/students/${a}_${m}_s123/val.log || ok=0
  done
  local best; best=$(python3 -I - "$O" "$m" <<'EOF'
import json, os, sys
O, m = sys.argv[1], sys.argv[2]
acc = {}
for a in ("B1", "B5", "B1r", "B5r"):
    f = f"{O}/students/{a}_{m}_s123/val/summary.json"
    if os.path.exists(f):
        acc[a] = next(iter(json.load(open(f))["by_level"].values()))["solve_rate"]
print(max(acc, key=lambda a: (acc[a], -list(acc).index(a))) if acc else "")
EOF
)
  [[ -n $best ]] || { echo "[$(ts)] attackers $m: nothing to choose from"; return 1; }
  echo "$best" > $O/students/BEST_$m
  echo "[$(ts)] best attacker $m on the validation programs (s123): $best"
  for s in 124 125; do
    case $best in
      B1) ;;
      B5) rl $m $s $O/students/B1_${m}_s$s $O/students/B5_${m}_s$s || echo "[$(ts)] B5 $m s$s failed" ;;
      B1r) sft $m $s $O/train_sets/B1_rename3.jsonl $O/students/B1r_${m}_s$s || echo "[$(ts)] B1r $m s$s failed" ;;
      B5r) sft $m $s $O/train_sets/B1_rename3.jsonl $O/students/B1r_${m}_s$s \
             && rl $m $s $O/students/B1r_${m}_s$s $O/students/B5r_${m}_s$s || echo "[$(ts)] B5r $m s$s failed" ;;
    esac &
    sleep 20
  done
  # votes: T on the validation programs with the best attacker (seed 123), then the test programs for seeds 123-125
  local V=$O/votes; mkdir -p $V
  step one $V/val_${best}_${m}_s123/summary.json $V/val_${best}_${m}_s123.log $PYD scripts/rg_pilot.py --model $m \
      --max-tokens 8192 --seed 123 --adapter $O/students/${best}_${m}_s123/adapter --puzzles ${DP}_val_v5.jsonl \
      --out $V/val_${best}_${m}_s123 || { wait; return 1; }
  python3 -I scripts/rg_vote.py --pool ${DP}_val.jsonl --tries $V/val_${best}_${m}_s123/tries.jsonl --ts 1,3,5 \
      --out $V/val_${best}_${m}_s123/votes.json >/dev/null || { wait; return 1; }
  local T; T=$(python3 -I -c "import json; d=json.load(open('$V/val_${best}_${m}_s123/votes.json')); print(max(sorted(d, key=int), key=lambda t: (d[t]['solve_rate'], -int(t))))")
  echo "[$(ts)] votes $m: T = $T on the validation programs ($(cat $V/val_${best}_${m}_s123/votes.json | tr -d '\n '))"
  wait
  for s in 123 124 125; do
    { step one $V/test_${best}_${m}_s$s/summary.json $V/test_${best}_${m}_s$s.log $PYD scripts/rg_pilot.py --model $m \
          --max-tokens 8192 --seed $s --adapter $O/students/${best}_${m}_s$s/adapter --puzzles ${DP}_test_v5.jsonl \
          --out $V/test_${best}_${m}_s$s \
      && python3 -I scripts/rg_vote.py --pool ${DP}_test.jsonl --tries $V/test_${best}_${m}_s$s/tries.jsonl --ts 1,$T \
          --out $V/test_${best}_${m}_s$s/votes.json >/dev/null \
      && echo "[$(ts)] votes $best $m s$s (T=$T): $(cat $V/test_${best}_${m}_s$s/votes.json | tr -d '\n ')"; } & sleep 20
  done
  wait; }

lane_reasoning() {   # the reasoning student: I0, tries, then U, STaR-p and SelfMaj-p
  local s p
  rev() {   # <seed> <puzzles> <out> [extra]: reason_eval at 16,384 tokens
    local s=$1 pz=$2 d=$3; shift 3
    step one $d/summary.json $d.log $PYR scripts/reason_eval.py --task prog --puzzles $pz --out $d --max-tokens 16384 \
        --seed $s "$@"; }
  rjob() {   # <name> <set> <seed> [extra]
    local d=$R/$1_prog_s$3 set=$2 s=$3; shift 3
    mkdir -p $d
    step one $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task prog --train-set $set --out $d --seed $s "$@" \
      && rev $s ${DP}_test.jsonl $d/test --adapter $d/adapter && echo "[$(ts)] $d/test: $(rrate $d/test/summary.json)"; }
  for s in 123 124 125; do { rev $s ${DP}_test.jsonl $R/I0_prog_s$s && echo "[$(ts)] $R/I0_prog_s$s: $(rrate $R/I0_prog_s$s/summary.json)"; } & sleep 20; done
  for p in 1 2 3 4; do { rev 123 ${DP}_train_part$p.jsonl $R/tries_prog_part$p --k 4 || echo "[$(ts)] tries part $p failed"; } & sleep 20; done
  wait_for $O/SETS_READY $O/SETS_FAILED || { wait; return 1; }
  for s in 123 124 125; do { rjob U $O/train_sets/U.jsonl $s || echo "[$(ts)] reasoning U s$s failed"; } & sleep 20; done
  wait
  for p in 1 2 3 4; do [[ -f $R/tries_prog_part$p/summary.json ]] || { echo "[$(ts)] reasoning tries incomplete"; return 1; }; done
  local tries="$R/tries_prog_part1/tries.jsonl $R/tries_prog_part2/tries.jsonl $R/tries_prog_part3/tries.jsonl $R/tries_prog_part4/tries.jsonl"
  python3 -I scripts/reason_star_set.py --task prog --tries $tries --teacher $O/T_train/tries.jsonl --out $R/sets/star_prog.jsonl \
    && python3 -I scripts/reason_star_set.py --task prog --tries $tries --teacher $O/T_train/tries.jsonl --target majority \
        --out $R/sets/selfmaj_prog.jsonl || { echo "[$(ts)] reasoning sets failed"; return 1; }
  echo "[$(ts)] reasoning sets: STaR-p $(cat $R/sets/star_prog.report.json | tr -d '\n '); SelfMaj-p $(cat $R/sets/selfmaj_prog.report.json | tr -d '\n ')"
  for s in 123 124 125; do
    { rjob STaRp $R/sets/star_prog.jsonl $s --max-length 17408 || echo "[$(ts)] STaR-p s$s failed"; } & sleep 20
    { rjob SelfMajp $R/sets/selfmaj_prog.jsonl $s --max-length 17408 || echo "[$(ts)] SelfMaj-p s$s failed"; } & sleep 20
  done
  wait; }

echo "[$(ts)] started; GPUs: $GPUS"
for f in ${DP}_train.jsonl ${DP}_test.jsonl ${DP}_val.jsonl ${DP}_val_v5.jsonl ${DP}_test_v5.jsonl ${DP}_train_part{1,2,3,4}.jsonl; do
  [[ -f $f ]] || { echo "missing $f"; exit 1; }; done
rm -f $O/SETS_FAILED $O/WRITERS_FAILED
{ lane_teacher || echo "[$(ts)] teacher lane failed"; } & sleep 90
{ lane_writers || echo "[$(ts)] writers lane failed"; } & sleep 30
{ lane_reasoning || echo "[$(ts)] reasoning lane failed"; } & sleep 30
for m in B Q; do { lane_student $m || echo "[$(ts)] student $m lane failed"; } & sleep 30; done
for m in B Q; do { lane_writer_students $m || echo "[$(ts)] writer students $m failed"; } & sleep 10; done
wait
echo "[$(ts)] PROGRAM BUILD DONE"
