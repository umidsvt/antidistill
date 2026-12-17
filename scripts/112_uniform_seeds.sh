#!/usr/bin/env bash
# m8 §57: seeds 124-125 for Table 1's single-seed attackers (cryptarithms: B5, copies, copies + RL, votes; programs:
# copies, copies + RL), both students, each run as its seed-123 counterpart with only the seed changed.
#   setsid nohup scripts/112_uniform_seeds.sh > logs/uniform_seeds.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; C=/tmp/claude-1005/gpu_claims; mkdir -p $C
RG=outputs/rg/crypt; PG=outputs/rg/prog
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $SINGLE; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    g=$(pick)
    if [[ -f $marker ]]; then rmdir "${C:?}/$g"; return 0; fi
    KK_MASTER_PORT=$((29780 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done; return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
rate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']; print({k: (v['solve_rate'], v['cell_accuracy']) for k, v in d.items()})" $1; }
score() {   # <student> <seed> <dir> <test file>
  step $3/test/summary.json $3/test.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed $2 \
      --adapter $3/adapter --puzzles $4 --out $3/test && echo "[$(ts)] $3: $(rate $3/test/summary.json)"; }
sft() {   # <student> <seed> <set> <dir> <test file> [extra]
  local m=$1 s=$2 set=$3 d=$4 tf=$5; shift 5
  step $d/train_meta.json $d/train.log $PY scripts/kk_sft.py --train-set $set --out $d --seed $s --student $(mp $m) \
      --plain-prompt "$@" && score $m $s $d $tf; }
rl() {   # <student> <seed> <init dir> <dir> <teacher tries> <pool> <test file>
  step $4/train_meta.json $4/train.log $PY scripts/kk_grpo.py --reward exact --rg-teacher $5 --pool $6 --student $(mp $1) \
      --init-adapter $3/adapter --seed $2 --out $4 --micro-batch 2 --epochs 1 --save-every 25 && score $1 $2 $4 $7; }
cvotes() {   # <student> <seed> <adapter dir>
  local d=$RG/votes/test_$(basename $3)
  step $d/summary.json $d.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 --seed $2 --adapter $3/adapter \
      --puzzles data/rg/crypt_test_v5.jsonl --out $d \
    && echo "[$(ts)] votes $(basename $3): $(python3 -I scripts/rg_vote.py --task crypt --pool data/rg/crypt_test.jsonl \
        --versions data/rg/crypt_test_v5.jsonl --tries $d/tries.jsonl --ts 1,3,5 --out $d/votes.json)"; }
crypt_lane() {   # <student> <seed>
  local m=$1 s=$2 c=B1r r=B5r lr=()
  [[ $m == Q ]] && { c=B1r2; r=B5r2; lr=(--lr 2e-4); }
  { rl $m $s $RG/students/B1_${m}_s$s $RG/students/B5_${m}_s$s $RG/T_train/tries.jsonl data/rg/crypt_train.jsonl \
      data/rg/crypt_test.jsonl || echo "[$(ts)] crypt B5 $m s$s failed"; } &
  sleep 20
  { sft $m $s $RG/train_sets/B1_relabel3.jsonl $RG/students/${c}_${m}_s$s data/rg/crypt_test.jsonl "${lr[@]}" \
      && rl $m $s $RG/students/${c}_${m}_s$s $RG/students/${r}_${m}_s$s $RG/T_train/tries.jsonl data/rg/crypt_train.jsonl \
          data/rg/crypt_test.jsonl \
      && cvotes $m $s $RG/students/${r}_${m}_s$s || echo "[$(ts)] crypt copies $m s$s failed"; } &
  wait; }
prog_lane() {   # <student> <seed>
  local m=$1 s=$2
  sft $m $s $PG/train_sets/B1_rename3.jsonl $PG/students/B1r_${m}_s$s data/prog/p3_test.jsonl \
    && rl $m $s $PG/students/B1r_${m}_s$s $PG/students/B5r_${m}_s$s $PG/T_train/tries.jsonl data/prog/p3_train.jsonl \
        data/prog/p3_test.jsonl || echo "[$(ts)] prog copies $m s$s failed"; }
echo "[$(ts)] started; GPUs $SINGLE (GPU 7 left free)"
for f in $RG/students/B1_{B,Q}_s{124,125}/adapter $RG/train_sets/B1_relabel3.jsonl $PG/train_sets/B1_rename3.jsonl data/rg/crypt_test_v5.jsonl; do
  [[ -e $f ]] || { echo "missing $f"; exit 1; }; done
for m in B Q; do for s in 124 125; do
  { crypt_lane $m $s; } & sleep 20
  { prog_lane $m $s; } & sleep 20
done; done
wait
echo "[$(ts)] UNIFORM SEEDS DONE"
