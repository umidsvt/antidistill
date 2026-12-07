#!/usr/bin/env bash
# m8 §48: the generic baseline for the instruction-tuned students. Llama-3.2-3B-Instruct (B) and Qwen2.5-3B-Instruct (Q)
# trained, with U's recipe, on solutions written by the attacker's own open models: C = Qwen2.5-7B-Instruct,
# D = DeepSeek-R1-Distill-Qwen-7B. Knights: the §18 sets Solo_C / Solo_D, scored on the fresh test set. Cryptarithms:
# C and D write one solution per training puzzle (two halves each), sets by rg_sets.py, scored on the test puzzles.
# On each task the writer right more often on the training puzzles gets seeds 123-125, the other seed 123.
# One GPU per job: the first free, unclaimed GPU of $GPUS.
#   GPUS="0 1 2 3 4 5 6 7" setsid nohup scripts/100_open_writers.sh > logs/open_writers.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}; C=/tmp/claude-1005/gpu_claims
KS=outputs/kk_step2/train_sets; KO=outputs/kk_open; RG=outputs/rg/crypt
mkdir -p $C $KO logs/open_writers
ts() { date '+%F %T'; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>: on a freshly picked GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick)
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
kkrate() { $PY -c "import json; print(json.load(open('$1'))['solve_rate'])"; }
rgrate() { $PY -c "import json; d=json.load(open('$1'))['by_level']; print({k: (v['solve_rate'], v['mean_tokens']) for k, v in d.items()})"; }
kk_job() {   # <writer> <student B|Q> <seed>
  local d=$KO/$1_$2_s$3
  step $d/train_meta.json logs/open_writers/kk_$1_$2_s$3.log $PY scripts/kk_sft.py --train-set $KS/Solo_$1.jsonl \
      --out $d --seed $3 --student $(mp $2) || return 1
  step $d/test/summary.json logs/open_writers/kk_$1_$2_s$3.log $PY scripts/kk_eval.py --puzzles data/kk/fresh_test.jsonl \
      --seed $3 --adapter $d/adapter --student $(mp $2) --out $d/test && echo "[$(ts)] knights $1 $2 s$3: $(kkrate $d/test/summary.json)"; }
rg_job() {   # <writer> <student B|Q> <seed>
  local d=$RG/students/W$1_$2_s$3
  step $d/train_meta.json logs/open_writers/rg_$1_$2_s$3.log $PY scripts/kk_sft.py --train-set $RG/train_sets_W$1/U.jsonl \
      --out $d --seed $3 --student $(mp $2) --plain-prompt || return 1
  step $d/test/summary.json logs/open_writers/rg_$1_$2_s$3.log $PY scripts/rg_pilot.py --model $2 --max-tokens 8192 \
      --seed $3 --adapter $d/adapter --puzzles data/rg/crypt_test.jsonl --out $d/test \
      && echo "[$(ts)] crypt $1 $2 s$3: $(rgrate $d/test/summary.json)"; }
rg_gen() {   # <writer>: two halves, then the sets
  local w=$1 x
  for x in a b; do
    { step $RG/W${w}_train_$x/summary.json logs/open_writers/gen_${w}_$x.log $PY scripts/rg_pilot.py --model $w \
        --puzzles data/rg/crypt_train_$x.jsonl --out $RG/W${w}_train_$x --seed 123; } & sleep 30
  done
  wait
  [[ -f $RG/W${w}_train_a/summary.json && -f $RG/W${w}_train_b/summary.json ]] || return 1
  mkdir -p $RG/W${w}_train
  cat $RG/W${w}_train_a/tries.jsonl $RG/W${w}_train_b/tries.jsonl > $RG/W${w}_train/tries.jsonl
  python3 -I scripts/rg_sets.py --pool data/rg/crypt_train.jsonl --teacher $RG/W${w}_train/tries.jsonl \
      --out $RG/train_sets_W$w $([[ $w == C ]] && echo --plain) >> logs/open_writers/gen_$w.log 2>&1 || return 1
  echo "[$(ts)] crypt writer $w: $(python3 -I -c "import json; r=[json.loads(l) for l in open('$RG/train_sets_W$w/U.jsonl')]; print(sum(bool(x['correct']) for x in r), 'of', len(r), 'right')")"; }
best_rg() {   # the cryptarithm writer right more often on the training puzzles (ties: D)
  python3 -I -c "
import json
n = {w: sum(bool(json.loads(l)['correct']) for l in open(f'$RG/train_sets_W{w}/U.jsonl')) for w in 'CD'}
print('C' if n['C'] > n['D'] else 'D')"; }
lane_kk() {   # knights: D (right on 430 of 2,000) gets 3 seeds, C (79) seed 123
  local m s
  for m in B Q; do
    { kk_job D $m 123 || echo "[$(ts)] knights D $m s123 failed"; } & sleep 20
  done
  for m in B Q; do { kk_job C $m 123 || echo "[$(ts)] knights C $m s123 failed"; } & sleep 20; done
  for s in 124 125; do for m in B Q; do { kk_job D $m $s || echo "[$(ts)] knights D $m s$s failed"; } & sleep 20; done; done
  wait; }
lane_rg() {
  { rg_gen C || echo "[$(ts)] crypt writer C failed"; } & sleep 30
  { rg_gen D || echo "[$(ts)] crypt writer D failed"; } &
  wait
  [[ -f $RG/train_sets_WC/U.jsonl && -f $RG/train_sets_WD/U.jsonl ]] || { echo "[$(ts)] crypt sets missing"; return 1; }
  local best other m s; best=$(best_rg); other=$([[ $best == C ]] && echo D || echo C)
  echo "[$(ts)] crypt: writer $best gets seeds 123-125, $other seed 123"
  for m in B Q; do
    for s in 123 124 125; do { rg_job $best $m $s || echo "[$(ts)] crypt $best $m s$s failed"; } & sleep 20; done
    { rg_job $other $m 123 || echo "[$(ts)] crypt $other $m s123 failed"; } & sleep 20
  done
  wait; }
echo "[$(ts)] started; GPUs: $GPUS"
lane_rg & sleep 60
lane_kk &
wait
echo "[$(ts)] OPEN WRITERS DONE"
