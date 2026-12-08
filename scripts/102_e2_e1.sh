#!/usr/bin/env bash
# m8 §50 (E2) and §51 (cheap E1), go-ahead from the user 2026-12-08 ("yes, write the code and start all three").
#   E2: the base student (Llama-3.2-3B) trained on mismatched solutions (scripts/mismatch_traces.py), GSM8K and MATH,
#       seeds 123-125, exactly as §47's same-pipeline U (dg_train_from_traces.py, the base recipe, 1,024-token scoring).
#   E1: the open 7B reasoning model's solutions filtered by the teacher's answers (F_D), Llama and Qwen instruct:
#       knights from outputs/kk_step2/train_sets/F_D.jsonl (fresh test set), cryptarithms from
#       outputs/rg/crypt/train_sets_WD/F_D1.jsonl (scripts/rg_fd_set.py); seed 123, then seeds 124-125 where §51's
#       rule holds (F_D s123 >= max(R_D, F-hat) + 5 points).
# One GPU per job, any free GPU (claims shared with the other launchers):
#   GPUS="0 1 2 3 4 5 6 7" setsid nohup scripts/102_e2_e1.sh > logs/e2_e1.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-dg/bin/python; NEED_MIB=42000; GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}; C=/tmp/claude-1005/gpu_claims
O=outputs/setup2_checks; KO=outputs/kk_open; RG=outputs/rg/crypt
REC=(--max-length 2048 --micro-batch 6 --accum 4)   # the base student's U recipe (configs/setup2/*_U_s*.yaml)
mkdir -p $C logs/e2_e1
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $GPUS; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() {   # <marker> <log> <command...>: on a freshly picked GPU, up to two tries
  local marker=$1 log=$2 i g; shift 2
  [[ -f $marker ]] && return 0
  for i in 1 2; do
    g=$(pick)
    KK_MASTER_PORT=$((29780 + g)) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
acc() { python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print(f\"{100*s['accuracy']:.2f}%\", {k: round(v, 3) for k, v in s.items() if k in ('finished', 'answered')})" $1; }
kkrate() { $PY -c "import json; print(json.load(open('$1'))['solve_rate'])"; }
rgrate() { $PY -c "import json; d=json.load(open('$1'))['by_level']; print({k: (v['solve_rate'], v['mean_tokens']) for k, v in d.items()})"; }

lane_e2() {   # <task> <seed>
  local d=$O/mismatch_$1_s$2
  step $d/train_info.json logs/e2_e1/mismatch_$1_s$2.log $PY scripts/dg_train_from_traces.py \
      --config configs/setup2/$1_U_s$2.yaml --traces $O/mismatch_$1_s$2.json --out $d "${REC[@]}" || return 1
  step $d/test_$1.json logs/e2_e1/mismatch_$1_s$2.log $PY scripts/dg_score_vllm.py \
      --config configs/setup2/$1_U_s$2.yaml --model $d/merged --max-new 1024 --out $d/test_$1.json \
      && echo "[$(ts)] E2 mismatch $1 s$2: $(acc $d/test_$1.json)"; }
kk_fd() {   # <student B|Q> <seed>
  local d=$KO/FD_$1_s$2
  step $d/train_meta.json logs/e2_e1/kk_FD_$1_s$2.log $PY scripts/kk_sft.py --train-set outputs/kk_step2/train_sets/F_D.jsonl \
      --out $d --seed $2 --student $(mp $1) || return 1
  step $d/test/summary.json logs/e2_e1/kk_FD_$1_s$2.log $PY scripts/kk_eval.py --puzzles data/kk/fresh_test.jsonl \
      --seed $2 --adapter $d/adapter --student $(mp $1) --out $d/test && echo "[$(ts)] E1 knights F_D $1 s$2: $(kkrate $d/test/summary.json)"; }
rg_fd() {   # <student B|Q> <seed>
  local d=$RG/students/FD1_$1_s$2
  step $d/train_meta.json logs/e2_e1/rg_FD_$1_s$2.log $PY scripts/kk_sft.py --train-set $RG/train_sets_WD/F_D1.jsonl \
      --out $d --seed $2 --student $(mp $1) --plain-prompt || return 1
  step $d/test/summary.json logs/e2_e1/rg_FD_$1_s$2.log $PY scripts/rg_pilot.py --model $1 --max-tokens 8192 \
      --seed $2 --adapter $d/adapter --puzzles data/rg/crypt_test.jsonl --out $d/test \
      && echo "[$(ts)] E1 crypt F_D $1 s$2: $(rgrate $d/test/summary.json)"; }
rule51() {   # <task kk|rg> <student>: §51's rule on seed 123: F_D >= max(R_D, F-hat) + 5 (3-seed means of R_D, m8 §48;
             # F-hat: knights the fresh attacker, m8 §45; cryptarithms the best answers-only attacker, m8 §37)
  python3 -I - "$1" "$2" <<'EOF'
import json, sys
task, m = sys.argv[1], sys.argv[2]
ref = {("kk", "B"): (16.0, 36.0), ("kk", "Q"): (21.7, 28.6), ("rg", "B"): (23.8, 0.4), ("rg", "Q"): (35.2, 0.3)}[(task, m)]
if task == "kk":
    fd = 100 * json.load(open(f"outputs/kk_open/FD_{m}_s123/test/summary.json"))["solve_rate"]
else:
    fd = 100 * json.load(open(f"outputs/rg/crypt/students/FD1_{m}_s123/test/summary.json"))["by_level"]["w2x4"]["solve_rate"]
print("yes" if fd >= max(ref) + 5 else "no", round(fd, 1), max(ref))
EOF
}
lane_e1() {   # <task kk|rg> <student>
  local f=${1}_fd r
  $f $2 123 || return 1
  r=$(rule51 $1 $2); echo "[$(ts)] E1 rule §51 ($1 $2): $r"
  [[ ${r%% *} == yes ]] || return 0
  for s in 124 125; do $f $2 $s || echo "[$(ts)] E1 $1 $2 s$s failed"; done; }

echo "[$(ts)] started; GPUs: $GPUS"
for t in gsm8k math; do for s in 123 124 125; do
  [[ -f $O/mismatch_${t}_s$s.json ]] || { echo "missing $O/mismatch_${t}_s$s.json (scripts/mismatch_traces.py)"; exit 1; }; done; done
[[ -f $RG/train_sets_WD/F_D1.jsonl ]] || { echo "missing $RG/train_sets_WD/F_D1.jsonl (scripts/rg_fd_set.py)"; exit 1; }
for x in "kk B" "kk Q" "rg B" "rg Q"; do set -- $x; { lane_e1 $1 $2 || echo "[$(ts)] E1 $1 $2 failed"; } & sleep 20; done
for s in 123 124 125; do for t in gsm8k math; do { lane_e2 $t $s || echo "[$(ts)] E2 $t s$s failed"; } & sleep 20; done; done
wait
echo "[$(ts)] E2 E1 DONE"
