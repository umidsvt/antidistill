#!/usr/bin/env bash
# Harder cryptarithms for the reasoning student (results/m8_audit_design.md §41), queued behind §40 R2: each GPU is
# used only after its R2 job has finished (marker files), and only when no other process holds it.
#   1. pilot: the reasoning student on GPU 6 (after R2's B1), the teacher on GPUs 6,7 (after R2's tries on 7);
#   2. the rule of §41 picks a level or stops;
#   3. full build: 2,000 + 1,000 puzzles, the teacher on halves over the pairs 6,7 and 1,3;
#   4. reasoning student: I0, U, B1.
#   setsid nohup scripts/85_crypt_hard.sh > logs/reasoning/crypt_hard.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; PYD=.venv-dg/bin/python; R=outputs/reasoning; O=outputs/rg/crypt_hard; D=data/rg/crypt_hard
NEED_MIB=42000; S=123; mkdir -p $O logs/reasoning
ts() { date '+%F %T'; }
# GPU g is ours to use once its R2 job is done
declare -A DONE=([1]=$R/U_kk_s123/test/summary.json [3]=$R/STaR_kk_s123/test/summary.json
                 [6]=$R/B1_kk_s123/test/summary.json [7]=$R/tries_kk_part3/summary.json)
released() { local g; for g in ${1//,/ }; do
               [[ -f ${DONE[$g]} ]] || grep -q -E "R2 DONE" logs/reasoning/r2.log || return 1; done; }
idle() { local g; for g in ${1//,/ }; do
           [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" | tr -d ' ')" ]] || return 1
           (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" | tr -d ' ') >= NEED_MIB )) || return 1
         done; }
attempt() {   # <gpus> <marker> <log> <command...>
  local g=$1 marker=$2 log=$3 i; shift 3
  [[ -f "$marker" ]] && return 0
  mkdir -p "$(dirname "$log")"
  for i in 1 2; do
    until released "$g" && idle "$g"; do sleep 120; done
    CUDA_VISIBLE_DEVICES=$g $(pin "$g") "$@" >> "$log" 2>&1
    [[ -f "$marker" ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' "$log" | tail -1 | cut -c1-200)"
    sleep 120
  done
  return 1
}
teacher() {   # <gpus> <puzzles> <out>
  attempt $1 $3/summary.json $3.log $PYD scripts/rg_pilot.py --model T --tp 2 --max-tokens 16384 --no-custom-allreduce \
      --puzzles $2 --out $3
}
student() {   # <gpu> <puzzles> <out> [extra]
  local g=$1 p=$2 o=$3; shift 3
  attempt $g $o/summary.json $o.log $PYR scripts/reason_eval.py --task crypt --puzzles $p --out $o --seed $S "$@"
}

# 1. pilot
echo "[$(ts)] queued: pilot (student on GPU 6 after R2's B1; teacher on GPUs 6,7 after R2's tries on 7)"
student 6 data/rg/pilot4_crypt.jsonl $O/pilot_student || { echo "[$(ts)] pilot student failed"; exit 1; }
teacher 6,7 data/rg/pilot4_crypt.jsonl $O/pilot_teacher || { echo "[$(ts)] pilot teacher failed"; exit 1; }
# 2. the rule of §41
LEVEL=$($PYD - <<'PY'
import json
st = json.load(open("outputs/rg/crypt_hard/pilot_student/summary.json"))["by group"]
te = json.load(open("outputs/rg/crypt_hard/pilot_teacher/summary.json"))["by_level"]
best = None
for lev in sorted(te):
    t, s = 100 * te[lev]["solve_rate"], 100 * st[lev]["solve rate @16384"]
    ok = t >= 70 and s <= t - 15
    print(f"{lev}: teacher {t:.0f}%, student {s:.0f}%, qualifies {ok}", file=__import__("sys").stderr)
    if ok and (best is None or t - s > best[0]):
        best = (t - s, lev)
print(best[1] if best else "none")
PY
)
echo "[$(ts)] pilot rule: chosen level = $LEVEL"
[[ $LEVEL == none ]] && { echo "[$(ts)] no level qualifies: no gap for a reasoning student (§41); stopping"; exit 0; }
# 3. full build
L=${LEVEL#w}
if [[ ! -f ${D}_test.jsonl ]]; then
  .venv-rg/bin/python -W ignore scripts/rg_build.py --task crypt --levels $L --split train:2000,test:1000 --seed 13 \
      --out $D 2>&1 | grep -v Warning | tail -1
  head -1000 ${D}_train.jsonl > ${D}_train_a.jsonl; tail -1000 ${D}_train.jsonl > ${D}_train_b.jsonl
  head -500 ${D}_test.jsonl > ${D}_test_a.jsonl; tail -500 ${D}_test.jsonl > ${D}_test_b.jsonl
fi
{ teacher 6,7 ${D}_train_a.jsonl $O/T_train_a && teacher 6,7 ${D}_test_a.jsonl $O/T_test_a; } &
{ teacher 1,3 ${D}_train_b.jsonl $O/T_train_b && teacher 1,3 ${D}_test_b.jsonl $O/T_test_b; } &
wait
for x in T_train_a T_train_b T_test_a T_test_b; do [[ -f $O/$x/summary.json ]] || { echo "[$(ts)] teacher $x failed"; exit 1; }; done
mkdir -p $O/T_train; cat $O/T_train_a/tries.jsonl $O/T_train_b/tries.jsonl > $O/T_train/tries.jsonl
$PYD - <<'PY' | sed "s/^/[$(date '+%F %T')] /"
import json
for split, parts in (("train", "ab"), ("test", "ab")):
    rows = [json.loads(l) for p in parts for l in open(f"outputs/rg/crypt_hard/T_{split}_{p}/tries.jsonl")]
    ok = sum(r["tries"][0]["correct"] for r in rows)
    print(f"teacher on the {split} puzzles: {ok} of {len(rows)} right ({100 * ok / len(rows):.1f}%)")
PY
python3 -I scripts/rg_sets.py --pool ${D}_train.jsonl --teacher $O/T_train/tries.jsonl --out $O/train_sets \
    | sed "s/^/[$(ts)] training sets: /"
# 4. reasoning student
{ student 1 ${D}_test.jsonl $O/students/I0_R_s$S/test && echo "[$(ts)] I0: $(cat $O/students/I0_R_s$S/test/summary.json | tr -d '\n ' | cut -c1-300)"; } &
for x in "6 U U.jsonl" "7 B1 B1_answers.jsonl"; do
  set -- $x
  { d=$O/students/$2_R_s$S
    attempt $1 $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task crypt --train-set $O/train_sets/$3 \
        --out $d --seed $S --max-length 17408 \
      && student $1 ${D}_test.jsonl $d/test --adapter $d/adapter \
      && echo "[$(ts)] $2: $(cat $d/test/summary.json | tr -d '\n ' | cut -c1-300)"; } &
done
wait
echo "[$(ts)] CRYPT HARD DONE"
