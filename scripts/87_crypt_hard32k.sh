#!/usr/bin/env bash
# Cryptarithms with the teacher at 32k tokens (results/m8_audit_design.md §42), GPUs G (one group, tensor parallel 4):
# the teacher pilot, the rule, then (if a level qualifies) the build, the training sets and I0.
#   setsid nohup scripts/87_crypt_hard32k.sh > logs/reasoning/crypt_hard32k.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PYD=.venv-dg/bin/python; PYR=.venv-r/bin/python; O=outputs/rg/crypt_hard32k; D=data/rg/crypt_hard32k; NEED_MIB=42000
G=${G:-4,5,6,7}; require_one_group "$G"; mkdir -p $O
ts() { date '+%F %T'; }
idle() { local g; for g in ${1//,/ }; do
           [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" | tr -d ' ')" ]] || return 1
           (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" | tr -d ' ') >= NEED_MIB )) || return 1
         done; }
attempt() {   # <gpus> <marker> <log> <command...>
  local g=$1 marker=$2 log=$3 i; shift 3
  [[ -f "$marker" ]] && return 0
  for i in 1 2; do
    until idle "$g"; do sleep 120; done
    CUDA_VISIBLE_DEVICES=$g $(pin "$g") "$@" >> "$log" 2>&1
    [[ -f "$marker" ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPUs $g: $log :: $(grep -a -E 'Error' "$log" | tail -1 | cut -c1-200)"; sleep 120
  done
  return 1
}
teacher() { attempt $G $2/summary.json $2.log $PYD scripts/rg_pilot.py --model T --tp 4 --max-tokens 32768 \
              --no-custom-allreduce --puzzles $1 --out $2; }
echo "[$(ts)] teacher pilot at 32,768 tokens on GPUs $G"
teacher data/rg/pilot4_crypt.jsonl $O/pilot_teacher || { echo "[$(ts)] pilot teacher failed"; exit 1; }
LEVEL=$($PYD - <<'PY'
import json, sys
st = json.load(open("outputs/rg/crypt_hard/pilot_student/summary.json"))["by group"]
te = json.load(open("outputs/rg/crypt_hard32k/pilot_teacher/summary.json"))["by_level"]
best = None
for lev in sorted(te):
    t, s = 100 * te[lev]["solve_rate"], 100 * st[lev]["solve rate @16384"]
    ok = t >= 70 and s <= t - 15
    print(f"{lev}: teacher {t:.0f}% (finished {100 * te[lev]['finished']:.0f}%, {te[lev]['mean_tokens']:.0f} tokens), student {s:.0f}%, qualifies {ok}", file=sys.stderr)
    if ok and (best is None or t - s > best[0]):
        best = (t - s, lev)
print(best[1] if best else "none")
PY
)
echo "[$(ts)] pilot rule: chosen level = $LEVEL"
[[ $LEVEL == none ]] && { echo "[$(ts)] no level qualifies: no gap for a reasoning student (§42); stopping"; exit 0; }
L=${LEVEL#w}
[[ -f ${D}_test.jsonl ]] || .venv-rg/bin/python -W ignore scripts/rg_build.py --task crypt --levels $L \
    --split train:2000,test:1000 --seed 13 --out $D 2>&1 | grep -v Warning | tail -1
teacher ${D}_train.jsonl $O/T_train || { echo "[$(ts)] teacher on training puzzles failed"; exit 1; }
teacher ${D}_test.jsonl $O/T_test || { echo "[$(ts)] teacher on test puzzles failed"; exit 1; }
for x in T_train T_test; do echo "[$(ts)] $x: $($PYD -c "import json; d=json.load(open('$O/$x/summary.json'))['by_level']; print({k: (v['solve_rate'], v['finished'], v['mean_tokens']) for k, v in d.items()})")"; done
python3 -I scripts/rg_sets.py --pool ${D}_train.jsonl --teacher $O/T_train/tries.jsonl --out $O/train_sets \
    | sed "s/^/[$(ts)] training sets: /"
d=$O/students/I0_R_s123
attempt ${G%%,*} $d/test/summary.json $d/test.log $PYR scripts/reason_eval.py --task crypt --puzzles ${D}_test.jsonl \
    --out $d/test --seed 123 && echo "[$(ts)] I0: $(tr -d '\n ' < $d/test/summary.json | cut -c1-300)"
echo "[$(ts)] CRYPT HARD 32K DONE (U and B1 to be set up for long replies)"
