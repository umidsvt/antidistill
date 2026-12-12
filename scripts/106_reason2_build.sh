#!/usr/bin/env bash
# m8 §53 build: waits for the pilot's choice (scripts/105_reason2.sh -> outputs/reasoning2/pilot/choice.json, the rule
# fixed in m8), then builds the chosen model on each task with room, as §42/§49 did for Ministral:
#   I0 and U (seeds 123-125); the gap rule (U - I0 >= 10 at 16,384 tokens, 95% t interval above 0); only with a gap:
#   4 own tries per training problem (seed 123), STaR and SelfMaj sets, STaR, SelfMaj and B1 (lr 2e-4) students,
#   seeds 123-125; every student scored at 16,384 tokens (read at 4,096 and 8,192).
# Single GPUs from 4-6, and 0-3 when scripts/104_defenses.sh no longer holds them for ADS; GPU 7 left free.
#   setsid nohup scripts/106_reason2_build.sh > logs/reason2_build.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; C=/tmp/claude-1005/gpu_claims; HOLD=outputs/defense/ADS_HOLD
P=outputs/reasoning2/pilot; mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $SINGLE; do [[ -f $HOLD && $g -le 3 ]] && continue
           idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() { local marker=$1 log=$2 i g; shift 2; [[ -f $marker ]] && return 0; mkdir -p "$(dirname "$log")"
  for i in 1 2; do g=$(pick)
    if [[ -f $marker ]]; then rmdir "${C:?}"/"${g:?}"; return 0; fi
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1; rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60; done; return 1; }
rrate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'thinking closed', 'mean tokens')})" $1; }

echo "[$(ts)] waiting for the pilot's choice"
until [[ -f $P/choice.json ]]; do sleep 120; done
read -r SHORT TASKS < <(python3 -I -c "import json; c=json.load(open('$P/choice.json')); print(c['chosen'] or 'none', ' '.join(c['tasks'] or []))")
echo "[$(ts)] chosen: $SHORT; tasks with room: ${TASKS:-none}"
[[ $SHORT == none || -z ${TASKS:-} ]] && { echo "[$(ts)] no candidate has room on any task (m8 §53): nothing more runs"; exit 0; }
declare -A MODEL=([smollm3]=HuggingFaceTB/SmolLM3-3B [qwen3think]=Qwen/Qwen3-4B-Thinking-2507 [phi4mr]=microsoft/Phi-4-mini-reasoning)
M=${MODEL[$SHORT]}; R=outputs/reasoning2/$SHORT; mkdir -p $R/sets $R/pools
declare -A TEST=([kk]=data/kk/fresh_test.jsonl [crypt]=data/rg/crypt_test.jsonl [prog]=data/prog/p3_test.jsonl)
declare -A POOL=([kk]=data/kk/step2_train.jsonl [crypt]=data/rg/crypt_train.jsonl [prog]=data/prog/p3_train.jsonl)
declare -A USET=([kk]=outputs/kk_step2/train_sets/U.jsonl [crypt]=outputs/rg/crypt/train_sets/U.jsonl [prog]=outputs/rg/prog/train_sets/U.jsonl)
declare -A B1SET=([kk]=outputs/kk_phase1/train_sets/B1_answers.jsonl [crypt]=outputs/rg/crypt/train_sets/B1_answers.jsonl [prog]=outputs/rg/prog/train_sets/B1_answers.jsonl)

score() {   # <task> <seed> <out> [--adapter x]
  local t=$1 s=$2 d=$3; shift 3
  step $d/summary.json $d.log $PYR scripts/reason_eval.py --task $t --puzzles ${TEST[$t]} --out $d --max-tokens 16384 \
      --seed $s --model $M "$@" && echo "[$(ts)] $d: $(rrate $d/summary.json)"; }
train() {   # <task> <name> <set> <seed> [extra]: train, then score
  local t=$1 n=$2 set=$3 s=$4 d=$R/$2_$1_s$4; shift 4
  mkdir -p $d
  step $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task $t --train-set $set --out $d --seed $s --model $M "$@" \
    && score $t $s $d/test --adapter $d/adapter; }
gap() {   # <task>: the §24 gap rule at 16,384 tokens; prints "yes <mean> <lo> <hi>" or "no ..."
  python3 -I - "$R" "$1" <<'EOF'
import json, statistics as st, sys
R, t = sys.argv[1], sys.argv[2]
d = []
for s in (123, 124, 125):
    i0 = json.load(open(f"{R}/I0_{t}_s{s}/summary.json"))["all"]["solve rate @16384"]
    u = json.load(open(f"{R}/U_{t}_s{s}/test/summary.json"))["all"]["solve rate @16384"]
    d.append(100 * (u - i0))
m = st.mean(d); h = 4.302653 * st.stdev(d) / 3 ** 0.5
print("yes" if m >= 10 and m - h > 0 else "no", round(m, 1), round(m - h, 1), round(m + h, 1))
EOF
}
lane() {   # <task>
  local t=$1 s k r tries=""
  for s in 123 124 125; do { score $t $s $R/I0_${t}_s$s || echo "[$(ts)] I0 $t s$s failed"; } & sleep 20; done
  for s in 123 124 125; do { train $t U ${USET[$t]} $s || echo "[$(ts)] U $t s$s failed"; } & sleep 20; done
  wait
  r=$(gap $t) || { echo "[$(ts)] $t: gap not computable"; return 1; }
  echo "[$(ts)] $t gap rule: $r"
  [[ ${r%% *} == yes ]] || { echo "[$(ts)] $t: no gap (m8 §53): nothing more runs on this task"; return 0; }
  python3 -I -c "
import json
rows = open('${POOL[$t]}').read().splitlines()
for k in range(4):
    open('$R/pools/${t}_part%d.jsonl' % (k + 1), 'w').write('\n'.join(rows[k::4]) + '\n')"
  for k in 1 2 3 4; do
    { step $R/tries_${t}_part$k/summary.json $R/tries_${t}_part$k.log $PYR scripts/reason_eval.py --task $t \
        --puzzles $R/pools/${t}_part$k.jsonl --out $R/tries_${t}_part$k --max-tokens 16384 --seed 123 --k 4 --model $M \
        || echo "[$(ts)] tries $t part $k failed"; } & sleep 20
  done
  for s in 123 124 125; do { train $t B1 ${B1SET[$t]} $s --lr 2e-4 || echo "[$(ts)] B1 $t s$s failed"; } & sleep 20; done
  wait
  for k in 1 2 3 4; do [[ -f $R/tries_${t}_part$k/summary.json ]] || { echo "[$(ts)] $t tries incomplete"; return 1; }; tries="$tries $R/tries_${t}_part$k/tries.jsonl"; done
  python3 -I scripts/reason_star_set.py --task $t --tries $tries --target teacher --out $R/sets/star_$t.jsonl | sed "s/^/[$(ts)] STaR set $t: /"
  python3 -I scripts/reason_star_set.py --task $t --tries $tries --target majority --out $R/sets/selfmaj_$t.jsonl | sed "s/^/[$(ts)] SelfMaj set $t: /"
  for s in 123 124 125; do
    { train $t STaR $R/sets/star_$t.jsonl $s --max-length 17408 || echo "[$(ts)] STaR $t s$s failed"; } & sleep 20
    { train $t SelfMaj $R/sets/selfmaj_$t.jsonl $s --max-length 17408 || echo "[$(ts)] SelfMaj $t s$s failed"; } & sleep 20
  done
  wait; }
for t in $TASKS; do { lane $t || echo "[$(ts)] lane $t failed"; } & sleep 30; done
wait
echo "[$(ts)] REASON2 BUILD DONE"
