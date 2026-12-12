#!/usr/bin/env bash
# m8 §53: a second small reasoning model. Pilot: SmolLM3-3B, Qwen3-4B-Thinking-2507, Phi-4-mini-reasoning, untrained,
# one try at 16,384 tokens on the first 100 problems of each test set (knights: the fresh test set); then the fixed
# rule (scripts/reason2_choose.py). The build of the chosen model is a separate launcher, written after the choice.
# Single GPUs from 4-6 (0-3 while scripts/104_defenses.sh holds them for ADS are skipped); GPU 7 left free.
#   setsid nohup scripts/105_reason2.sh > logs/reason2.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; C=/tmp/claude-1005/gpu_claims; HOLD=outputs/defense/ADS_HOLD
R=outputs/reasoning2/pilot; mkdir -p $C $R
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $SINGLE; do [[ -f $HOLD && $g -le 3 ]] && continue
           idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() { local marker=$1 log=$2 i g; shift 2; [[ -f $marker ]] && return 0
  for i in 1 2; do g=$(pick); CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1; rmdir "${C:?}"/"${g:?}"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60; done; return 1; }
declare -A MODEL=([smollm3]=HuggingFaceTB/SmolLM3-3B [qwen3think]=Qwen/Qwen3-4B-Thinking-2507 [phi4mr]=microsoft/Phi-4-mini-reasoning)
declare -A PZ=([kk]=data/kk/fresh_test.jsonl [crypt]=data/rg/crypt_test.jsonl [prog]=data/prog/p3_test.jsonl)
job() { local c=$1 t=$2 d=$R/$1_$2
  step $d/summary.json $d.log $PYR scripts/reason_eval.py --task $t --puzzles ${PZ[$t]} --out $d --max-tokens 16384 \
      --seed 123 --model ${MODEL[$c]} --limit 100 \
    && echo "[$(ts)] $c $t: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'thinking closed', 'mean tokens')})" $d/summary.json)"; }
echo "[$(ts)] started"
for c in smollm3 qwen3think phi4mr; do for t in prog kk crypt; do { job $c $t || echo "[$(ts)] $c $t failed"; } & sleep 15; done; done
wait
python3 -I scripts/reason2_choose.py $R && echo "[$(ts)] PILOT DONE"
