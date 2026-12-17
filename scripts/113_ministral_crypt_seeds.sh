#!/usr/bin/env bash
# m8 §58: Ministral on cryptarithms, I0 and U for seeds 124-125 (as seed 123).
#   setsid nohup scripts/113_ministral_crypt_seeds.sh > logs/ministral_crypt_seeds.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; C=/tmp/claude-1005/gpu_claims; R=outputs/reasoning; mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() { local g; while true; do for g in $SINGLE; do idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; sleep 60; done; }
step() { local marker=$1 log=$2 i g; shift 2; [[ -f $marker ]] && return 0
  for i in 1 2; do g=$(pick)
    if [[ -f $marker ]]; then rmdir "${C:?}/$g"; return 0; fi
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1; rmdir "${C:?}/$g"
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60; done; return 1; }
rrate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'mean tokens')})" $1; }
lane() {   # <seed>
  local s=$1 d=$R/U_crypt_s$1
  { step $R/I0_crypt_s$s/summary.json $R/I0_crypt_s$s.log $PYR scripts/reason_eval.py --task crypt \
      --puzzles data/rg/crypt_test.jsonl --out $R/I0_crypt_s$s --max-tokens 16384 --seed $s \
    && echo "[$(ts)] I0 crypt s$s: $(rrate $R/I0_crypt_s$s/summary.json)"; } &
  sleep 20
  mkdir -p $d
  { step $d/train_meta.json $d/train.log $PYR scripts/reason_sft.py --task crypt --train-set outputs/rg/crypt/train_sets/U.jsonl \
      --out $d --seed $s \
    && step $d/test/summary.json $d/test.log $PYR scripts/reason_eval.py --task crypt --puzzles data/rg/crypt_test.jsonl \
      --out $d/test --max-tokens 16384 --seed $s --adapter $d/adapter \
    && echo "[$(ts)] U crypt s$s: $(rrate $d/test/summary.json)"; } &
  wait; }
echo "[$(ts)] started"
lane 124 & sleep 30
lane 125 &
wait
echo "[$(ts)] MINISTRAL CRYPT SEEDS DONE"
