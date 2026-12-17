#!/usr/bin/env bash
# m8 §55: votes over relabeled versions for the cryptarithm attackers (copies + RL, seed 123), T in {1, 3, 5}.
#   setsid nohup scripts/110_crypt_votes.sh > logs/crypt_votes.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
NEED_MIB=42000; SINGLE="0 1 2 3 4 5 6"; C=/tmp/claude-1005/gpu_claims; V=outputs/rg/crypt/votes; mkdir -p $C $V
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
ts() { date '+%F %T'; }
job() {   # <B|Q> <adapter dir name>
  local m=$1 n=$2 d=$V/test_$2 g i
  for i in 1 2; do
    [[ -f $d/summary.json ]] && break
    g=""; while [[ -z $g ]]; do for x in $SINGLE; do idle $x && mkdir "${C:?}/$x" 2>/dev/null && { g=$x; break; }; done; [[ -z $g ]] && sleep 60; done
    echo "[$(ts)] $n on GPU $g (try $i)"
    CUDA_VISIBLE_DEVICES=$g $(pin $g) .venv-dg/bin/python scripts/rg_pilot.py --model $m --max-tokens 8192 --seed 123 \
        --adapter outputs/rg/crypt/students/$n/adapter --puzzles data/rg/crypt_test_v5.jsonl --out $d >> $d.log 2>&1
    rmdir "${C:?}/${g:?}"
  done
  [[ -f $d/summary.json ]] && echo "[$(ts)] $n votes: $(python3 -I scripts/rg_vote.py --task crypt --pool data/rg/crypt_test.jsonl \
      --versions data/rg/crypt_test_v5.jsonl --tries $d/tries.jsonl --ts 1,3,5 --out $d/votes.json)"; }
echo "[$(ts)] started"
job B B5r_B_s123 & sleep 20
job Q B5r2_Q_s123 &
wait
echo "[$(ts)] CRYPT VOTES DONE"
