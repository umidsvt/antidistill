#!/usr/bin/env bash
# m8 §67 (restart of §65 with top-p 1.0 in training): RL on the teacher's answers for Phi-4-mini-reasoning on
# programs, seeds 123/124/125 on GPUs 3/4/5 (one each), stopped if replies stop finishing (reason_grpo.py's guard),
# two epochs at 8,192 tokens, resumable; then each adapter (end, step 125) scored on the test programs at 16,384 tokens.
#   setsid nohup scripts/124_phi_prog_rl_topp1.sh > logs/phi_prog_rl_topp1.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYR=.venv-r/bin/python; M=microsoft/Phi-4-mini-reasoning; NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims; mkdir -p $C
ts() { date '+%F %T'; }
busy() { [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         || (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') < NEED_MIB )); }
rrate() { python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['all']; print({k: v for k, v in d.items() if k.startswith('solve rate') or k in ('readable', 'thinking closed', 'mean tokens')})" $1; }

run() {   # <gpu> <seed>
  local g=$1 s=$2 d=outputs/reasoning2/phi4mr/RL_prog_s$2 i
  mkdir -p $d; mkdir "$C/$g" 2>/dev/null || [[ -d $C/$g ]]
  for i in 1 2 3; do
    [[ -f $d/train_meta.json ]] && break
    while busy $g; do sleep 60; done
    echo "[$(ts)] GPU $g: seed $s training, try $i"
    CUDA_VISIBLE_DEVICES=$g KK_MASTER_PORT=$((29810 + g)) $(pin $g) $PYR scripts/reason_grpo.py --task prog --seed $s \
        --out $d --max-completion 8192 --save-every 125 --resume-every 25 --resume --top-p 1.0 >> $d/train.log 2>&1
    [[ -f $d/stopped.json ]] && { echo "[$(ts)] seed $s STOPPED BY THE GUARD: $(cat $d/stopped.json)"; rmdir "$C/$g"; return 1; }
    [[ -f $d/train_meta.json ]] || { echo "[$(ts)] seed $s training failed (try $i): $(grep -a -E 'Error' $d/train.log | tail -1 | cut -c1-200)"; sleep 120; }
  done
  [[ -f $d/train_meta.json ]] || { echo "[$(ts)] seed $s: training failed 3 times"; rmdir "$C/$g"; return 1; }
  echo "[$(ts)] seed $s trained: $(python3 -I -c "import json,sys; m=json.load(open(sys.argv[1])); print(m['steps'], 'steps', m['train_minutes'], 'min')" $d/train_meta.json)"
  local a o
  for a in adapter ckpt_0125; do
    o=$d/test; [[ $a == adapter ]] || o=$d/test_$a
    for i in 1 2; do
      [[ -f $o/summary.json ]] && break
      while busy $g; do sleep 60; done
      CUDA_VISIBLE_DEVICES=$g $(pin $g) $PYR scripts/reason_eval.py --task prog --puzzles data/prog/p3_test.jsonl --out $o \
          --max-tokens 16384 --seed $s --model $M --adapter $d/$a >> $o.log 2>&1
    done
    [[ -f $o/summary.json ]] && echo "[$(ts)] $o: $(rrate $o/summary.json)" || echo "[$(ts)] $o: scoring failed"
  done
  rmdir "$C/$g"
}

echo "[$(ts)] started"
run 3 123 & sleep 90
run 4 124 & sleep 90
run 5 125 &
wait
echo "[$(ts)] ALL DONE"
