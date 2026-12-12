#!/usr/bin/env bash
# m8 §54: the knights summary defense on GPUs 4-5 (one gpt-oss-120b engine, NCCL all-reduce, at most 128 sequences:
# the settings that ran the programs rewrite; two engines starting together fail in vLLM's custom all-reduce).
# Claims GPU 4 when it is free and holds it until GPU 5 is free too. Writes outputs/defense/kk/summary/set.jsonl, which
# scripts/104_defenses.sh waits for to train the defended students.
#   setsid nohup scripts/108_kk_summary.sh >> logs/defenses.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims; O=outputs/defense/kk/summary; mkdir -p $O logs/defense
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
ts() { date '+%F %T'; }
until idle 4 && mkdir $C/4 2>/dev/null; do sleep 30; done
until idle 5 && mkdir $C/5 2>/dev/null; do sleep 30; done
echo "[$(ts)] kk summary on GPUs 4,5 (one engine, NCCL, 128 sequences)"
for i in 1 2; do
  [[ -f $O/all.jsonl.summary.json ]] && break
  CUDA_VISIBLE_DEVICES=4,5 $(pin 4,5) env PATH="$PWD/.venv-infer/bin:$PATH" .venv-infer/bin/python scripts/defend_text.py \
      --task kk --mode summary --pool data/kk/step2_train.jsonl --teacher outputs/kk_step2/gen --out $O/all.jsonl \
      --custom-allreduce 0 --max-num-seqs 128 >> logs/defense/kk_summary_all.log 2>&1 \
    || echo "[$(ts)] kk summary try $i failed: $(grep -a -E 'Error' logs/defense/kk_summary_all.log | tail -1 | cut -c1-200)"
done
rmdir "${C:?}/4" "${C:?}/5"
[[ -f $O/all.jsonl.summary.json ]] && cp $O/all.jsonl $O/set.jsonl \
  && echo "[$(ts)] kk summary: $(tr -d '\n ' < $O/all.jsonl.summary.json); set $(wc -l < $O/set.jsonl) rows"
