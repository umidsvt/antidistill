#!/usr/bin/env bash
# m8 §64 run 3: timing test, Ministral-3-3B-Reasoning, programs, 2 full steps at 8,192 then 16,384 tokens; GPU 6 (claimed)
cd /home/umid/antidistill/antidistill
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KK_MASTER_PORT=29796
for L in 8192 16384; do
  CUDA_VISIBLE_DEVICES=6 $(pin 6) .venv-r/bin/python scripts/reason_grpo.py --model mistralai/Ministral-3-3B-Reasoning-2512 \
      --task prog --seed 123 --out outputs/reasoning2/rl_timing/ministral_prog_$L --max-completion $L --max-steps 2 \
      > logs/reason_rl/ministral_prog_$L.log 2>&1
  echo "[$(date '+%F %T')] ministral $L exit $?"
done
echo "[$(date '+%F %T')] MINISTRAL TIMING DONE"
