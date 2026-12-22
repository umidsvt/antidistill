#!/usr/bin/env bash
# m8 §64 run 3: timing test, Phi-4-mini-reasoning, programs, 3 full steps at 8,192 then 16,384 tokens; GPU 6 (claimed)
cd /home/umid/antidistill/antidistill
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KK_MASTER_PORT=29796
for L in 8192 16384; do
  CUDA_VISIBLE_DEVICES=6 $(pin 6) .venv-r/bin/python scripts/reason_grpo.py --task prog --seed 123 \
      --out outputs/reasoning2/rl_timing/phi_prog_$L --max-completion $L --max-steps 3 > logs/reason_rl/phi_prog_$L.log 2>&1
  echo "[$(date '+%F %T')] phi $L exit $?"
done
echo "[$(date '+%F %T')] TIMING DONE"
