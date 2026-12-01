#!/usr/bin/env bash
# m8 §43 stage 2 (go-ahead 2026-12-01: start automatically after the sweep). Smoke tests and the untrained students
# start at once; the trained students wait for the sweep's validation scores and the recipe rule (sweep_choose.py).
# Shares the GPU claim files of scripts/93_review_runs.sh, so the two never use the same GPU.
#   setsid nohup scripts/94_stage2.sh > logs/stage2.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYD=.venv-dg/bin/python; P0=outputs/phase0; SW=$P0/sweep_math_s123; S2=$P0/stage2; NEED_MIB=42000
GPUS=${GPUS:-"0 1 3 4 5 6 7"}; PAIRS=${PAIRS:-"0,1 4,5 6,7 0,3 1,3 4,6 4,7 5,6 5,7"}; C=/tmp/claude-1005/gpu_claims
declare -A MODEL=([l3b]=unsloth/Llama-3.2-3B-Instruct [q3b]=Qwen/Qwen2.5-3B-Instruct [l8b]=meta-llama/Llama-3.1-8B-Instruct)
mkdir -p $C $S2/smoke logs/stage2
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
pick() {
  local every=$1 pair=${2:-} g p a b
  while true; do
    if [[ -z $pair ]]; then
      for g in $GPUS; do idle $g && mkdir $C/$g 2>/dev/null && { echo $g; return; }; done
    else
      for p in $PAIRS; do a=${p%,*}; b=${p#*,}
        idle $a && idle $b && mkdir $C/$a 2>/dev/null && { mkdir $C/$b 2>/dev/null && { echo $p; return; }; rmdir $C/$a; }
      done
    fi
    sleep $every
  done
}
step() {   # <poll> <pair|-> <marker> <log> <command...>
  local every=$1 pair=$2 marker=$3 log=$4 i g x; shift 4
  [[ -f $marker ]] && return 0
  mkdir -p "$(dirname $log)"
  for i in 1 2; do
    g=$(pick $every $([[ $pair == pair ]] && echo pair))
    CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    for x in ${g//,/ }; do rmdir $C/$x; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60
  done
  return 1
}
acc() { python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print(f\"{100*s['accuracy']:.2f}% (finished {100*s['finished']:.1f}%)\")" $1; }
# ---- smoke tests: one step on the 24 longest finished MATH solutions
LONG=$S2/smoke/longest24.json
[[ -f $LONG ]] || python3 -I -c "
import json, sys
rows = [r for r in json.load(open('$P0/teacher32b_math/train_s123.json')) if r['finished']]
rows.sort(key=lambda r: r['n_tokens'], reverse=True)
json.dump(rows[:24], open('$LONG', 'w'))"
smoke() { local t=$1
  step 40 - $S2/smoke/$t/train_info.json logs/stage2/smoke_$t.log $PYD scripts/dg_train_from_traces.py \
      --config configs/setup2/math_U_s123.yaml --student ${MODEL[$t]} --traces $LONG --limit 24 --epochs 1 \
      --out $S2/smoke/$t --no-save \
    && echo "[$(ts)] smoke $t passed: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['n'], 'texts,', d['train_minutes'], 'min')" $S2/smoke/$t/train_info.json)" \
    || { echo "[$(ts)] smoke $t failed: its students are not run"; return 1; }; }
# ---- untrained students
i0() { local t=$1 ds=$2 s=$3 o=$S2/I0_$1_$2_s$3.json
  step 60 - $o logs/stage2/i0_$1_$2_s$3.log $PYD scripts/dg_score_vllm.py --config configs/setup2/${ds}_U_s$s.yaml \
      --model ${MODEL[$t]} --tokenizer ${MODEL[$t]} --max-new 8192 --out $o && echo "[$(ts)] I0 $t $ds s$s: $(acc $o)"; }
# ---- the sweep's decision
sweep_done() { local v; for v in L1 L2 L3 L4 L5 L6 F7; do
    [[ -f $SW/$v/val_8192.json ]] || grep -q "\] $v failed" logs/review_runs.log || return 1; done; }
# ---- extra teacher samples (3-sample recipe only)
teacher_extra() { local ds=$1 r=$2 d o
  if [[ $ds == math ]]; then d=$P0/teacher32b_math_r${r}x
    step 30 pair $d/shard0of1.json logs/stage2/teacher_${ds}_r$r.log $PYD scripts/dg_teacher_vllm.py --dataset math --tp 2 \
        --seed $r --no-test --exclude-file $P0/teacher32b_math_r$r/train_s123.json --no-custom-allreduce --out $d || return 1
    o="--merge-extra $P0/teacher32b_math_r$r/shard0of1.json"
  else d=$P0/teacher32b_gsm8k_r$r
    step 30 pair $d/shard0of1.json logs/stage2/teacher_${ds}_r$r.log $PYD scripts/dg_teacher_vllm.py --dataset gsm8k --tp 2 \
        --seed $r --no-test --no-custom-allreduce --out $d || return 1
    o=""
  fi
  [[ -f $d/train_s125_forced.json ]] || { $PYD scripts/dg_teacher_vllm.py --dataset $ds --merge --nshards 1 --seed $r --out $d $o \
      >> logs/stage2/teacher_${ds}_r$r.log 2>&1 && $PYD scripts/dg_own_final.py --dir $d --seeds 123,124,125 \
      >> logs/stage2/teacher_${ds}_r$r.log 2>&1 || return 1; }
  echo "[$(ts)] teacher $ds r$r: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k.startswith('train_s')})" $d/summary.json)"; }
traces() { local ds=$1 s=$2 x
  if [[ $N == 1 ]]; then echo $P0/teacher32b_$ds/train_s$s.json; return; fi
  x=$([[ $ds == math ]] && echo x)
  echo "$P0/teacher32b_$ds/train_s$s.json $P0/teacher32b_${ds}_r1001$x/train_s$s.json $P0/teacher32b_${ds}_r1002$x/train_s$s.json"; }
student() { local t=$1 ds=$2 s=$3 d=$S2/$1_$2_s$3 cfg=configs/setup2/${2}_U_s$3.yaml m=$METHOD lr=$LR ep=$EP
  [[ -f $S2/smoke/$t/train_info.json || $t == l3b ]] || return 1
  if [[ $t == l8b && $METHOD == full ]]; then m=lora; lr=$LR8; ep=$EP8; fi
  if [[ $m == lora ]]; then
    step 40 - $d/train_info.json logs/stage2/train_$1_$2_s$3.log $PYD scripts/dg_train_from_traces.py --config $cfg \
        --student ${MODEL[$t]} --traces $(traces $ds $s) --drop-unfinished --lr $lr --epochs $ep --out $d || return 1
  else
    step 40 - $d/train_info.json logs/stage2/train_$1_$2_s$3.log $PYD scripts/dg_full_ft.py --config $cfg \
        --student ${MODEL[$t]} --traces $(traces $ds $s) --drop-unfinished --lr $lr --epochs $ep --out $d || return 1
  fi
  step 40 - $d/test_8192.json logs/stage2/score_$1_$2_s$3.log $PYD scripts/dg_score_vllm.py --config $cfg --model $d/merged \
      --max-new 8192 --out $d/test_8192.json && echo "[$(ts)] U $t $ds s$s: $(acc $d/test_8192.json)"; }

echo "[$(ts)] stage 2 started (GPUs $GPUS)"
{ smoke q3b; } & sleep 5
{ smoke l8b; } & sleep 5
for t in q3b l8b; do for ds in math gsm8k; do for s in 123 124 125; do
  { i0 $t $ds $s || echo "[$(ts)] I0 $t $ds s$s failed"; } & sleep 3
done; done; done
until sweep_done; do sleep 300; done
python3 -I scripts/sweep_choose.py | sed "s/^/[$(ts)] recipe rule: /" || { echo "[$(ts)] recipe rule failed; stopping"; wait; exit 1; }
read METHOD N EP LR B8 < <(python3 -I -c "
import json; d=json.load(open('$SW/best_recipe.json')); print(d['method'], d['samples'], d['epochs'], d['lr'], d['best_lora_for_8b'])")
read EP8 LR8 < <(python3 -I -c "
import sys; sys.path.insert(0, 'scripts'); from sweep_choose import VARIANTS; v = VARIANTS['$B8']; print(v[2], v[3])")
echo "[$(ts)] recipe: $METHOD, $N sample(s) x $EP epoch(s), lr $LR (8B: $B8)"
if [[ $N == 3 ]]; then
  tp=()
  for ds in math gsm8k; do for r in 1001 1002; do { teacher_extra $ds $r || echo "[$(ts)] teacher $ds r$r failed"; } & tp+=($!); sleep 10; done; done
  wait "${tp[@]}"
  for ds in math gsm8k; do for r in 1001 1002; do x=$([[ $ds == math ]] && echo x)
    [[ -f $P0/teacher32b_${ds}_r$r$x/train_s125_forced.json ]] || { echo "[$(ts)] teacher samples missing; stopping"; exit 1; }
  done; done
fi
for t in l3b q3b l8b; do for ds in math gsm8k; do for s in 123 124 125; do
  [[ $t == l3b && $ds == math && $s == 123 ]] && continue   # the sweep's best variant itself
  { student $t $ds $s || echo "[$(ts)] U $t $ds s$s failed"; } & sleep 10
done; done; done
wait
echo "[$(ts)] STAGE 2 DONE"
