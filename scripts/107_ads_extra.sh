#!/usr/bin/env bash
# m8 §54 amendment (the user, 2026-12-10: "if none pass, try λ 0.005"). Waits for scripts/104_defenses.sh's ADS choice
# (outputs/defense/prog/ads/calib/choice.json). If a lambda of 0.01 / 0.02 / 0.05 qualified, it does nothing (104 runs
# that lambda). If none did: holds GPUs 0-3 again, calibrates lambda 0.005 on the same 100 programs, applies the rule to
# {0.005, 0.01, 0.02, 0.05}; if 0.005 qualifies, the 2,000 training solutions at 0.005, the defended set and the
# defended students (Llama, Qwen, seeds 123-125), as 104 would have.
#   setsid nohup scripts/107_ads_extra.sh > logs/ads_extra.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export PYTHONPATH=third_party/ext/distillation-game/src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYD=.venv-dg/bin/python; NEED_MIB=42000; SINGLE="4 5 6 0 1 2 3"; QUAD="0,1,2,3"; C=/tmp/claude-1005/gpu_claims
O=outputs/defense; A=$O/prog/ads; mkdir -p $C
ts() { date '+%F %T'; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         && (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') >= NEED_MIB )); }
claim_all() { local got=() g x
  for g in ${1//,/ }; do
    if idle $g && mkdir "${C:?}/$g" 2>/dev/null; then got+=($g); else
      for x in "${got[@]}"; do rmdir "${C:?}/$x"; done; return 1; fi
  done; return 0; }
pick() { local g
  while true; do
    if [[ $1 == quad ]]; then claim_all $QUAD && { echo $QUAD; return; }
    else for g in $SINGLE; do [[ -f $O/ADS_HOLD && $g -le 3 ]] && continue
           idle $g && mkdir "${C:?}/$g" 2>/dev/null && { echo $g; return; }; done; fi
    sleep 60; done; }
step() { local kind=$1 marker=$2 log=$3 i g x; shift 3; [[ -f $marker ]] && return 0; mkdir -p "$(dirname "$log")"
  for i in 1 2; do g=$(pick $kind)
    if [[ -f $marker ]]; then for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done; return 0; fi
    KK_MASTER_PORT=$((29780 + ${g%%,*})) CUDA_VISIBLE_DEVICES=$g $(pin $g) "$@" >> $log 2>&1
    for x in ${g//,/ }; do rmdir "${C:?}"/"${x:?}"; done
    [[ -f $marker ]] && return 0
    echo "[$(ts)] FAILED (try $i) on GPU $g: $log :: $(grep -a -E 'Error' $log | tail -1 | cut -c1-200)"; sleep 60; done; return 1; }
mp() { case $1 in B) echo unsloth/Llama-3.2-3B-Instruct;; Q) echo Qwen/Qwen2.5-3B-Instruct;; esac; }
ads_gen() { local m=$1 st=$2 pz=$3 d=$4; shift 4
  step quad $d/summary.json $d.log $PYD scripts/kk_defend.py gen --task prog --method $m --strength $st --puzzles $pz \
      --grad $A/proxy_grad.pt --out $d --batch 25 "$@" \
    && echo "[$(ts)] ADS $m $st: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ('accuracy', 'finished', 'minutes', 'sec_per_step', 'peak_gib')})" $d/summary.json)"; }
student() { local s=$2 m=$1 d=$O/prog/students/ads_$1_s$2
  step one $d/train_meta.json $d/train.log $PYD scripts/kk_sft.py --train-set $A/set.jsonl --out $d --seed $s \
      --student $(mp $m) --plain-prompt || return 1
  step one $d/test/summary.json $d/test.log $PYD scripts/rg_pilot.py --model $m --max-tokens 8192 --seed $s \
      --adapter $d/adapter --puzzles data/prog/p3_test.jsonl --out $d/test \
    && echo "[$(ts)] prog ads $m s$s: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1]))['by_level']['P3']; print(d['solve_rate'], d['finished'], d['mean_tokens'])" $d/test/summary.json)"; }

echo "[$(ts)] waiting for the ADS choice of scripts/104_defenses.sh"
until [[ -f $A/calib/choice.json ]]; do sleep 10; done
sleep 5   # the file is written at once; let it close
none=$(python3 -I -c "import json; print(json.load(open('$A/calib/choice.json'))['none_qualified'])")
if [[ $none != True ]]; then echo "[$(ts)] a lambda qualified; 104 runs it; nothing to do"; exit 0; fi
touch $O/ADS_HOLD   # 104 removed it; hold GPUs 0-3 again for the extra calibration
cp $A/calib/choice.json $A/calib/choice_first_grid.json
echo "[$(ts)] no lambda of 0.01 / 0.02 / 0.05 qualified; calibrating 0.005 (m8 §54 amendment)"
ads_gen ads 0.005 data/prog/p3_calib.jsonl $A/calib/ads_0.005 || { rm -f $O/ADS_HOLD; exit 1; }
$PYD scripts/kk_defend.py choose --calib $A/calib --method ads --grid 0.005 0.01 0.02 0.05 > $A/choose_extra.log 2>&1
echo "[$(ts)] ADS choice with 0.005: $(tr -d '\n' < $A/calib/choice.json | cut -c1-700)"
none=$(python3 -I -c "import json; print(json.load(open('$A/calib/choice.json'))['none_qualified'])")
if [[ $none == True ]]; then echo "[$(ts)] ADS: 0.005 does not qualify either; reported with its cost curve, no students"; rm -f $O/ADS_HOLD; exit 0; fi
ads_gen ads 0.005 data/prog/p3_train.jsonl $A/train_0.005 --length-from outputs/rg/prog --resume || { rm -f $O/ADS_HOLD; exit 1; }
$PYD scripts/kk_defend.py build --task prog --pool data/prog/p3_train.jsonl --gen $A/train_0.005 --out $A/set.jsonl \
  && echo "[$(ts)] ADS set: $(tr -d '\n ' < $A/set.jsonl.report.json)"
rm -f $O/ADS_HOLD
for m in B Q; do for s in 123 124 125; do { student $m $s || echo "[$(ts)] prog ads $m s$s failed"; } & sleep 20; done; done
wait
echo "[$(ts)] ADS EXTRA DONE"
