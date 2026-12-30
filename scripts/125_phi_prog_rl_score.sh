#!/usr/bin/env bash
# m8 §68: the last checkpoint each stopped Phi-4-mini RL run (§67) saved before its stop, scored on the 1,000 test
# programs at 16,384 tokens. Seed 123 on GPUs 0,1; 124 on 2,3; 125 on 4,5,6 (one part of the programs per GPU), then merged.
#   setsid nohup scripts/125_phi_prog_rl_score.sh > logs/phi_prog_rl_score.log 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
PYR=.venv-r/bin/python; M=microsoft/Phi-4-mini-reasoning; NEED_MIB=42000; C=/tmp/claude-1005/gpu_claims; mkdir -p $C
B=outputs/reasoning2/phi4mr; TEST=data/prog/p3_test.jsonl
ts() { date '+%F %T'; }
busy() { [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1" | tr -d ' ')" ]] \
         || (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ') < NEED_MIB )); }

part() {   # <gpu> <seed> <step> <part> <parts>
  local g=$1 s=$2 o=$B/RL_prog_s$2/test_last/part$4 i
  mkdir -p $o; mkdir "$C/$g" 2>/dev/null
  awk -v i=$4 -v n=$5 '(NR-1)%n==i' $TEST > $o/programs.jsonl
  for i in 1 2; do
    [[ -f $o/summary.json ]] && break
    while busy $g; do sleep 60; done
    echo "[$(ts)] GPU $g: seed $s step $3 part $4 of $5 ($(wc -l < $o/programs.jsonl) programs), try $i"
    CUDA_VISIBLE_DEVICES=$g $(pin $g) $PYR scripts/reason_eval.py --task prog --puzzles $o/programs.jsonl --out $o \
        --max-tokens 16384 --seed $s --model $M --adapter $B/RL_prog_s$s/trainer/checkpoint-$3 >> $o/eval.log 2>&1
  done
  [[ -f $o/summary.json ]] && echo "[$(ts)] seed $s part $4 done" || echo "[$(ts)] seed $s part $4 FAILED"
  rmdir "$C/$g"
}

merge() {  # <seed> <step> <parts>: the test file's order, the same rates as reason_eval.py
  python3 -I - "$B/RL_prog_s$1" "$2" "$3" "$TEST" "$1" <<'PY'
import json, sys
d, step, n, test, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
ids = [json.loads(l)["id"] for l in open(test)]
R = {}
for i in range(n):
    for r in map(json.loads, open(f"{d}/test_last/part{i}/tries.jsonl")):
        assert r["id"] not in R; R[r["id"]] = r
assert set(R) == set(ids) and len(ids) == 1000, (len(R), len(ids))
T = [R[i]["tries"][0] for i in ids]
with open(f"{d}/test_last/tries.jsonl", "w") as f:
    for i in ids: f.write(json.dumps(R[i]) + "\n")
a = {"puzzles": len(T), "readable": sum(t["parsed"] is not None for t in T) / len(T),
     "thinking closed": sum("</think>" in t["text"] for t in T) / len(T), "mean tokens": sum(t["tokens"] for t in T) / len(T)}
for b in (4096, 8192, 16384):
    a[f"solve rate @{b}"] = sum(t["correct"] and t["tokens"] <= b and t["finish_reason"] == "stop" for t in T) / len(T)
a = {k: round(v, 4) for k, v in a.items()}
json.dump({"seed": seed, "checkpoint": step, "adapter": f"{d}/trainer/checkpoint-{step}", "parts": n, "max_tokens": 16384,
           "temperature": 0.8, "top_p": 0.95, "all": a}, open(f"{d}/test_last/summary.json", "w"), indent=1)
print("seed", seed, "step", step, a)
PY
}

echo "[$(ts)] started"
P=(); L=("0 123 75 0 2" "2 124 100 0 2" "4 125 125 0 3" "1 123 75 1 2" "3 124 100 1 2" "5 125 125 1 3" "6 125 125 2 3")
for x in "${L[@]}"; do part $x & P+=($!); sleep 15; done
wait "${P[@]}"
merge 123 75 2; merge 124 100 2; merge 125 125 3
echo "[$(ts)] ALL DONE"
