#!/usr/bin/env bash
# m8 §54: restart scripts/104_defenses.sh once the two manual programs runs (PIDs given) have written their outputs;
# if one ends without its output, restart anyway (the launcher then reruns that job with the fixed engine settings).
#   setsid nohup scripts/104_resume_after_manual.sh <pid> <pid> >> logs/defenses.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/.."
O=outputs/defense/prog
while kill -0 "$1" 2>/dev/null || kill -0 "$2" 2>/dev/null; do sleep 30; done
sleep 60   # the runs' wrappers release their GPU claims
echo "[$(date '+%F %T')] manual runs ended: summary $([[ -f $O/summary/part1.jsonl.summary.json ]] && echo done || echo MISSING), rewrite $([[ -f $O/rewrite/part1.jsonl.summary.json ]] && echo done || echo MISSING); restarting the launcher"
exec scripts/104_defenses.sh
