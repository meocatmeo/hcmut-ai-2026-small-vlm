#!/usr/bin/env bash
# usage: remote_launch.sh <run_id> <script> : detached, time-capped run (RUN_TIMEOUT seconds, default 12000) with STATUS/EXIT_CODE/PID files
set -euo pipefail
RID="$1"; SCRIPT="$2"; D="runs/${RID}"
mkdir -p "$D"
FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
[[ "${FREE}" -ge 15 ]] || { echo "only ${FREE}GB free"; exit 1; }
echo RUNNING > "$D/STATUS"; rm -f "$D/EXIT_CODE"
nohup bash -c "timeout ${RUN_TIMEOUT:-12000} bash '${SCRIPT}'; RC=\$?; echo \$RC > '$D/EXIT_CODE'; [[ \$RC -eq 0 ]] && echo DONE > '$D/STATUS' || echo FAILED > '$D/STATUS'" \
  > "$D/train.log" 2>&1 < /dev/null &
echo $! > "$D/PID"; echo "launched ${RID} pid $(cat "$D/PID")"
