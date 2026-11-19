#!/bin/zsh
# Runs the LLM judge on a set until every pair is judged, surviving usage-window pauses.
# 10_llm_judge.py exits 75 when the Claude usage window is exhausted (or the CLI fails
# repeatedly); results are on disk after every call, so we just wait and retry.
# Usage: scripts/linking/run_judge_loop.sh first_recall_t1 [batch] [workers] [sleep_min]
set -u
cd "$(dirname "$0")/../.."
SET=${1:-first_recall_t1}; BATCH=${2:-6}; WORKERS=${3:-4}; SLEEP_MIN=${4:-20}
LOG=data/linking/candidates/judge_loop_${SET}.log
while true; do
  echo "$(date '+%F %T') starting judge pass" >> "$LOG"
  .venv/bin/python scripts/linking/10_llm_judge.py --set "$SET" --batch "$BATCH" --workers "$WORKERS" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo "$(date '+%F %T') COMPLETE" >> "$LOG"; break; fi
  if [ $rc -eq 75 ]; then echo "$(date '+%F %T') paused (usage window); retry in ${SLEEP_MIN} min" >> "$LOG"; sleep $((SLEEP_MIN * 60)); continue; fi
  echo "$(date '+%F %T') judge exited with code $rc - stopping loop" >> "$LOG"; exit $rc
done
