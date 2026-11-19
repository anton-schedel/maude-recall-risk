#!/bin/bash
# Server launcher for the judge run (chair server social-medium-1, 2026-09-23). Rules agreed with the server owner:
# everything under $HOME, no sudo, "CPU only" reservation, low priority. This wrapper adds what an unattended
# multi-week run needs:
#   - nice 19                       CPU politeness (the client is I/O-bound anyway)
#   - memory cap                    systemd user scope with MemoryMax (a bug can never take memory from others);
#                                   if the user bus is unavailable the run still starts, the smoke test's measured
#                                   peak RSS (see README) is the fallback evidence
#   - auto-resume                   08 exits 75 when Morpheus pauses (usage limit / repeated failures) and non-zero on a
#                                   crash; results are appended per call, so we wait and restart, nothing is lost
#   - one log per set               data/linking/candidates/judge_<set>_server.log
# Usage (inside tmux or with nohup):
#   SET=core_t1t3 WORKERS=24 BATCH=4 MEM=16G bash scripts/linking/run_core_server.sh
#   SMOKE=400 bash scripts/linking/run_core_server.sh        # judge 400 pairs once, print peak memory, exit
set -u
cd "$HOME/thesis" || exit 1
SET=${SET:-core_t1t3}
MODELS=${MODELS:-cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4,google/gemma-4-31B-it}
WORKERS=${WORKERS:-24}
BATCH=${BATCH:-4}
MEM=${MEM:-16G}
FORMAT=${FORMAT:-compact}
# LOGTAG: set when running ONE model per process (split 2026-10-10: the Gemma backend slowed to 20-40 s per call and
# held Qwen back in the lockstep run; each model now runs in its own tmux session and resumes from its own result file)
LOG=data/linking/candidates/judge_${SET}_server${LOGTAG:+_$LOGTAG}.log
PY=.venv/bin/python

CAP=()
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax="$MEM" -- true 2>/dev/null; then
  CAP=(systemd-run --user --scope -q -p MemoryMax="$MEM" --)
  echo "memory cap: systemd user scope MemoryMax=$MEM" | tee -a "$LOG"
else
  echo "memory cap: systemd user scope NOT available, running uncapped (peak RSS measured by the smoke test)" | tee -a "$LOG"
fi

JUDGE=("$PY" scripts/linking/08_llm_judge.py --set "$SET" --provider morpheus --model "$MODELS" --output-format "$FORMAT" --workers "$WORKERS" --batch "$BATCH")

if [ -n "${SMOKE:-}" ]; then
  echo "=== smoke test: $SMOKE pairs, $WORKERS x $BATCH, $(date)" | tee -a "$LOG"
  "${CAP[@]}" /usr/bin/time -v nice -n 19 "${JUDGE[@]}" --limit "$SMOKE" 2>&1 | tee -a "$LOG" | grep -E "prompt hash|dedup|judging|DONE|PAUSED|Maximum resident|Elapsed|Exit status"
  exit 0
fi

attempt=0
while true; do
  attempt=$((attempt + 1))
  echo "=== start attempt $attempt $(date) ($WORKERS x $BATCH, $FORMAT)" >> "$LOG"
  "${CAP[@]}" nice -n 19 "${JUDGE[@]}" >> "$LOG" 2>&1
  rc=$?
  echo "=== exit $rc $(date)" >> "$LOG"
  if [ "$rc" -eq 0 ]; then
    echo "=== DONE $(date)" >> "$LOG"
    break
  fi
  # 75 = Morpheus paused us; anything else = crash. Either way: wait 10 minutes, resume from the result files.
  sleep 600
done
