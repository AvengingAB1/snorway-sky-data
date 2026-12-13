#!/usr/bin/env bash
# budget_run.sh WHAT KEEP_S MAX_S CMD [ARG...]
#
# Runs CMD under the job's time budget so a slow or stuck network read can never run the job
# into its timeout-minutes (that cancels the WHOLE job, and the new cloud grid is never deployed:
# 9-10 Dec and 13 Dec 2026, a THREDDS read hung for 25 min).
#   budget = min(MAX_S, JOB_END - KEEP_S - now)
# JOB_END is set by the workflow's first step; KEEP_S = seconds kept free for the steps after CMD.
# A cut sends SIGABRT (with PYTHONFAULTHANDLER=1 Python prints where it was stuck), SIGKILL 20 s later.
# Exit: CMD's own status, or 124 = cut by the budget / not started because no time was left.
set -u
what=$1 keep=$2 max=$3
shift 3
if [ -z "${JOB_END:-}" ]; then
  echo "::warning::$what: JOB_END not set - running without a time budget"
  exec "$@"
fi
left=$(( JOB_END - keep - $(date +%s) ))
budget=$(( left < max ? left : max ))
if [ "$left" -lt 30 ]; then
  echo "::warning::$what skipped: no time left in the job budget (${left}s)"
  exit 124
fi
echo "$what: time budget ${budget}s"
ulimit -c 0                                # no core file from the SIGABRT
t0=$(date +%s)
timeout -s ABRT -k 20 "$budget" "$@"
rc=$?
# 124 = timed out; 137 = still alive after SIGABRT and killed - only a cut if the budget was used up
# (an out-of-memory SIGKILL before that is a plain failure).
if [ $rc -eq 124 ] || { [ $rc -eq 137 ] && [ $(( $(date +%s) - t0 )) -ge "$budget" ]; }; then
  echo "::warning::$what cut after ${budget}s (job time budget)"
  rc=124
fi
exit $rc
