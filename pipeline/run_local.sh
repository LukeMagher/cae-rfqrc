#!/usr/bin/env bash
# Run one stage of an experiment to completion on this machine, restarting after crashes
# (finished tasks and finished stages of a task are never recomputed).
#
#   pipeline/run_local.sh pipeline/configs/paper.yaml A [extra `python -m pipeline run` options]
#
# Two workers can share one experiment directory (tasks are claimed with lock files), e.g. one
# process training on the GPU while the other evaluates on the CPU:
#   pipeline/run_local.sh pipeline/configs/paper.yaml A --shard 0/2 --workers 6 &
#   pipeline/run_local.sh pipeline/configs/paper.yaml A --shard 1/2 --workers 6 &
#
# The run is attempted up to MAX_RESTARTS times (default 20), 30 s apart. Exit status: zero only if a run
# succeeded; otherwise the exit status of the last failed run. The status of the stage is printed in both cases.
set -u
CFG=${1:?usage: run_local.sh CONFIG [STAGE] [options]}
STAGE=${2:-A}
shift; shift || true
PY=${PYTHON:-python}
MAX=${MAX_RESTARTS:-20}
case "$MAX" in
    ''|*[!0-9]*) echo "run_local.sh: MAX_RESTARTS must be an integer (got '$MAX')" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
attempt=0
while :; do
    attempt=$((attempt + 1))
    "$PY" -m pipeline run --config "$CFG" --stage "$STAGE" "$@"
    rc=$?
    if [ "$rc" -eq 0 ]; then
        break
    fi
    if [ "$attempt" -ge "$MAX" ]; then
        echo "[run_local] run exited with status $rc (attempt $attempt of $MAX); giving up" >&2
        break
    fi
    echo "[run_local] run exited with status $rc (attempt $attempt of $MAX); restarting in 30 s"
    sleep 30
done
"$PY" -m pipeline status --config "$CFG" --stage "$STAGE" "$@"
status_rc=$?
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
exit "$status_rc"
