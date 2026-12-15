#!/usr/bin/env bash
# Continue a finished stage to an absolute token budget, with the same environment, restarts and
# preemption handling as run_l40s.sh.
#
#   STAGE=2 TOKENS=945128448 bash scripts/extend_stage.sh
#   STAGE=2 TOKENS=400M CONFIG=configs/l40s_6h.math30.yaml \
#     INIT=checkpoints/l40s_6h/stage2/final.pt bash scripts/extend_stage.sh     # new data (math mix)
#
# TOKENS is the new total for the stage, not the increment: unlike `--extend N`, which adds N to
# wherever the pointer is, a crash-restart then resumes the same extension instead of lengthening it.
# INIT starts the stage from another run's checkpoint (weights only; with data.start_fresh the data
# cursor restarts on the config's manifest). Restarts resume the new run's own checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/checkpoints/.cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/checkpoints/.cache/triton}
STAGE=${STAGE:?set STAGE}
TOKENS=${TOKENS:?set TOKENS (new absolute budget)}
CONFIG=${CONFIG:-configs/l40s_6h.effective.yaml}
MAX_RESTARTS=${MAX_RESTARTS:-5}
PREEMPTED=75
mkdir -p logs
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/run_l40s.log; }

python -m src.training.hub --config "$CONFIG" --check \
  || { log "hub: no access. Log in with 'hf auth login' or set LOLAPOP_NO_HUB=1"; exit 1; }
ATTEMPT=0
while true; do
  log "stage $STAGE extension to $TOKENS tokens (attempt $((ATTEMPT + 1)))"
  set +e
  python -m src.training.distill --config "$CONFIG" --stage "$STAGE" --tokens "$TOKENS" --resume auto \
    ${INIT:+--init "$INIT"} 2>&1 | tee -a "logs/stage$STAGE.out"
  STATUS=${PIPESTATUS[0]}
  set -e
  if [ "$STATUS" -eq 0 ]; then log "stage $STAGE extension finished"; exit 0; fi
  if [ "$STATUS" -eq "$PREEMPTED" ]; then log "stage $STAGE extension preempted: state saved. Rerun to continue."; exit "$PREEMPTED"; fi
  ATTEMPT=$((ATTEMPT + 1))
  if [ "$ATTEMPT" -gt "$MAX_RESTARTS" ]; then log "stage $STAGE extension failed $ATTEMPT times (last exit $STATUS); giving up"; exit "$STATUS"; fi
  log "stage $STAGE extension exited $STATUS; resuming from the newest valid checkpoint in 30 s"
  sleep 30
done
