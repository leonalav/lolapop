#!/usr/bin/env bash
# Grow a finished stage-2 model (function-preserving, src.convert.grow) and continue stage 2 on it.
# Resumable: the grow step is skipped once its output exists, and training resumes the grown run's
# own checkpoints (locally, else from the Hub under hub.path_prefix).
#
#   bash scripts/grow_and_train.sh                     # after the math-mix run has written final.pt
#   WAIT_FOR_SOURCE=1 bash scripts/grow_and_train.sh   # wait until SOURCE exists, then go
set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE=${SOURCE:-checkpoints/l40s_6h_math30/stage2/final.pt}
CONFIG=${CONFIG:-configs/l40s_6h.grow84m.yaml}
GROWN=${GROWN:-checkpoints/l40s_6h_grow84m/init_grown.pt}
PRELUDE_ADD=${PRELUDE_ADD:-2 3 4 5}
CODA_ADD=${CODA_ADD:-24 25 26 27}
TOKENS=${TOKENS:-$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['stages'][2]['tokens'])")}
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/run_l40s.log; }
mkdir -p logs "$(dirname "$GROWN")"

if [ "${WAIT_FOR_SOURCE:-0}" = 1 ]; then
  log "grow: waiting for $SOURCE"
  until [ -f "$SOURCE" ] && ! pgrep -f "src.training.distill --config configs/l40s_6h.math30.yaml" >/dev/null; do sleep 20; done
fi
if [ ! -f "$GROWN" ]; then
  [ -f "$SOURCE" ] || { log "grow: $SOURCE is missing"; exit 1; }
  log "grow: $SOURCE + prelude [$PRELUDE_ADD] + coda [$CODA_ADD] -> $GROWN (verifying identical logits)"
  CUDA_VISIBLE_DEVICES="" python -m src.convert.grow --checkpoint "$SOURCE" --prelude-add $PRELUDE_ADD \
    --coda-add $CODA_ADD --output "$GROWN" --verify > "${GROWN%.pt}.report.json" \
    || { log "grow: FAILED (see ${GROWN%.pt}.report.json)"; exit 1; }
  log "grow: done, max |dlogit| = $(python -c "import json; print(json.load(open('${GROWN%.pt}.report.json'))['verify_max_logit_difference'])")"
fi
STAGE=2 TOKENS="$TOKENS" CONFIG="$CONFIG" INIT="$GROWN" exec bash scripts/extend_stage.sh
