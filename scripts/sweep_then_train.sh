#!/usr/bin/env bash
# Next-session entry point: LR + distillation sweep from the newest grow84m checkpoint, then continue
# stage 2 with the winning settings from that same checkpoint. Both steps are resumable: rerun after
# an interruption and finished variants / checkpoints are reused.
#
#   bash scripts/sweep_then_train.sh >> logs/run_l40s.console 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
SPEC=${SPEC:-configs/sweep_grow84m.yaml}
SWEEP_DIR=$(python -c "import yaml; print(yaml.safe_load(open('$SPEC'))['output_dir'])")
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/run_l40s.log; }
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/checkpoints/.cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/checkpoints/.cache/triton}

log "sweep: $SPEC -> $SWEEP_DIR"
python -m src.training.sweep --spec "$SPEC" || { log "sweep: FAILED (see $SWEEP_DIR/summary.md)"; exit 1; }
log "sweep: done; $(python -c "import yaml; print(yaml.safe_load(open('$SWEEP_DIR/best.yaml'))['provenance']['sweep'])")"
TOKENS=${TOKENS:-$(python -c "import yaml; print(yaml.safe_load(open('$SWEEP_DIR/best.yaml'))['stages'][2]['tokens'])")}
STAGE=2 TOKENS="$TOKENS" CONFIG="$SWEEP_DIR/best.yaml" INIT="$SWEEP_DIR/init.pt" exec bash scripts/extend_stage.sh
