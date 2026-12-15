#!/usr/bin/env bash
# Full-depth, function-preserving retrofit (configs/fulldepth/F_attn_feedback.yaml): convert,
# stage 2, CE by context position. Resumable.
#   bash scripts/fulldepth.sh >> logs/fulldepth.console 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/checkpoints/.cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/checkpoints/.cache/triton}
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/fulldepth.log; }
mkdir -p logs
dir=checkpoints/fulldepth/F_attn_feedback
if [ ! -f "$dir/init.pt" ]; then
  log "convert"
  python scripts/convert_smollm2.py --core 20 21 --prelude $(seq 0 19) --coda-count 8 \
    --attention prelude core coda --core-mode feedback --manifest data/fineweb_edu_1p2b/manifest.json \
    --output "$dir/init.pt" --report "$dir/conversion.json"
fi
log "stage 2"
python -m src.training.distill --config configs/fulldepth/F_attn_feedback.yaml --stage 2 --init "$dir/init.pt"
log "CE by position"
python scripts/position_ce.py --iters 1 3 8 --hf HuggingFaceTB/SmolLM2-135M --output "$dir/position_ce.json" \
  "$dir/init.pt" "$dir/stage2/final.pt"
log "done"
