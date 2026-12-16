#!/usr/bin/env bash
# Distil the converted-layer variants one after another on the same data. Resumable: rerun after an
# interruption; finished variants are skipped and an unfinished one continues from latest.pt.
#   bash scripts/compare_hybrids.sh [variant ...]
set -uo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/l4_qwen35.yaml}
OUT=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['run']['output_dir'])")
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs
[ $# -gt 0 ] || set -- all_noloop all_loop keep2_loop
status=0
for variant in "$@"; do
  if [ -f "$OUT/$variant/final.pt" ]; then echo "$variant: already finished"; continue; fi
  echo "[$(date -u +%FT%TZ)] $variant: start"
  python -m src.training.hybrid distill --config "$CONFIG" --variant "$variant" >> "logs/$variant.out" 2>&1 \
    || { echo "$variant: FAILED (see logs/$variant.out)"; status=1; }
  echo "[$(date -u +%FT%TZ)] $variant: end"
done
exit $status
