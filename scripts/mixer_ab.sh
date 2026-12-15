#!/usr/bin/env bash
# Mixer comparison from a fresh SmolLM2-135M conversion with the 84M layer map
# (prelude 0-5, core 20-21, coda 24-29):
#   A_attn_all           every block keeps the donor's softmax attention
#   B_attn_prelude_coda  softmax prelude and coda, gated delta-rule core
#   C_delta_all          every block gated delta rule (the current design)
# Each: convert + calibrate -> stage 1 (20M tokens, delta mixers only; skipped for A) ->
# stage 2 (40M tokens) -> CE by context position. Resumable: rerun after an interruption.
#
#   bash scripts/mixer_ab.sh >> logs/mixer_ab.console 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
MANIFEST=data/fineweb_edu_1p2b/manifest.json
VARIANTS=${VARIANTS:-"B_attn_prelude_coda A_attn_all C_delta_all"}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/checkpoints/.cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/checkpoints/.cache/triton}
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/mixer_ab.log; }
mkdir -p logs

for v in $VARIANTS; do
  dir=checkpoints/mixer_ab/$v
  cfg=configs/mixer_ab/$v.yaml
  case $v in
    A_attn_all) attention="prelude core coda" ;;
    B_attn_prelude_coda) attention="prelude coda" ;;
    C_delta_all) attention="" ;;
    *) echo "unknown variant $v" >&2; exit 1 ;;
  esac
  if [ ! -f "$dir/init.pt" ]; then
    log "$v: convert (attention: ${attention:-none})"
    python scripts/convert_smollm2.py --core 20 21 --prelude 0 1 2 3 4 5 --coda-count 6 \
      --attention $attention --manifest "$MANIFEST" --output "$dir/init.pt" --report "$dir/conversion.json"
  fi
  if [ "$v" = A_attn_all ]; then
    stage2_init="$dir/init.pt"            # no delta-rule mixers: nothing for stage 1 to transfer
  else
    log "$v: stage 1"
    python -m src.training.distill --config "$cfg" --stage 1 --init "$dir/init.pt"
    stage2_init="$dir/stage1/final.pt"
  fi
  log "$v: stage 2"
  python -m src.training.distill --config "$cfg" --stage 2 --init "$stage2_init"
  log "$v: CE by position"
  python scripts/position_ce.py --iters 1 3 8 --output "$dir/position_ce.json" "$dir/stage2/final.pt"
  log "$v: done"
done
log "all variants done"
