#!/usr/bin/env bash
# Round 2: teach multi-turn recall, and A/B the pretrained attention variants on it.
# Every arm: TinyChat + synthetic recall conversations + 25% TinyStories rehearsal, answer-only loss,
# identical data order and schedule. Only the starting checkpoint differs:
#   recall_gla     : decoupled-gate GLA, IF spikes on   (the chosen production model)
#   recall_legacy  : original key-tied gate, spikes on  (does the attention fix help recall?)
#   recall_gla_fp  : decoupled-gate GLA, spikes off     (what do spikes cost on recall?)
# Control: round-1 mix25 (same recipe without recall data) is re-evaluated alongside.
# Prereqs: data/qa_tinychat, data/qa_everyday, data/qa_recall (python -m src.data.recall ...).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/qa2}
STEPS=${STEPS:-1500}
mkdir -p "$OUT"

arm() {
  local name=$1 init=$2; shift 2
  if [[ -f "$OUT/$name/checkpoint_final.pt" ]]; then echo "[$name] done, skipping"; return; fi
  echo "[$name] start $(date -u +%T)"
  python -m src.training.finetune_qa --init "$init" --qa-dir data/qa_tinychat data/qa_recall \
    --out "$OUT/$name" --max-steps "$STEPS" --story-mix 0.25 "$@" 2>&1 | grep -v -i warn > "$OUT/$name.log"
  echo "[$name] end $(date -u +%T): $(tail -1 "$OUT/$name.log")"
}

arm recall_gla    runs/ab/gla/best.pt
arm recall_legacy runs/ab/legacy/best.pt
arm recall_gla_fp runs/ab/gla_fp/best.pt

python scripts/qa_eval.py --out "$OUT/eval.json" \
  --run "r1_mix25=runs/qa/mix25/best.pt" \
  --run "recall_gla=$OUT/recall_gla/checkpoint_final.pt" \
  --run "recall_legacy=$OUT/recall_legacy/checkpoint_final.pt" \
  --run "recall_gla_fp=$OUT/recall_gla_fp/checkpoint_final.pt" 2>&1 | grep -v -i warn
