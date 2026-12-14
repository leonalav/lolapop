#!/usr/bin/env bash
# Round 3: same recipe as round 2, but 70% of open-class training values (names, places,
# foods, toys) are freshly invented words, so memorizing a value pool cannot work and
# the model has to copy from the conversation. Scored on the round-2 test questions
# (data/qa_recall/probes.jsonl: real names/places never seen in training) for a direct comparison.
# Prereq: python -m src.data.recall --output-dir data/qa_recall_open --probe-out data/qa_recall_open/probes_unused.jsonl --invent 0.7
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/qa3}
STEPS=${STEPS:-1500}
mkdir -p "$OUT"

arm() {
  local name=$1 init=$2; shift 2
  if [[ -f "$OUT/$name/checkpoint_final.pt" ]]; then echo "[$name] done, skipping"; return; fi
  echo "[$name] start $(date -u +%T)"
  python -m src.training.finetune_qa --init "$init" --qa-dir data/qa_tinychat data/qa_recall_open \
    --out "$OUT/$name" --max-steps "$STEPS" --story-mix 0.25 "$@" 2>&1 | grep -v -i warn > "$OUT/$name.log"
  echo "[$name] end $(date -u +%T): $(tail -1 "$OUT/$name.log")"
}

arm open_gla    runs/ab/gla/best.pt
arm open_gla_fp runs/ab/gla_fp/best.pt
arm open_legacy runs/ab/legacy/best.pt

python scripts/qa_eval.py --out "$OUT/eval.json" --recall-probes data/qa_recall/probes.jsonl \
  --run "r2_recall_gla=runs/qa2/recall_gla/checkpoint_final.pt" \
  --run "open_gla=$OUT/open_gla/checkpoint_final.pt" \
  --run "open_gla_fp=$OUT/open_gla_fp/checkpoint_final.pt" \
  --run "open_legacy=$OUT/open_legacy/checkpoint_final.pt" 2>&1 | grep -v -i warn
