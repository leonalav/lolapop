#!/usr/bin/env bash
# Seed repeats of the round-2 recipe (TinyChat + closed-pool recall + 25% stories, 1,500 steps).
# The seed changes only the fine-tuning shuffle order; the pretrained starting checkpoint is the same.
# Seed 42 results are in runs/qa2/eval.json.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/qa2_seeds}
STEPS=${STEPS:-1500}
SEEDS=${SEEDS:-"43 44"}
mkdir -p "$OUT"
runs=()
for seed in $SEEDS; do
  for spec in recall_gla=runs/ab/gla/best.pt recall_gla_fp=runs/ab/gla_fp/best.pt; do
    name=${spec%%=*}_s$seed; init=${spec#*=}
    runs+=(--run "$name=$OUT/$name/checkpoint_final.pt")
    if [[ -f "$OUT/$name/checkpoint_final.pt" ]]; then echo "[$name] done, skipping"; continue; fi
    echo "[$name] start $(date -u +%T)"
    python -m src.training.finetune_qa --init "$init" --qa-dir data/qa_tinychat data/qa_recall \
      --out "$OUT/$name" --max-steps "$STEPS" --story-mix 0.25 --seed "$seed" 2>&1 | grep -v -i warn > "$OUT/$name.log"
    echo "[$name] end $(date -u +%T): $(tail -1 "$OUT/$name.log")"
  done
done
python scripts/qa_eval.py --out "$OUT/eval.json" "${runs[@]}" 2>&1 | grep -v -i warn
