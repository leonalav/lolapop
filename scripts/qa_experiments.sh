#!/usr/bin/env bash
# Round 1 of Q&A fine-tuning experiments. All arms start from the same pretrained
# checkpoint (spikes on, decoupled-gate GLA) and see identical data order.
#   masked      : loss on assistant replies + EOS only (standard SFT)
#   full        : loss on every token, user turns included
#   mix25       : masked + 25% TinyStories rows (rehearsal against forgetting)
#   masked_long : masked, 2x steps (~2.3 epochs) to find where held-out answer CE turns up
# (--story-mix now defaults to 0.25, so the no-rehearsal arms pass --story-mix 0.)
# Usage: INIT=runs/ab/gla/best.pt OUT=runs/qa bash scripts/qa_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
INIT=${INIT:-runs/ab/gla/best.pt}
OUT=${OUT:-runs/qa}
QA=${QA:-data/qa_tinychat}
STEPS=${STEPS:-1000}
mkdir -p "$OUT"

arm() {
  local name=$1; shift
  if [[ -f "$OUT/$name/checkpoint_final.pt" ]]; then echo "[$name] done, skipping"; return; fi
  echo "[$name] start $(date -u +%T)"
  python -m src.training.finetune_qa --init "$INIT" --qa-dir "$QA" --out "$OUT/$name" "$@" 2>&1 \
    | grep -v -i warn > "$OUT/$name.log"
  echo "[$name] end $(date -u +%T): $(tail -1 "$OUT/$name.log")"
}

arm masked      --max-steps "$STEPS" --story-mix 0
arm full        --max-steps "$STEPS" --story-mix 0 --loss-on all
arm mix25       --max-steps "$STEPS" --story-mix 0.25
arm masked_long --max-steps $((STEPS * 2)) --story-mix 0

python scripts/qa_eval.py --out "$OUT/eval.json" \
  --run "base=$INIT" \
  --run "masked=$OUT/masked/best.pt" --run "full=$OUT/full/best.pt" \
  --run "mix25=$OUT/mix25/best.pt" --run "masked_long=$OUT/masked_long/best.pt" 2>&1 | grep -v -i warn
