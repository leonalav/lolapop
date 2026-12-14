#!/usr/bin/env bash
# The whole Lolapop-EQ L40S session (plan §4), resumable: each step is skipped when its
# output already exists, and the three training stages resume from their latest checkpoint.
#
#   bash scripts/run_l40s.sh                       # CONFIG=configs/l40s_6h.yaml by default
#
# Order: preflight convert (12,13) -> G1/G2 parity -> throughput probe (sets budgets)
#        -> WP5 core sweep -> final convert -> stage 1 -> stage 2 -> stage 3 -> audit (G4-G9).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Compile/autotune caches on the persistent volume: restarts skip recompilation.
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/checkpoints/.cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/checkpoints/.cache/triton}
MAX_RESTARTS=${MAX_RESTARTS:-5}          # automatic resumes per stage after a crash
PREEMPTED=75                             # trainer exit code after saving on SIGTERM/SIGINT
CONFIG=${CONFIG:-configs/l40s_6h.yaml}
EFFECTIVE=${EFFECTIVE:-configs/l40s_6h.effective.yaml}
REPORTS=reports/eq
mkdir -p "$REPORTS" logs checkpoints
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a logs/run_l40s.log; }
cfg() { python - "$1" "$2" <<'PY'
import sys, yaml
value = yaml.safe_load(open(sys.argv[1]))
for key in sys.argv[2].split('.'):
    value = value[key]
print(value)
PY
}
set_cfg() { python - "$@" <<'PY'
import sys, yaml
path, assignments = sys.argv[1], sys.argv[2:]
config = yaml.safe_load(open(path))
for item in assignments:
    key, raw = item.split('=', 1)
    node, parts = config, key.split('.')
    for part in parts[:-1]:
        node = node.setdefault(int(part) if part.isdigit() else part, {})
    node[parts[-1]] = yaml.safe_load(raw)
yaml.safe_dump(config, open(path, 'w'), sort_keys=False)
PY
}

MANIFEST=$(cfg "$CONFIG" data.manifest)
if python - "$CONFIG" <<'PY'
import sys, yaml
hub = yaml.safe_load(open(sys.argv[1])).get('hub') or {}
sys.exit(0 if hub.get('repo_id') and hub.get('enabled', True) else 1)
PY
then
  log "hub: checking Hugging Face access ($(cfg "$CONFIG" hub.repo_id))"
  python -m src.training.hub --config "$CONFIG" --check \
    || { log "hub: no access. Export HF_TOKEN (write scope) in this shell, or set hub.enabled: false"; exit 1; }
fi
if [ ! -f "$MANIFEST" ]; then
  log "data: preparing 1.2B FineWeb-Edu tokens (CPU; normally done before the session)"
  python -m src.data.dataset --source fineweb_edu --tokens 1.2B --output-dir "$(dirname "$MANIFEST")"
fi

# --- WP8 preflight -------------------------------------------------------------------
if [ ! -f checkpoints/preflight_init.pt ]; then
  log "preflight: converting SmolLM2-135M with core (12,13)"
  python scripts/convert_smollm2.py --core 12 13 --manifest "$MANIFEST" \
    --output checkpoints/preflight_init.pt --report "$REPORTS/preflight_conversion.json"
fi
if [ ! -f "$REPORTS/parity.json" ] || ! grep -q '"status": "measured"' "$REPORTS/parity.json"; then
  log "G1/G2: FLA vs reference scan, bf16 vs fp32"
  python scripts/parity_fla_delta.py --checkpoint checkpoints/preflight_init.pt --manifest "$MANIFEST" \
    --output "$REPORTS/parity.json" || { log "G1 FAILED: stop and fix the adapter (no Python scan on GPU)"; exit 1; }
fi
if [ ! -f "$EFFECTIVE" ]; then
  log "throughput probe: measuring tokens/s and setting stage budgets"
  python scripts/throughput_probe.py --config "$CONFIG" --init checkpoints/preflight_init.pt \
    --output "$REPORTS/throughput.json" --write-config "$EFFECTIVE"
  if python -c "import json,sys; sys.exit(0 if json.load(open('$REPORTS/parity.json'))['G2']['passed'] else 1)"; then
    log "G2 passed on the converted init: bf16 autocast"
  else
    # An untrained init (CE ~19) amplifies bf16 rounding through the iterated solve; the gate is
    # re-measured on the trained stage-2 model below and reported in the audit (not waived).
    log "G2 failed on the untrained init: training in bf16; G2 is re-measured on the stage-2 model"
    set_cfg "$EFFECTIVE" "provenance.g2_preflight='failed on the untrained init; re-measured on the stage-2 model'"
  fi
fi

# --- WP5 sweep + final conversion --------------------------------------------------------
if [ ! -f "$REPORTS/layer_sweep.json" ] || ! grep -q '"chosen"' "$REPORTS/layer_sweep.json"; then
  log "WP5: core-layer sweep"
  python scripts/layer_sweep.py --config "$EFFECTIVE" --output "$REPORTS/layer_sweep.json"
fi
CORE=$(python -c "import json; print(*json.load(open('$REPORTS/layer_sweep.json'))['chosen'])")
INIT=$(cfg "$EFFECTIVE" model.init)
if [ ! -f "$INIT" ]; then
  log "convert: core ($CORE)"
  python scripts/convert_smollm2.py --core $CORE --manifest "$MANIFEST" --output "$INIT" \
    --report "$REPORTS/conversion.json"
fi
set_cfg "$EFFECTIVE" "model.core=[${CORE// /, }]"

# --- training ------------------------------------------------------------------------
for STAGE in 1 2 3; do
  ATTEMPT=0
  while true; do
    log "stage $STAGE (attempt $((ATTEMPT + 1)))"
    set +e
    python -m src.training.distill --config "$EFFECTIVE" --stage "$STAGE" --resume auto \
      2>&1 | tee -a "logs/stage$STAGE.out"
    STATUS=${PIPESTATUS[0]}
    set -e
    if [ "$STATUS" -eq 0 ]; then
      if [ "$STAGE" -eq 2 ] && [ ! -f "$REPORTS/parity_trained.json" ]; then
        log "G2 on the trained stage-2 model"
        python scripts/parity_fla_delta.py --checkpoint "$(cfg "$EFFECTIVE" run.output_dir)/stage2/final.pt" \
          --manifest "$MANIFEST" --output "$REPORTS/parity_trained.json" || log "parity on the stage-2 model: G1 failed"
      fi
      break
    fi
    if [ "$STATUS" -eq "$PREEMPTED" ]; then
      log "stage $STAGE preempted: state saved. Rerun this script to continue."; exit "$PREEMPTED"
    fi
    ATTEMPT=$((ATTEMPT + 1))
    if [ "$ATTEMPT" -gt "$MAX_RESTARTS" ]; then
      log "stage $STAGE failed $ATTEMPT times (last exit $STATUS); giving up"; exit "$STATUS"
    fi
    log "stage $STAGE exited $STATUS; resuming from the newest valid checkpoint in 30 s"
    sleep 30
  done
done

# --- audit ---------------------------------------------------------------------------
log "audit: G4-G9"
set +e
python scripts/audit_eq.py --config "$EFFECTIVE" --output "$REPORTS/audit.json"
STATUS=$?
set -e
log "audit exit status $STATUS (1 = at least one measured gate failed; see $REPORTS/audit.json)"
if python -m src.training.hub --config "$EFFECTIVE" --folder "$REPORTS" --to reports/eq; then
  python -m src.training.hub --config "$EFFECTIVE" --folder checkpoints/export/lolapop-eq-smol --to export \
    || log "hub: export upload failed (local copy in checkpoints/export/)"
fi
exit $STATUS
