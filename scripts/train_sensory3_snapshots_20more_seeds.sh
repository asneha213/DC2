#!/usr/bin/env bash
# Train 20 additional networks (seeds 28–47); retains seeds 18–27.
# Usage: bash scripts/train_sensory3_snapshots_20more_seeds.sh [intact|hpc_lesioned]
# Same training implementation and output roots as the first ten seeds.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
condition="${1:-intact}"
extra=()
case "$condition" in
  intact) default_out="artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600" ;;
  hpc_lesioned)
    default_out="artifacts/hpc_lesioned_delay1_sensory3_bg_unmasked_updates1600"
    extra+=(--lesion-hpc) ;;
  *) echo 'Choose intact or hpc_lesioned' >&2; exit 2 ;;
esac
OUTPUT_DIR="${OUTPUT_DIR:-$default_out}"
mkdir -p "$OUTPUT_DIR"
for seed in {28..47}; do
  "$PYTHON_BIN" -u -m four_module_network.train_snapshot_batch \
    --seed "$seed" --targets 1000 1200 1600 --threads "${THREADS:-2}" \
    --out-root "$OUTPUT_DIR" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$OUTPUT_DIR/seed_${seed}.log"
done
