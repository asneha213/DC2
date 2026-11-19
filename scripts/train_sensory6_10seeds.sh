#!/usr/bin/env bash
# Fresh training: 1200 updates per seed, original smooth slow-crossing reward; no delivery speed cutoff.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/hpc_learned_only_delay2_sensory6_bg_unmasked}"
mkdir -p "$OUTPUT_DIR"
for seed in {18..27}; do
  echo "Training seed $seed: original probabilistic reward delivery and smooth slow-crossing bonus"
  "$PYTHON_BIN" -u -m four_module_network.hpc_input_ablation \
    --train --conditions learned_only \
    --seed "$seed" --updates 1200 --sessions 300 --threads "${THREADS:-2}" \
    --communication-delay-scale 2 --sensory-delay 6 \
    --bg-target-rule legacy_unmasked_v3 \
    --out "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/seed_${seed}.log"
done
