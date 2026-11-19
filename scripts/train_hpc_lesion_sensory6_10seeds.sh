#!/usr/bin/env bash
# Matched to intact sensory-delay seeds 18–27. HPC silenced before learning.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/hpc_lesioned_delay2_sensory6_bg_unmasked}"
mkdir -p "$OUTPUT_DIR"
for seed in 18 19 20 21 22 23 24 25 26 27; do
  echo "Training pre-lesioned HPC: seed ${seed}"
  "$PYTHON_BIN" -u -m four_module_network.hpc_input_ablation \
    --train --conditions learned_only --lesion-hpc \
    --seed "$seed" --updates 1200 --sessions 300 --threads 1 \
    --communication-delay-scale 2 --sensory-delay 6 \
    --bg-target-rule legacy_unmasked_v3 \
    --out "$OUTPUT_DIR" \
    > "$OUTPUT_DIR/seed_${seed}.log" 2>&1
  echo "Completed seed ${seed}"
done
echo "All ten HPC-lesioned seeds completed: $OUTPUT_DIR"
