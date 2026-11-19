#!/usr/bin/env bash
# Fresh training: 2400 updates per seed, doubled smooth slow-crossing bonus (3.3); no delivery speed cutoff.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
UPDATES="${UPDATES:-2400}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/hpc_learned_only_delay2_sensory6_bg_unmasked_slowbonus33_updates${UPDATES}}"
mkdir -p "$OUTPUT_DIR"
for seed in {18..27}; do
  echo "Training seed $seed: slow bonus 3.3; speed scale 0.65; movement coefficient 0.06; no speed cutoff"
  "$PYTHON_BIN" -u -m four_module_network.hpc_input_ablation \
    --train --conditions learned_only \
    --seed "$seed" --updates "$UPDATES" --sessions 300 --threads "${THREADS:-2}" \
    --communication-delay-scale 2 --sensory-delay 6 \
    --bg-target-rule legacy_unmasked_v3 --reward-slow-bonus 3.3 \
    --out "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/seed_${seed}.log"
done
