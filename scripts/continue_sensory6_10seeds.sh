#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
OUT=artifacts/hpc_learned_only_delay2_sensory6_bg_unmasked_continued
mkdir -p "$OUT/logs"
for seed in {18..27}; do
  "$PYTHON" -u -m four_module_network.continue_sensory_training --seed "$seed" --threads "${THREADS:-2}" 2>&1 | tee "$OUT/logs/seed_${seed}.log"
done
