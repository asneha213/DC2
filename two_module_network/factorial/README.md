# Matched tracking experiment

Shared implementation for the Figure 2–3 tracking cohort. Use the public commands
in the [tracking reproduction guide](../../README.md).

| Condition | Sensory objective | Efference-copy input | Message width |
| --- | --- | --- | --- |
| `prediction_ec` | Eleven future observed state–target pairs | Actual delayed command | 22 |
| `prediction_no_ec` | Eleven future observed state–target pairs | Zero | 22 |
| `reconstruction_ec` | Eleven copies of the currently observed pair | Actual delayed command | 22 |
| `reconstruction_no_ec` | Eleven copies of the currently observed pair | Zero | 22 |

All four conditions retain three sensory input slots and the same sensory/motor
hidden sizes. The raw delayed-state baseline has no sensory network and supplies
two motor inputs; it is a separate reference rather than a factorial cell.

- `training.py`: shared matched architectures, local objectives, and PPO updates.
- `run_longer.py`: five-condition, ten-seed, 2,200-update training cohort.
- `evaluate_longer.py`: held-out evaluation and validation-checkpoint checks.
- `figure3_longer.py`: population/history decoding and intervention workflows.
- `no_probe_message_shuffle.py`: autonomous tracking with time-matched messages
  from another episode; command probes disabled during evaluation.

Training and evaluation require the original 550-update reference cohort for
checkpoint/audit comparisons. See the parent guide for required paths and final
figure assembly; starting a fresh training folder alone does not supply these inputs.
