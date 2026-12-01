# Code organization

Each network has one model implementation and a set of figure/analysis entry points:

| Location | Purpose |
| --- | --- |
| `two_module_network/dc2.py` | Sensory GRU, motor actor–critic, and tracking rollout |
| `two_module_network/task.py` | Tracking environment, delays, command probes, and local sensory targets |
| `two_module_network/_support/factorial/training.py` | Architecture-matched prediction/reconstruction × efference-copy training |
| `four_module_network/dc2.py` | Navigation environment, queues, VIS/HPC/BG/MOTOR modules, and local training |
| `<network>/methods/` | Public entry points named for manuscript figures and Methods analyses |
| `<network>/appendix/` | Public entry points for supporting analyses |
| `<network>/_support/` | Shared evaluation, fitting, statistics, and plotting implementations |
| `<network>/sections.json` | Machine-readable entry-point metadata |
| `reproduction/` | From-scratch dependency graph, isolated stages, training, analysis, and figure assembly |
| `reproduction/assets/` | Standalone appendix schematic sources |
| `scripts/` | Figure assembly, typography, and standalone schematic source |
| `tests/` | Timing, configuration, local-learning, analysis, and regression checks |

Use the [tracking guide](../two_module_network/README.md) or
[navigation guide](../four_module_network/README.md) for executable commands.
The `source` action on an entry point identifies the implementation it calls;
`describe` reports its workflow, and `--help` lists available actions.

## Tracking conventions

Training arrays generally use `[time, episode, feature]`; analysis arrays use
`[episode, time, feature]`. A command issued at step `t` first changes physical
state at `t + action_delay + 1`. Efference copies carry actual issued commands,
including task-imposed perturbations. Forecast targets are offline learning
signals, not privileged inputs to the policy. Messages are detached before motor
optimization, so motor reward gradients do not train sensory recurrent dynamics.

The manuscript's four matched conditions retain three sensory input slots and
22 message channels. Removing efference copy zeros its input slot; reconstruction
repeats the currently received sensory pair. Use the matched-condition entry
points: the base model's `no_ec` regime has a different architecture.

## Navigation conventions

`PredictiveVisHpc`, `BasalGanglia`, and `MotorPolicy` implement the four local
objectives. A receiver trains its incoming message heads with sender states
detached. For the manuscript cohort, fixed sensory slots at the HPC input are
masked, while their offline successor targets are retained. The snapshot trainer
applies this configuration; generic defaults do not specify the manuscript cohort.

Pathway silencing is evaluated with autonomous behavior and separate decoder
fits, so it can change subsequent sensory inputs. Landmark-context analyses use
matched replay. BOLD signals are hypothetical observation models of hidden-state
activity, not calibrated physiological measurements.

The `predictive_communication.py` files alias the corresponding `dc2.py` modules
for checkpoint and import compatibility; they are not separate model versions.
