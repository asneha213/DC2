"""Small executable adapters for task checks and saved learning-curve rendering."""
import argparse
import json
from pathlib import Path
from two_module_network._paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    task = sub.add_parser('task', help='Smoke-check the selected task, not the historical parameter sweep')
    task.add_argument('--episodes', type=int, default=32)
    task.add_argument('--seed', type=int, default=918)
    plot = sub.add_parser('learning-curves')
    plot.add_argument('--run', type=Path, default=ROOT/'artifacts/two_module_factorial_long_2200')
    plot.add_argument('--out', type=Path, default=ROOT/'artifacts/two_module_network/appendix_learning_curves')
    args = parser.parse_args()
    if args.action == 'learning-curves':
        from two_module_network._support.factorial.run_longer import plot_curves
        return plot_curves(args.run, destination=args.out)
    import numpy as np
    from two_module_network.task import TaskConfig, TrackingTask
    config = TaskConfig(**json.loads((ROOT/'two_module_network/task_config.json').read_text()))
    env = TrackingTask(config, args.episodes, args.seed)
    for _ in range(config.horizon):
        sensory, _ = env.observe()
        env.step(np.tanh(1.2*(sensory[:,1]-sensory[:,0])))
    assert np.isfinite(env.x).all() and (np.abs(env.issued)<=1).all()
    np.testing.assert_array_equal(env.applied[:,config.action_delay:], env.issued[:,:-config.action_delay])
    print(json.dumps({'check':'selected task execution and actuation delay', 'episodes':args.episodes,
                      'seed':args.seed,'steps':config.horizon,'passed':True},indent=2))


if __name__ == '__main__':
    main()
