#!/usr/bin/env python3
"""Predictive sensory communication and shared single-action recurrent PPO.

Control entry points select raw inputs or no-EC sensory reconstruction.
"""

# Start here for model architecture and training. Sender is the sensory module;
# Motor is the recurrent actor–critic. build_models selects a condition, run trains
# one seed, and main handles command-line options and the seed cohort.
# Training arrays use [time, parallel environment, feature] order. EC means
# efference copy: the delayed copy of the issued motor command. Messages are
# detached before MOTOR training so its reward loss does not train the sender.
# Run: python -m two_module_network.dc2 --help

import argparse, csv, random
from pathlib import Path
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import json
from ._paths import DEFAULT_OUTPUT
from .task import TaskConfig, TrackingTask, local_sensory_targets

REGIMES = ("prediction", "no_ec", "raw")
# Delays: sensory observation, action execution, B→A efference copy, A→B message.
DS, DA, DBA, DAB = 3, 10, 2, 2
H = DS + DA - DBA  # exactly 11 sensory prediction horizons


class Sender(nn.Module):
    """A 64-unit sensory GRU with a linear prediction/reconstruction head."""

    def __init__(self, input_dim, message_dim):
        super().__init__()
        self.gru = nn.GRUCell(input_dim, 64)
        self.local = nn.Linear(64, message_dim)

    def forward(self, inp, h):
        h = self.gru(inp, h)
        out = self.local(h)
        return h, out, out


class Motor(nn.Module):
    """A 64-unit recurrent actor–critic with one action and no plan head."""

    def __init__(self, obs_dim):
        super().__init__()
        self.gru = nn.GRUCell(obs_dim, 64)
        self.actor = nn.Linear(64, 1)
        self.plan = None
        self.critic = nn.Linear(64, 1)
        self.logstd = nn.Parameter(torch.tensor(-0.55))

    def forward(self, obs, h):
        h = self.gru(obs, h)
        mu = self.actor(h)
        future = mu.new_zeros(
            (len(mu), 0)
        )  # Empty slot keeps checkpoint-analysis APIs compatible.
        return mu, future, self.critic(h).squeeze(-1), h


def build_models(regime="prediction", device="cpu"):
    """Construct the manuscript models; all motors issue exactly one action.

    Prediction: 3-input sensory GRU, 22 predictions sent to the motor.
    No EC: 2-input sensory GRU, 2 reconstructed observations sent to the motor.
    Raw: no sensory GRU; delayed observation pairs go directly to the motor.
    """
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime: {regime}")
    predictive = regime == "prediction"
    size = 22 if predictive else 2
    sender = (
        Sender(3 if predictive else 2, size).to(device) if regime != "raw" else None
    )
    return sender, Motor(size).to(device)


# Train one seed and save history plus validation-best weights.
# A/B denote sensory sender/motor receiver; optA/optB keep their losses separate.
def run(regime, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    latent = regime != "raw"
    msg_dim = 22 if regime == "prediction" else 2
    predictive = regime == "prediction"
    A, B = build_models(regime, device)
    optA = (
        torch.optim.Adam(
            list(A.gru.parameters()) + list(A.local.parameters()), lr=args.lr
        )
        if latent
        else None
    )
    optB = torch.optim.Adam(B.parameters(), lr=args.lr)
    ten = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)

    def lp(mu, raw):
        return (
            Normal(mu, B.logstd.exp()).log_prob(raw)
            - torch.log(1 - torch.tanh(raw).square() + 1e-6)
        ).sum(-1)

    def episode(env_seed, n, training):
        config = TaskConfig(**args.task_config_values)
        env = TrackingTask(config, n, env_seed)
        mq = deque(
            [torch.zeros(n, msg_dim, device=device) for _ in range(DAB)], maxlen=DAB
        )
        fq = deque([torch.zeros(n, 2, device=device) for _ in range(DAB)], maxlen=DAB)
        validq = deque([False] * DAB, maxlen=DAB)
        ha = torch.zeros(n, 64, device=device)
        hb = torch.zeros(n, 64, device=device)
        previous = torch.zeros(n, device=device)
        buf = {
            k: []
            for k in (
                "obs",
                "raw",
                "oldlp",
                "value",
                "reward",
                "local",
                "sensed",
                "plan",
                "executed",
                "hB_before",
            )
        }
        returns = np.zeros(n)
        for t in range(args.horizon):
            sensory, ec = env.observe()
            sensed = ten(sensory)
            reward_tracking = (
                -(fq[0][:, 0] - fq[0][:, 1]).square()
                if validq[0]
                else torch.zeros(n, device=device)
            )
            if latent:
                inp = (
                    torch.cat([sensed, ten(ec)[:, None]], dim=-1)
                    if predictive
                    else sensed
                )
                ha, local, msg = A(inp, ha)
            else:
                local = msg = sensed
            obs = mq[0]
            hB_before = hb.detach().clone()
            mu, _, value, hb = B(obs, hb)
            raw = Normal(mu, B.logstd.exp()).sample() if training else mu
            nominal = torch.tanh(raw)[:, 0].detach()
            # Task applies its configured bounded/additive probe to the nominal action.
            action = ten(env.step(nominal.cpu().numpy()))
            reward = (
                reward_tracking
                - 0.03 * action.square()
                - 0.015 * (action - previous).square()
            )
            previous = action.detach()
            returns += reward.detach().cpu().numpy()
            entries = dict(
                obs=obs.detach(),
                raw=raw.detach(),
                oldlp=lp(mu, raw).detach(),
                value=value.detach(),
                reward=reward.detach(),
                local=local,
                sensed=sensed.detach(),
                plan=action[:, None].detach(),
                executed=action.detach(),
                hB_before=hB_before,
            )
            for key, value in entries.items():
                buf[key].append(value)
            mq.append(msg.detach())
            fq.append(sensed.detach())
            validq.append(t >= DS)
        error = env.x[:, 1:] - env.target[:, 1:]
        data = {key: torch.stack(value) for key, value in buf.items()}
        return data, dict(
            true_mae=float(np.abs(error).mean()),
            true_mse=float((error**2).mean()),
            delayed_return=float(returns.mean()),
        )

    local_last = float("nan")
    plan_last = float("nan")  # plan loss stays NaN: no future plan
    history = []
    best_mae = float("inf")
    best_update = 0
    checkpoint_dir = Path(args.out) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for update in range(args.updates):
        data, metrics = episode(10000000 + seed * 100000 + update, args.envs, True)
        # Local sender training uses sensed trajectories as teaching targets.
        # The no-EC condition reconstructs now; prediction forecasts future inputs.
        if latent:
            targets = (
                local_sensory_targets(data["sensed"], "prediction", H)
                if predictive
                else data["sensed"]
            )
            local_loss = (data["local"][: len(targets)] - targets).square().mean()
            optA.zero_grad(set_to_none=True)
            (args.local_coef * local_loss).backward()
            nn.utils.clip_grad_norm_(
                list(A.gru.parameters()) + list(A.local.parameters()), 1.0
            )
            optA.step()
            local_last = float(local_loss.detach())
        # Build advantages from the collected rewards; PPO trains MOTOR separately.
        r = data["reward"]
        v = data["value"]
        n = args.envs
        adv = torch.zeros_like(r)
        carry = torch.zeros(n, device=device)
        nv = torch.zeros(n, device=device)
        for t in reversed(range(args.horizon)):
            carry = r[t] + args.gamma * nv - v[t] + args.gamma * args.gae_lambda * carry
            adv[t] = carry
            nv = v[t]
        ret = (adv + v).detach()
        adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).detach()
        # Sequence recurrent PPO: preserve the rollout hidden state at each
        # chunk boundary; recompute within-chunk hidden states with gradients.
        # The final short chunk is allowed when horizon is not divisible by 32.
        # Vectorize all recurrent sequences in each PPO minibatch.
        # Padded final chunks are masked out of the loss.
        n_chunks = (args.horizon + args.seq_len - 1) // args.seq_len
        n_sequences = n_chunks * n
        pi_sum = value_sum = kl_sum = clip_sum = 0.0
        stats_count = 0
        for _ in range(args.ppo_epochs):
            permutation = torch.randperm(n_sequences, device=device)
            for offset in range(0, n_sequences, args.batch_envs):
                selected = permutation[offset : offset + args.batch_envs]
                env_ids = selected % n
                starts = (selected // n) * args.seq_len
                batch_size = selected.numel()
                hb = data["hB_before"][starts, env_ids].detach()
                loss_sum = torch.zeros((), device=device)
                plan_sum = torch.zeros((), device=device)
                count = torch.zeros((), device=device)
                plan_count = torch.zeros((), device=device)
                pi_acc = value_acc = kl_acc = clip_acc = torch.zeros((), device=device)
                # Pre-gather complete [time, batch] sequences once. This also
                # precomputes masks, removing device synchronizations from the
                # recurrent GRU loop.
                offsets = torch.arange(args.seq_len, device=device)[:, None]
                times = starts[None, :] + offsets
                valid = times < args.horizon
                safe_times = times.clamp(max=args.horizon - 1)
                batch_ids = env_ids[None, :].expand_as(safe_times)
                seq_obs = data["obs"][safe_times, batch_ids]
                seq_raw = data["raw"][safe_times, batch_ids]
                seq_oldlp = data["oldlp"][safe_times, batch_ids]
                seq_adv = adv[safe_times, batch_ids]
                seq_ret = ret[safe_times, batch_ids]
                # Native sequence GRU uses the exact GRUCell parameters and equations.
                weights = [
                    B.gru.weight_ih,
                    B.gru.weight_hh,
                    B.gru.bias_ih,
                    B.gru.bias_hh,
                ]
                hidden, _ = torch._VF.gru(
                    seq_obs, hb[None], weights, True, 1, 0.0, True, False, False
                )
                means = B.actor(hidden)
                values = B.critic(hidden).squeeze(-1)
                new_lp = lp(means, seq_raw)
                log_ratio = new_lp - seq_oldlp
                ratio = log_ratio.exp()
                pi = -torch.minimum(
                    ratio * seq_adv, ratio.clamp(1 - args.clip, 1 + args.clip) * seq_adv
                )
                vl = (values - seq_ret).square()
                entropy = Normal(means, B.logstd.exp()).entropy().mean(-1)
                mask = valid.float()
                count = mask.sum().clamp(min=1)
                loss_sum = (
                    (pi + args.value_coef * vl - args.entropy_coef * entropy) * mask
                ).sum()
                pi_acc = (pi.detach() * mask).sum()
                value_acc = (vl.detach() * mask).sum()
                kl_acc = (((ratio - 1) - log_ratio).detach() * mask).sum()
                clip_acc = (((ratio - 1).abs() > args.clip).float() * mask).sum()
                total = loss_sum / count
                plan_sum = torch.zeros((), device=device)
                plan_count = torch.zeros((), device=device)
                optB.zero_grad(set_to_none=True)
                total.backward()
                nn.utils.clip_grad_norm_(B.parameters(), 1.0)
                optB.step()
                # One synchronization per minibatch, not one per transition.
                stat = (
                    torch.stack(
                        [
                            pi_acc,
                            value_acc,
                            kl_acc,
                            clip_acc,
                            count.detach(),
                            plan_sum.detach(),
                            plan_count.detach(),
                        ]
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                pi_sum += stat[0]
                value_sum += stat[1]
                kl_sum += stat[2]
                clip_sum += stat[3]
                stats_count += stat[4]
                if stat[6] > 0:
                    plan_last = float(stat[5] / stat[6])
        pi_stats = [pi_sum / max(stats_count, 1)]
        value_stats = [value_sum / max(stats_count, 1)]
        kl_stats = [kl_sum / max(stats_count, 1)]
        clip_stats = [clip_sum / max(stats_count, 1)]
        v_np = v.detach().cpu().numpy().ravel()
        ret_np = ret.detach().cpu().numpy().ravel()
        explained_var = 1.0 - float(np.var(ret_np - v_np) / (np.var(ret_np) + 1e-8))
        diagnostics = dict(
            pi=float(np.mean(pi_stats)),
            v=float(np.mean(value_stats)),
            approx_kl=float(np.mean(kl_stats)),
            clip_fraction=float(np.mean(clip_stats)),
            explained_variance=explained_var,
        )
        if update == 0 or (update + 1) % args.print_every == 0:
            print(
                f"{regime} seed={seed} update={update + 1}/{args.updates} "
                f"true_MAE={metrics['true_mae']:.4f} local_loss={local_last:.4f} "
                f"plan_loss={plan_last:.4f} pi={diagnostics['pi']:+.4f} "
                f"v={diagnostics['v']:.3f} KL={diagnostics['approx_kl']:.5f} "
                f"clip={diagnostics['clip_fraction']:.3f} EV={diagnostics['explained_variance']:.3f}",
                flush=True,
            )
        # Fixed held-out evaluation and checkpointing. Evaluation uses a separate
        # RNG and deterministic actions; never select from stochastic train MAE.
        if (update + 1) % args.eval_every == 0 or update + 1 == args.updates:
            with torch.no_grad():
                _, ev = episode(20000000 + seed, args.eval_episodes, False)
            history.append(
                dict(
                    update=update + 1,
                    regime=regime,
                    seed=seed,
                    **ev,
                    **diagnostics,
                    local_loss=local_last,
                    plan_loss=plan_last,
                )
            )
            if ev["true_mae"] < best_mae:
                best_mae = ev["true_mae"]
                best_update = update + 1
                best_state = {
                    "A": (
                        None
                        if A is None
                        else {
                            k: v.detach().cpu().clone()
                            for k, v in A.state_dict().items()
                        }
                    ),
                    "B": {
                        k: v.detach().cpu().clone() for k, v in B.state_dict().items()
                    },
                    "regime": regime,
                    "seed": seed,
                    "update": update + 1,
                    "eval_mae": best_mae,
                    "args": vars(args),
                }
                torch.save(best_state, checkpoint_dir / f"{regime}_seed_{seed}_best.pt")
            print(
                f"EVAL {regime} seed={seed} update={update + 1} "
                f"MAE={ev['true_mae']:.4f} best={best_mae:.4f}@{best_update}",
                flush=True,
            )
            if getattr(args, "long_run_logging", False):
                from ._support.factorial.long_run_logging import record

                record(
                    args,
                    regime,
                    seed,
                    update + 1,
                    A,
                    B,
                    optA,
                    optB,
                    history,
                    best_mae,
                    best_update,
                )
    with torch.no_grad():
        _, evaluation = episode(20000000 + seed, args.eval_episodes, False)
    evaluation.update(
        regime=regime, seed=seed, local_loss=local_last, plan_loss=plan_last
    )
    ckpt = {
        "A": None if A is None else A.state_dict(),
        "B": B.state_dict(),
        "regime": regime,
        "seed": seed,
        "args": vars(args),
    }
    return evaluation, ckpt, history


def train(seed, args, device="cpu"):
    """Train the predictive condition through the same API as the controls."""
    return run("prediction", seed, args, device)


# Parse shared training options; wrappers can fix the regime via regime.
def main(argv=None, *, regime="prediction"):
    """Train one manuscript condition; controls call this shared driver."""
    p = argparse.ArgumentParser(
        description={
            "prediction": "Train the predictive sensory-communication model.",
            "raw": "Train the raw delayed-state motor control (no sensory GRU).",
            "no_ec": "Train learned reconstruction communication without efference copy.",
        }[regime]
    )
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--updates", type=int, default=550)
    p.add_argument("--envs", type=int, default=48)
    p.add_argument("--eval-episodes", type=int, default=120)
    p.add_argument(
        "--horizon", type=int, default=128
    )  # episode length also 128 in this implementation
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--local-coef", type=float, default=0.6)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.002)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument(
        "--batch-envs", type=int, default=24
    )  # 768 transitions per minibatch
    p.add_argument("--print-every", type=int, default=25)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT / "training" / regime)
    p.add_argument(
        "--task-config", default=str(Path(__file__).with_name("task_config.json"))
    )
    args = p.parse_args(argv)
    args.regimes = [regime]
    args.out = str(args.out)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.task_config_values = json.loads(Path(args.task_config).read_text())
    config = TaskConfig(**args.task_config_values)
    if config.horizon != args.horizon or (
        config.sensory_delay,
        config.action_delay,
        config.efference_delay,
        config.communication_delay,
    ) != (DS, DA, DBA, DAB):
        p.error("Task horizon and delays must match this training implementation")
    if (
        min(
            args.updates,
            args.envs,
            args.eval_episodes,
            args.seeds,
            args.batch_envs,
            args.seq_len,
            args.eval_every,
        )
        > 0
        and args.horizon > H
    ):
        pass
    else:
        p.error("Positive values and horizon > 11 are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    rows = []
    all_history = []
    for seed in range(args.seed, args.seed + args.seeds):
        for regime in args.regimes:
            result, ckpt, history = run(regime, seed, args, device)
            all_history.extend(history)
            rows.append(result)
            torch.save(ckpt, out / "checkpoints" / f"{regime}_seed_{seed}.pt")
            print("EVALUATION", result, flush=True)
    if all_history:
        with (out / "periodic_evaluation.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_history[0]))
            w.writeheader()
            w.writerows(all_history)
    with (out / "evaluation_by_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "evaluation_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "metric", "mean", "sem", "n"])
        w.writeheader()
        for regime in args.regimes:
            sub = [r for r in rows if r["regime"] == regime]
            for metric in ("true_mae", "true_mse", "delayed_return"):
                v = np.asarray([r[metric] for r in sub])
                w.writerow(
                    dict(
                        regime=regime,
                        metric=metric,
                        mean=float(v.mean()),
                        sem=(
                            float(v.std(ddof=1) / np.sqrt(len(v)))
                            if len(v) > 1
                            else float("nan")
                        ),
                        n=len(v),
                    )
                )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for metric in ("true_mae", "true_mse"):
            fig, ax = plt.subplots(figsize=(10, 4.5))
            means = [
                np.mean([r[metric] for r in rows if r["regime"] == name])
                for name in args.regimes
            ]
            ax.bar(range(len(means)), means)
            ax.set_xticks(range(len(means)), args.regimes, rotation=25, ha="right")
            ax.set_ylabel(metric + " (lower is better)")
            fig.tight_layout()
            fig.savefig(out / f"{metric}_comparison.png", dpi=180)
            plt.close(fig)
    except ImportError:
        pass
    print("Saved:", out.resolve())


if __name__ == "__main__":
    main()
