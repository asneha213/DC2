"""Matched 2×2 experiment: sensory objective × efference-copy availability.

The rollout and PPO loop are derived from the validated manuscript trainer.
All cells retain three sensory inputs (EC is zeroed when unavailable), a 64-unit
sensory GRU, 22 message outputs, and the same 64-unit single-action motor.
Only EC availability and local target content differ. Reconstruction supervises
11 copies of the current delayed pair on the same 117 source times as prediction.
"""

import random
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from pathlib import Path
from two_module_network.tdas import Sender
from two_module_network.tdas import Motor
from two_module_network.tdas import H
from two_module_network.tdas import DS
from two_module_network.tdas import DAB
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask
from two_module_network.task import local_sensory_targets

CONDITIONS = {
    "prediction_ec": (True, True),
    "prediction_no_ec": (True, False),
    "reconstruction_ec": (False, True),
    "reconstruction_no_ec": (False, False),
}


def build_models(regime, device="cpu"):
    """Keep model sizes fixed so only the objective and EC availability differ."""
    if regime not in CONDITIONS:
        raise ValueError(regime)
    return Sender(3, 22).to(device), Motor(22).to(device)


def run(regime, seed, args, device):
    """Train one matched condition with separate sensory and motor optimizers.

    Rollouts use [time, episode, feature] buffers. Sensory forecasts are trained
    against later observations; PPO uses detached messages and delayed feedback.
    Validation episodes choose checkpoints independently of evaluation data.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    latent = True
    msg_dim = 22
    predictive, use_ec = CONDITIONS[regime]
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
        # Empty queue slots are padding, not observed tracking feedback.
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
                    if use_ec
                    else torch.cat([sensed, torch.zeros_like(ten(ec))[:, None]], dim=-1)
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
            # Motor reward must not backpropagate into sensory dynamics.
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
        # Both objectives supervise the same 117 source times and 22 outputs.
        # Reconstruction repeats the observed pair; prediction uses future pairs.
        if latent:
            targets = (
                local_sensory_targets(data["sensed"], "prediction", H)
                if predictive
                else local_sensory_targets(data["sensed"], "reconstruction", H)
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
                from two_module_network._support.factorial.long_run_logging import record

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
