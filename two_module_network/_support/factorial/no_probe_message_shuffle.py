"""Sensory-message-only interventions with every motor-command probe disabled.

Run: python -m two_module_network._support.factorial.no_probe_message_shuffle
Frozen predictive+EC checkpoints; matched no-probe recipients and intact donors.
The motor receives another episode's time-corresponding message for 1/5/10/20
steps beginning at t=60. Partial and full message interventions are compared.
No manuscript, original data, or model parameters are changed.
"""

from collections import deque
import json, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits
from two_module_network._paths import ROOT
from two_module_network._paths import checkpoint_path
from two_module_network._support._evaluation import restore
from two_module_network._support._evaluation import digest
from two_module_network.task import TaskConfig
from two_module_network.task import TrackingTask
from two_module_network._support._statistics import holm

OUT = ROOT / "artifacts/two_module_factorial/no_probe_message_shuffle"
SEEDS = list(range(1, 11))
RESOLVER = None
DURATIONS = [1, 5, 10, 20]
SUBSETS = {"six_state": np.arange(10, 22, 2), "full_message": np.arange(22)}
START = 60
FIRST_EFFECT = 71


@torch.no_grad()
def replay(
    a,
    b,
    c,
    es,
    n=192,
    duration=0,
    subset=None,
    donor=None,
    permutation=None,
    reference=None,
):
    """Run matched autonomous episodes with an optional incoming-message swap.

    Donor messages have shape [episode, generation time, 22 features]. The
    permutation assigns one donor to each recipient for the whole intervention.
    A zero-duration run records intact messages for subsequent comparisons.
    """
    env = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
    env.probes[:] = 0  # Disable ALL command perturbations, including warm-up.
    q = deque([torch.zeros(n, 22) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    messages = []
    before = None
    energy = np.zeros(n)
    count = 0
    for t in range(128):
        sensory, ec = env.observe()
        ha, _, msg = a(
            torch.cat(
                [
                    torch.tensor(sensory, dtype=torch.float32),
                    torch.tensor(ec, dtype=torch.float32)[:, None],
                ],
                1,
            ),
            ha,
        )
        incoming = q[0].clone()
        if t == START:
            before = hb.numpy().copy()
            if reference is not None:
                np.testing.assert_array_equal(before, reference["before"])
                np.testing.assert_array_equal(
                    incoming.numpy(), reference["messages"][:, t - 2]
                )
        if START <= t < START + duration:
            # Replace at arrival time, preserving the two-step transport delay.
            replacement = donor[permutation, t - 2][:, subset]
            original = incoming.numpy().copy()
            energy += ((replacement - original[:, subset]) ** 2).mean(1)
            incoming[:, subset] = torch.tensor(replacement)
            untouched = np.setdiff1d(np.arange(22), subset)
            np.testing.assert_array_equal(
                incoming.numpy()[:, untouched], original[:, untouched]
            )
            count += 1
        mu, _, _, hb = b(incoming, hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(msg)
        if duration == 0:
            messages.append(msg.numpy().copy())
    assert count == duration and not np.any(env.probes)
    np.testing.assert_array_equal(env.nominal, env.issued)
    saved = (
        {"messages": np.stack(messages, 1), "before": before} if duration == 0 else None
    )
    return env, saved, np.sqrt(energy / max(duration, 1))


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for seed in SEEDS:
        dst = OUT / f"seed_{seed}"
        dst.mkdir(exist_ok=True)
        if (dst / "complete.json").exists():
            continue
        start = time.time()
        path = RESOLVER(seed) if RESOLVER else checkpoint_path("prediction", seed)
        a, b, c = restore(path)
        rows = []
        curves = []
        for batch in range(8):
            es = 96000000 + seed * 100 + batch
            n = 192
            ids = np.arange(n)
            base, record, _ = replay(a, b, c, es, n)
            order = np.random.default_rng(97000000 + seed * 100 + batch).permutation(n)
            perm = np.empty(n, int)
            perm[order] = np.roll(order, 1)
            assert (perm != ids).all()
            example = {"target": base.target[0], "intact": base.x[0]}
            for name, subset in SUBSETS.items():
                for duration in DURATIONS:
                    changed, _, rms = replay(
                        a,
                        b,
                        c,
                        es,
                        n,
                        duration,
                        subset,
                        record["messages"],
                        perm,
                        record,
                    )
                    np.testing.assert_array_equal(
                        changed.x[:, :FIRST_EFFECT], base.x[:, :FIRST_EFFECT]
                    )
                    expected = base.config.gain * (
                        np.tanh(changed.issued[:, START])
                        - np.tanh(base.issued[:, START])
                    )
                    np.testing.assert_allclose(
                        changed.x[:, FIRST_EFFECT] - base.x[:, FIRST_EFFECT],
                        expected,
                        atol=1e-12,
                        rtol=0,
                    )
                    for key in ["target", "noise", "probes"]:
                        np.testing.assert_array_equal(
                            getattr(base, key), getattr(changed, key)
                        )
                    if batch == 0:
                        sham, _, _ = replay(
                            a,
                            b,
                            c,
                            es,
                            n,
                            duration,
                            subset,
                            record["messages"],
                            ids,
                            record,
                        )
                        np.testing.assert_array_equal(sham.x, base.x)
                        np.testing.assert_array_equal(sham.issued, base.issued)
                    e0 = np.abs(base.x - base.target)
                    e1 = np.abs(changed.x - base.target)
                    for i in range(n):
                        row = dict(
                            seed=seed,
                            batch=batch,
                            episode=i,
                            environment_seed=es,
                            donor_episode=int(perm[i]),
                            subset=name,
                            duration=duration,
                            message_rms=rms[i],
                        )
                        for phase, lo, hi in [
                            ("common", 71, 111),
                            ("affected", 71, 71 + duration),
                            ("recovery", 71 + duration, 91 + duration),
                        ]:
                            row[phase + "_baseline"] = e0[i, lo:hi].mean()
                            row[phase + "_changed"] = e1[i, lo:hi].mean()
                        rows.append(row)
                    for t in range(START, 129):
                        curves.append(
                            dict(
                                seed=seed,
                                batch=batch,
                                subset=name,
                                duration=duration,
                                time=t,
                                baseline=e0[:, t].mean(),
                                changed=e1[:, t].mean(),
                            )
                        )
                    if duration == 20:
                        example[name] = changed.x[0]
            if seed == 1 and batch == 0:
                np.savez_compressed(
                    OUT / "example_seed1_batch0_episode0.npz", **example
                )
        pd.DataFrame(rows).to_csv(dst / "episodes.csv", index=False)
        pd.DataFrame(curves).to_csv(dst / "curves.csv", index=False)
        (dst / "complete.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(path),
                    sha256=digest(path),
                    source_sha256=digest(__file__),
                    all_shams_exact=True,
                    no_probes=True,
                    first_effect_verified=True,
                    seconds=time.time() - start,
                ),
                indent=2,
            )
        )
        print(
            f"Seed {seed}: all message-only interventions verified ({time.time() - start:.1f}s)",
            flush=True,
        )
    summarize()


def summarize():
    data = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/episodes.csv") for s in SEEDS], ignore_index=True
    )
    for phase in ["common", "affected", "recovery"]:
        data[phase + "_delta"] = data[phase + "_changed"] - data[phase + "_baseline"]
    data.to_csv(OUT / "episode_results.csv", index=False)
    metrics = [
        f"{phase}_{kind}"
        for phase in ["common", "affected", "recovery"]
        for kind in ["baseline", "changed", "delta"]
    ] + ["message_rms"]
    seed = data.groupby(["subset", "duration", "seed"])[metrics].mean().reset_index()
    seed.to_csv(OUT / "seed_results.csv", index=False)
    rng = np.random.default_rng(20261114)
    rows = []
    for (subset, duration), g in seed.groupby(["subset", "duration"]):
        v = g.sort_values("seed").common_delta.to_numpy()
        assert len(v) == len(SEEDS)
        boot = v[rng.integers(len(v), size=(20000, len(v)))].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(
            dict(
                subset=subset,
                duration=duration,
                mean_delta=v.mean(),
                ci_low=lo,
                ci_high=hi,
                p=ttest_1samp(v, 0).pvalue,
                **{m: g[m].mean() for m in metrics},
            )
        )
    summary = pd.DataFrame(rows)
    summary["p_holm"] = holm(summary.p.to_numpy())
    summary["percent_increase"] = 100 * summary.mean_delta / summary.common_baseline
    summary.to_csv(OUT / "summary.csv", index=False)
    curves = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/curves.csv") for s in SEEDS], ignore_index=True
    )
    curves = (
        curves.groupby(["seed", "subset", "duration", "time"])[["baseline", "changed"]]
        .mean()
        .reset_index()
    )
    curves["delta"] = curves.changed - curves.baseline
    curves.to_csv(OUT / "curves_by_seed.csv", index=False)
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                training=f"Predictive+EC checkpoints, {len(SEEDS)} seeds, frozen. Trained with usual probes; probes disabled only for this evaluation in ALL baseline, donor, and intervention runs.",
                episodes=1536 * len(SEEDS),
                episodes_per_seed=1536,
                environment_seed="96000000+100*seed+batch; 8 batches of 192",
                start=START,
                durations=DURATIONS,
                subsets={k: v.tolist() for k, v in SUBSETS.items()},
                donor="Fixed other-episode derangement within each batch; same absolute message-generation time t-2; donor comes from intact no-probe replay. Same permutation across subsets and durations.",
                coupling="All motor commands are unperturbed nominal commands. No clamp/freezing of recurrent states after intervention. Targets, initial physical states, and process noise matched within each intact/intervened pair.",
                primary_window="40 physical-state samples t=71..110, identical across all durations",
                secondary_windows="Direct altered-command arrival t=71..70+D; next 20 states for recovery",
                statistics=f"{len(SEEDS)} paired seed means; pointwise 95% percentile bootstrap CI (20,000 resamples); two-sided t-tests with Holm correction over eight primary comparisons (two subsets x four durations). Secondary windows descriptive.",
                example="Seed 1, batch 0, episode 0 chosen by fixed index, not outcome.",
                limitations="Full-message shuffling replaces target forecasts as well as state forecasts. It tests dependence on coherent communicated information, not specifically a predictive objective or optimal control. Partial/full perturbations differ in magnitude and information content. Evaluation without probes differs from training distribution. Offline donor/recipient histories become inconsistent after intervention.",
            ),
            indent=2,
        )
    )
    plot(summary, curves)
    print(summary.to_string(index=False), flush=True)


def plot(summary, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.14, top=0.86, hspace=0.46, wspace=0.30
    )
    colors = ["#777777", "#007e9c", "#d28b18", "#a33e67"]
    for col, name in enumerate(SUBSETS):
        ax = axes[0, col]
        for duration, color in zip(DURATIONS, colors):
            z = (
                curves[(curves.subset == name) & (curves.duration == duration)]
                .groupby("time")
                .delta.agg(["mean", "std", "count"])
            )
            se = z["std"] / np.sqrt(z["count"])
            ax.plot(
                z.index - START,
                z["mean"],
                color=color,
                label=f"{duration} step" + ("s" if duration > 1 else ""),
            )
            ax.fill_between(
                z.index - START, z["mean"] - se, z["mean"] + se, color=color, alpha=0.14
            )
        ax.axhline(0, color=".6", lw=0.8)
        ax.axvline(11, color=".5", ls="--", lw=1)
        ax.set(
            xlim=(0, 68),
            xlabel="Steps since first altered message",
            ylabel="Δ absolute tracking error",
            title="Six state-forecast components"
            if name == "six_state"
            else "Full sensory message (state + target)",
        )
        ax.legend(frameon=False, ncol=2, fontsize=9)
        ax = axes[1, col]
        for i, (duration, color) in enumerate(zip(DURATIONS, colors)):
            z = summary[(summary.subset == name) & (summary.duration == duration)].iloc[
                0
            ]
            ax.errorbar(
                i,
                z.mean_delta,
                yerr=[[z.mean_delta - z.ci_low], [z.ci_high - z.mean_delta]],
                fmt="o",
                color=color,
                capsize=4,
            )
        ax.axhline(0, color=".6", lw=0.8)
        ax.set(
            xticks=range(4),
            xticklabels=DURATIONS,
            xlabel="Consecutive shuffled messages",
            ylabel="Δ MAE, common 40-step window",
        )
    fig.suptitle(
        "Sensory-message shuffling alone: all motor-command probes disabled",
        fontsize=15,
        y=0.96,
    )
    fig.text(
        0.5,
        0.035,
        f"Positive Δ means worse tracking. Same target, initial state, and process noise within each pair; closed-loop dynamics continue.\n{len(SEEDS)} trained seeds × 1,536 episodes. Top: ±SEM; bottom: pointwise 95% seed-bootstrap CI. Dashed line: first possible state effect.",
        ha="center",
        fontsize=10,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"no_probe_message_shuffle.{ext}", dpi=180)
    plt.close(fig)
    e = np.load(OUT / "example_seed1_batch0_episode0.npz")
    fig, ax = plt.subplots(figsize=(11, 4))
    fig.subplots_adjust(bottom=0.19, top=0.85)
    ax.plot(e["target"], "--", color="black", label="Target", lw=1.5)
    ax.plot(e["intact"], color="#007e9c", label="Intact messages", lw=1.5)
    ax.plot(e["six_state"], color="#d28b18", label="Six components shuffled", lw=1.2)
    ax.plot(e["full_message"], color="#a33e67", label="Full message shuffled", lw=1.2)
    ax.axvspan(60, 80, color=".7", alpha=0.2, label="Message intervention")
    ax.axvline(71, color=".5", ls=":", lw=1)
    ax.set(
        xlim=(35, 128),
        xlabel="Simulation step",
        ylabel="Physical state",
        title="Fixed example: 20-step sensory-message shuffle, no motor probes",
    )
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left")
    fig.text(
        0.5,
        0.02,
        "Seed 1 · batch 0 · episode 0 (selected by fixed index, not tracking outcome). Dotted line: first possible physical effect.",
        ha="center",
        fontsize=9,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"example_trajectory.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
