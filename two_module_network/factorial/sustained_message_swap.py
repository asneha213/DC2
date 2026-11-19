"""Duration dependence of closed-loop six-component sensory-message interventions.

Run: python -m two_module_network.factorial.sustained_message_swap
Replace only state-forecast entries 10,12,...,20 for 1/5/10/20 consecutive
motor-receipt steps starting at probe+5. Use the donor's corresponding time,
never a frozen message. All subsequent feedback and recurrent states evolve.
No manuscript, checkpoint or prior-result files are changed.
"""

from collections import deque
import json, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits
from .._paths import ROOT, checkpoint_path
from .._evaluation import restore, digest
from .._probes import run
from ..task import TaskConfig, TrackingTask
from .._statistics import holm

OUT = ROOT / "artifacts/two_module_factorial/sustained_message_swap"
DURATIONS = [1, 5, 10, 20]
TESTS = ["omitted_forecasts", "shuffled_forecasts"]


@torch.no_grad()
def replay(a, b, c, es, anchors, duration, donor, donor_ids, pnatural, hnatural):
    n = len(anchors)
    env = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
    q = deque([torch.zeros(n, 22) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    counts = np.zeros(n, int)
    energy = np.zeros(n)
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
        first = np.flatnonzero(t == anchors + 5)
        if len(first):
            np.testing.assert_array_equal(hb.numpy()[first], hnatural[first, t])
            np.testing.assert_array_equal(
                incoming.numpy()[first], pnatural[first, t - 2]
            )
        selected = np.flatnonzero((t >= anchors + 5) & (t < anchors + 5 + duration))
        if len(selected):
            replacement = donor[donor_ids[selected], t - 2, 10::2]
            before = incoming.numpy()[selected].copy()
            energy[selected] += ((replacement - before[:, 10::2]) ** 2).mean(1)
            incoming[selected, 10::2] = torch.tensor(replacement)
            # All target entries and the five earlier state horizons stay intact.
            keep = np.r_[np.arange(10), np.arange(11, 22, 2)]
            np.testing.assert_array_equal(
                incoming.numpy()[selected][:, keep], before[:, keep]
            )
            counts[selected] += 1
        mu, _, _, hb = b(incoming, hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(msg)
    assert (counts == duration).all()
    return env, np.sqrt(energy / duration)


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for seed in range(1, 11):
        dst = OUT / f"seed_{seed}"
        dst.mkdir(exist_ok=True)
        if (dst / "complete.json").exists():
            continue
        began = time.time()
        path = checkpoint_path("prediction", seed)
        a, b, c = restore(path)
        rows = []
        curves = []
        batches = [("figure3", 0, 93000000 + seed)] + [
            ("held_out", k, 94000000 + seed * 100 + k) for k in range(8)
        ]
        for cohort, batch, es in batches:
            n = 192
            ids = np.arange(n)
            design = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
            events = design.probes[:, 40:100] != 0
            assert events.any(1).all()
            anchors = 40 + events.argmax(1)
            omitted, p0, _ = run(a, b, c, es, n, anchors, "omitted")
            natural, p1, h1 = run(a, b, c, es, n, anchors, "natural")
            # Fixed random derangement preserves donor trajectory continuity.
            # Donor time is the same absolute simulation time, not its probe age.
            rng = np.random.default_rng(
                95000000 + seed * 100 + batch + (10000 if cohort == "figure3" else 0)
            )
            order = rng.permutation(n)
            perm = np.empty(n, int)
            perm[order] = np.roll(order, 1)
            assert (perm != ids).all()
            for duration in DURATIONS:
                if cohort == "figure3":
                    sham, _ = replay(a, b, c, es, anchors, duration, p1, ids, p1, h1)
                    np.testing.assert_array_equal(sham.x, natural.x)
                    np.testing.assert_array_equal(sham.issued, natural.issued)
                for test, donor, donorids in [
                    ("omitted_forecasts", p0, ids),
                    ("shuffled_forecasts", p1, perm),
                ]:
                    changed, rms = replay(
                        a, b, c, es, anchors, duration, donor, donorids, p1, h1
                    )
                    if (
                        duration == 1
                        and cohort == "figure3"
                        and test == "omitted_forecasts"
                    ):
                        old = np.load(
                            ROOT
                            / f"artifacts/two_module_factorial/closed_loop_message_swap/seed_{seed}/figure3_trajectories.npz"
                        )
                        np.testing.assert_array_equal(changed.x, old["remove_forecast"])
                    for i, tau in enumerate(anchors):
                        np.testing.assert_array_equal(
                            changed.x[i, : tau + 16], natural.x[i, : tau + 16]
                        )
                    delta = changed.x[ids, anchors + 16] - natural.x[ids, anchors + 16]
                    expected = design.config.gain * (
                        np.tanh(changed.issued[ids, anchors + 5])
                        - np.tanh(natural.issued[ids, anchors + 5])
                    )
                    np.testing.assert_allclose(delta, expected, atol=1e-12, rtol=0)
                    np.testing.assert_array_equal(changed.noise, natural.noise)
                    np.testing.assert_array_equal(changed.probes, natural.probes)
                    e0 = np.abs(natural.x - natural.target)
                    e1 = np.abs(changed.x - natural.target)
                    for i, tau in enumerate(anchors):
                        eligible = tau + 55 <= 128
                        row = dict(
                            cohort=cohort,
                            batch=batch,
                            seed=seed,
                            episode=i,
                            environment_seed=es,
                            anchor=tau,
                            sign=np.sign(design.probes[i, tau]),
                            duration=duration,
                            test=test,
                            eligible=eligible,
                            message_rms=rms[i],
                        )
                        for phase, start, stop in [
                            ("common", 16, 56),
                            ("affected", 16, 16 + duration),
                            ("recovery", 16 + duration, 36 + duration),
                        ]:
                            row[f"{phase}_baseline"] = (
                                e0[i, tau + start : tau + stop].mean()
                                if eligible
                                else np.nan
                            )
                            row[f"{phase}_changed"] = (
                                e1[i, tau + start : tau + stop].mean()
                                if eligible
                                else np.nan
                            )
                        rows.append(row)
                    for lag in range(66):
                        valid = (anchors + lag <= 128) & (anchors + 55 <= 128)
                        ii = ids[valid]
                        tt = anchors[valid] + lag
                        if len(ii):
                            curves.append(
                                dict(
                                    cohort=cohort,
                                    batch=batch,
                                    seed=seed,
                                    duration=duration,
                                    test=test,
                                    lag=lag,
                                    n=len(ii),
                                    baseline=e0[ii, tt].mean(),
                                    changed=e1[ii, tt].mean(),
                                )
                            )
            if cohort == "figure3":
                np.savez_compressed(
                    dst / "design.npz", anchors=anchors, shuffle_donor=perm
                )
        pd.DataFrame(rows).to_csv(dst / "episodes.csv", index=False)
        pd.DataFrame(curves).to_csv(dst / "curves.csv", index=False)
        (dst / "complete.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(path),
                    checkpoint_sha256=digest(path),
                    source_sha256=digest(__file__),
                    all_duration_shams_exact=True,
                    one_step_reproduced=True,
                    timing_verified=True,
                    seconds=time.time() - began,
                ),
                indent=2,
            )
        )
        print(
            f"Seed {seed}: all durations and controls verified ({time.time() - began:.1f}s)",
            flush=True,
        )
    summarize()


def summarize():
    data = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/episodes.csv") for s in range(1, 11)],
        ignore_index=True,
    )
    for phase in ["common", "affected", "recovery"]:
        data[phase + "_delta"] = data[phase + "_changed"] - data[phase + "_baseline"]
    data.to_csv(OUT / "episode_results.csv", index=False)
    metrics = [
        f"{phase}_{kind}"
        for phase in ["common", "affected", "recovery"]
        for kind in ["baseline", "changed", "delta"]
    ] + ["message_rms"]
    seed = (
        data[data.eligible]
        .groupby(["cohort", "test", "duration", "seed"])[metrics]
        .mean()
        .reset_index()
    )
    seed.to_csv(OUT / "seed_results.csv", index=False)
    rng = np.random.default_rng(20261113)
    rows = []
    for keys, g in seed.groupby(["cohort", "test", "duration"]):
        v = g.sort_values("seed").common_delta.to_numpy()
        boot = v[rng.integers(10, size=(20000, 10))].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        row = dict(
            zip(["cohort", "test", "duration"], keys),
            mean_delta=v.mean(),
            ci_low=lo,
            ci_high=hi,
            p=ttest_1samp(v, 0).pvalue,
        )
        row.update({m: g[m].mean() for m in metrics})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["p_holm"] = holm(summary.p.to_numpy())
    summary.to_csv(OUT / "summary.csv", index=False)
    curves = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/curves.csv") for s in range(1, 11)],
        ignore_index=True,
    )
    rows = []
    for keys, g in curves.groupby(["cohort", "test", "duration", "seed", "lag"]):
        base = np.average(g.baseline, weights=g.n)
        change = np.average(g.changed, weights=g.n)
        rows.append(
            dict(
                zip(["cohort", "test", "duration", "seed", "lag"], keys),
                baseline=base,
                changed=change,
                delta=change - base,
            )
        )
    curves = pd.DataFrame(rows)
    curves.to_csv(OUT / "curves_by_seed.csv", index=False)
    unique = data[["cohort", "seed", "batch", "episode", "eligible"]].drop_duplicates()
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                durations=DURATIONS,
                primary_window="Common 40 physical-state samples tau+16..tau+55 for every duration",
                secondary_windows="Direct effects of altered commands: tau+16..tau+15+D. Recovery: following 20 states, tau+16+D..tau+35+D. Feedback effects can extend beyond these windows.",
                omitted_forecasts="Real probe retained. At each motor receipt t in tau+5..tau+4+D, replace state entries 10,12,14,16,18,20 with the paired omitted-probe forecast emitted at t-2.",
                shuffled_forecasts="Replace identical entries with natural-run forecasts from a fixed other episode at the same absolute time. Random derangement fixed across times/durations. Target forecasts unchanged.",
                cohorts={"figure3": 1920, "held_out": 15360},
                cohort_note="Same independently generated episodes as the previous one-step follow-up; not an additional independent replication of that experiment.",
                eligible_episodes=unique.groupby("cohort").eligible.sum().to_dict(),
                excluded_episodes=unique[~unique.eligible]
                .groupby("cohort")
                .size()
                .to_dict(),
                statistics="Ten seed means; pointwise 95% percentile bootstrap CIs, 20,000 resamples; two-sided t-tests; Holm family of 16 primary contrasts: 2 cohorts x 2 interventions x 4 durations. Secondary metrics descriptive.",
                limitations="Offline donor messages become inconsistent with the recipient as closed-loop trajectories diverge. Shuffling is a larger, scale-preserving but not perturbation-amplitude-matched disruption. Longer replacement reaches forecast times after the initial physical probe and is not a selective removal of only its early prediction. Effects concern these six channels and this intervention timing, not optimal control.",
            ),
            indent=2,
        )
    )
    plot(summary, curves)
    print(summary[summary.cohort.eq("held_out")].to_string(index=False), flush=True)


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
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.15, top=0.86, hspace=0.48, wspace=0.32
    )
    colors = ["#777777", "#007e9c", "#d28b18", "#a33e67"]
    for col, test in enumerate(TESTS):
        ax = axes[0, col]
        for duration, color in zip(DURATIONS, colors):
            z = (
                curves[
                    (curves.cohort == "held_out")
                    & (curves.test == test)
                    & (curves.duration == duration)
                ]
                .groupby("lag")
                .delta.agg(["mean", "std", "count"])
            )
            se = z["std"] / np.sqrt(z["count"])
            ax.plot(
                z.index,
                z["mean"],
                color=color,
                label=f"{duration} step" + ("s" if duration > 1 else ""),
            )
            ax.fill_between(
                z.index, z["mean"] - se, z["mean"] + se, color=color, alpha=0.12
            )
        ax.axhline(0, color=".6", lw=0.8)
        ax.axvline(16, color=".5", ls="--")
        ax.set(
            xlabel="Steps after the real probe",
            ylabel="Δ absolute tracking error",
            title="Paired omitted-probe forecasts"
            if col == 0
            else "Other-episode shuffled forecasts",
            xlim=(0, 65),
        )
        ax.legend(frameon=False, fontsize=9, ncol=2)
        ax = axes[1, col]
        for cohort, color, offset, label in [
            ("figure3", "#666666", -0.08, "Figure 3 episodes"),
            ("held_out", "#007e9c", 0.08, "Held-out episodes"),
        ]:
            for i, duration in enumerate(DURATIONS):
                z = summary[
                    (summary.cohort == cohort)
                    & (summary.test == test)
                    & (summary.duration == duration)
                ].iloc[0]
                ax.errorbar(
                    i + offset,
                    z.mean_delta,
                    yerr=[[z.mean_delta - z.ci_low], [z.ci_high - z.mean_delta]],
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=label if i == 0 else None,
                )
        ax.axhline(0, color=".6", lw=0.8)
        ax.set(
            xticks=range(4),
            xticklabels=DURATIONS,
            xlabel="Consecutive intervened messages",
            ylabel="Δ MAE over common steps +16…+55",
        )
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Sustained sensory-forecast perturbations during closed-loop tracking",
        fontsize=15,
        y=0.96,
    )
    fig.text(
        0.5,
        0.04,
        "Real probe present in every recipient run. Δ = intervened − intact: positive means worse tracking.\n10 trained seeds; held-out cohort: 1,536 episodes/seed. Top: ±SEM; bottom: pointwise 95% seed-bootstrap CI. Separate column scales.",
        ha="center",
        fontsize=10,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"sustained_message_swap.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
