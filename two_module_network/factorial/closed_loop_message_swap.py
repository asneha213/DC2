"""Closed-loop continuation of Figure 3f's six-component message swap.

Run: python -m two_module_network.factorial.closed_loop_message_swap
No training or manuscript files are modified. The exact Figure 3 episodes are
analyzed first, followed by an independent environmental replication. Swaps are
one-time motor-input interventions; all subsequent sensory/motor states, actual
commands, EC, communication queues, and plant states evolve normally.
"""

from collections import deque
import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits
from .._paths import ROOT, checkpoint_path, PROBES
from .._evaluation import restore, digest
from .._probes import run
from ..task import TaskConfig, TrackingTask
from .._statistics import holm

OUT = ROOT / "artifacts/two_module_factorial/closed_loop_message_swap"
TESTS = ["false_forecast", "remove_forecast"]
LABELS = {
    "false_forecast": "Probe omitted: insert probe-related forecasts",
    "remove_forecast": "Probe present: replace with omitted-probe forecasts",
}


@torch.no_grad()
def swapped(a, b, c, es, anchors, omit, donor, reference_predictions, reference_hidden):
    n = len(anchors)
    ids = np.arange(n)
    env = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
    if omit:
        env.probes[ids, anchors] = 0
    q = deque([torch.zeros(n, 22) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    applied = np.zeros(n, dtype=int)
    for step in range(128):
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
        selected = np.flatnonzero(step == anchors + 5)
        if len(selected):
            # The receiver context and every unswapped channel are unchanged
            # at intervention. Later contexts are deliberately not held fixed.
            np.testing.assert_array_equal(
                hb.numpy()[selected], reference_hidden[selected, anchors[selected] + 5]
            )
            np.testing.assert_array_equal(
                incoming.numpy()[selected],
                reference_predictions[selected, anchors[selected] + 3],
            )
            incoming[selected, 10::2] = torch.tensor(donor[selected, 10::2])
            applied[selected] += 1
        mu, _, _, hb = b(incoming, hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(msg)
    assert (applied == 1).all()
    return env


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    paths = []
    for seed in range(1, 11):
        dest = OUT / f"seed_{seed}"
        dest.mkdir(exist_ok=True)
        if (dest / "complete.json").exists():
            continue
        started = time.time()
        path = checkpoint_path("prediction", seed)
        a, b, c = restore(path)
        rows = []
        curves = []
        # Exact Figure 3 cohort; then 8 fresh batches of 192 episodes.
        batches = [("figure3", 0, 93000000 + seed)] + [
            ("independent", k, 94000000 + 100 * seed + k) for k in range(8)
        ]
        for cohort, batch, es in batches:
            n = 192
            ids = np.arange(n)
            design = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
            events = design.probes[:, 40:100] != 0
            assert events.any(1).all()
            anchors = 40 + events.argmax(1)
            sign = np.sign(design.probes[ids, anchors])
            base, p0, h0 = run(a, b, c, es, n, anchors, "omitted")
            natural, p1, h1 = run(a, b, c, es, n, anchors, "natural")
            false = swapped(a, b, c, es, anchors, True, p1[ids, anchors + 3], p0, h0)
            removed = swapped(a, b, c, es, anchors, False, p0[ids, anchors + 3], p1, h1)
            if cohort == "figure3":
                archive = np.load(PROBES / f"seed_{seed}.npz")
                np.testing.assert_array_equal(anchors, archive["anchors"])
                np.testing.assert_allclose(
                    false.nominal[ids, anchors + 5] - base.nominal[ids, anchors + 5],
                    archive["nominal_response"],
                    atol=1e-7,
                    rtol=0,
                )
                # A same-message swap must reproduce the entire baseline trajectory.
                for omit, ref, p, h in [(True, base, p0, h0), (False, natural, p1, h1)]:
                    sham = swapped(
                        a, b, c, es, anchors, omit, p[ids, anchors + 3], p, h
                    )
                    np.testing.assert_array_equal(sham.x, ref.x)
                    np.testing.assert_array_equal(sham.issued, ref.issued)
                np.savez_compressed(
                    dest / "figure3_trajectories.npz",
                    anchors=anchors,
                    sign=sign,
                    target=base.target,
                    omitted=base.x,
                    natural=natural.x,
                    false_forecast=false.x,
                    remove_forecast=removed.x,
                    omitted_nominal=base.nominal,
                    false_nominal=false.nominal,
                    natural_nominal=natural.nominal,
                    remove_nominal=removed.nominal,
                )
            for test, ref, intervention in [
                ("false_forecast", base, false),
                ("remove_forecast", natural, removed),
            ]:
                np.testing.assert_array_equal(ref.target, intervention.target)
                np.testing.assert_array_equal(ref.noise, intervention.noise)
                np.testing.assert_array_equal(ref.probes, intervention.probes)
                # Intervention at tau+5 first changes physical state at tau+16.
                for i, tau in enumerate(anchors):
                    np.testing.assert_array_equal(
                        ref.x[i, : tau + 16], intervention.x[i, : tau + 16]
                    )
                expected = c["args"]["task_config_values"]
                delta = intervention.x[ids, anchors + 16] - ref.x[ids, anchors + 16]
                theory = design.config.gain * (
                    np.tanh(intervention.issued[ids, anchors + 5])
                    - np.tanh(ref.issued[ids, anchors + 5])
                )
                np.testing.assert_allclose(delta, theory, atol=1e-12, rtol=0)
                e0 = np.abs(ref.x - ref.target)
                e1 = np.abs(intervention.x - intervention.target)
                for i, tau in enumerate(anchors):
                    # Fixed causal-response window chosen before seeing results.
                    # Exclude only if this window falls beyond the episode.
                    eligible = tau + 35 <= 128
                    window = slice(tau + 16, tau + 36)
                    rest = slice(tau + 16, 129)
                    rows.append(
                        dict(
                            cohort=cohort,
                            batch=batch,
                            seed=seed,
                            episode=i,
                            environment_seed=es,
                            anchor=tau,
                            sign=sign[i],
                            test=test,
                            eligible=eligible,
                            baseline_mae=e0[i, window].mean() if eligible else np.nan,
                            swapped_mae=e1[i, window].mean() if eligible else np.nan,
                            baseline_mse=(e0[i, window] ** 2).mean()
                            if eligible
                            else np.nan,
                            swapped_mse=(e1[i, window] ** 2).mean()
                            if eligible
                            else np.nan,
                            remaining_baseline_mae=e0[i, rest].mean(),
                            remaining_swapped_mae=e1[i, rest].mean(),
                            immediate_nominal_change=intervention.nominal[i, tau + 5]
                            - ref.nominal[i, tau + 5],
                        )
                    )
                for lag in range(0, 49):
                    valid = anchors + lag <= 128
                    t = anchors[valid] + lag
                    ii = ids[valid]
                    for group in ["all", "positive", "negative"]:
                        use = (
                            np.ones(len(ii), dtype=bool)
                            if group == "all"
                            else (sign[ii] > 0 if group == "positive" else sign[ii] < 0)
                        )
                        if use.any():
                            curves.append(
                                dict(
                                    cohort=cohort,
                                    batch=batch,
                                    seed=seed,
                                    test=test,
                                    group=group,
                                    lag=lag,
                                    n=int(use.sum()),
                                    baseline_mae=e0[ii[use], t[use]].mean(),
                                    swapped_mae=e1[ii[use], t[use]].mean(),
                                )
                            )
        pd.DataFrame(rows).to_csv(dest / "episodes.csv", index=False)
        pd.DataFrame(curves).to_csv(dest / "curves.csv", index=False)
        (dest / "complete.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(path),
                    checkpoint_sha256=digest(path),
                    source_sha256=digest(__file__),
                    verified_original_response=True,
                    sham_exact=True,
                    causal_timing_exact=True,
                    seconds=time.time() - started,
                ),
                indent=2,
            )
        )
        print(
            f"Seed {seed}: complete, exact original-response/sham/timing checks passed ({time.time() - started:.1f}s)",
            flush=True,
        )
    summarize()


def summarize():
    episodes = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/episodes.csv") for s in range(1, 11)],
        ignore_index=True,
    )
    episodes["delta_mae"] = episodes.swapped_mae - episodes.baseline_mae
    episodes["delta_mse"] = episodes.swapped_mse - episodes.baseline_mse
    episodes["remaining_delta_mae"] = (
        episodes.remaining_swapped_mae - episodes.remaining_baseline_mae
    )
    episodes.to_csv(OUT / "episode_results.csv", index=False)
    eligible = episodes[episodes.eligible].copy()
    eligible["improved"] = eligible.delta_mae < 0
    seed = (
        eligible.groupby(["cohort", "test", "seed"])[
            [
                "baseline_mae",
                "swapped_mae",
                "delta_mae",
                "delta_mse",
                "remaining_delta_mae",
                "improved",
            ]
        ]
        .mean()
        .reset_index()
    )
    seed.to_csv(OUT / "seed_results.csv", index=False)
    rng = np.random.default_rng(20261112)
    rows = []
    for (cohort, test), g in seed.groupby(["cohort", "test"]):
        v = g.sort_values("seed").delta_mae.to_numpy()
        assert len(v) == 10
        boot = v[rng.integers(10, size=(20000, 10))].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        t = ttest_1samp(v, 0)
        rows.append(
            dict(
                cohort=cohort,
                test=test,
                baseline_mae=g.baseline_mae.mean(),
                swapped_mae=g.swapped_mae.mean(),
                delta_mae=v.mean(),
                ci_low=lo,
                ci_high=hi,
                p=t.pvalue,
                mean_delta_mse=g.delta_mse.mean(),
                remaining_delta_mae=g.remaining_delta_mae.mean(),
                fraction_episodes_improved=g.improved.mean(),
            )
        )
    summary = pd.DataFrame(rows)
    summary["p_holm"] = holm(summary.p.to_numpy())
    summary.to_csv(OUT / "summary.csv", index=False)
    # Sign-stratified sensitivity results; no extra hypothesis tests.
    eligible.groupby(["cohort", "test", "seed", "sign"])[
        ["baseline_mae", "swapped_mae", "delta_mae"]
    ].mean().reset_index().to_csv(OUT / "sign_results_by_seed.csv", index=False)
    curves = pd.concat(
        [pd.read_csv(OUT / f"seed_{s}/curves.csv") for s in range(1, 11)],
        ignore_index=True,
    )
    rows = []
    for keys, g in curves.groupby(["cohort", "test", "seed", "group", "lag"]):
        a = np.average(g.baseline_mae, weights=g.n)
        b = np.average(g.swapped_mae, weights=g.n)
        rows.append(
            dict(
                zip(["cohort", "test", "seed", "group", "lag"], keys),
                baseline_mae=a,
                swapped_mae=b,
                delta_mae=b - a,
            )
        )
    curves = pd.DataFrame(rows)
    curves.to_csv(OUT / "curves_by_seed.csv", index=False)
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                intervention="Once at tau+5, replace state entries 10,12,14,16,18,20 in the received 22D message, corresponding to state forecasts for physical times tau+6..tau+11. All other entries and receiver pre-state remain unchanged at intervention.",
                continuation="No freezing after intervention. New actions, realized probes, EC, sensory forecasts, recurrent states and queues evolve closed-loop.",
                contrasts=LABELS,
                primary_metric="Mean absolute state-target error across physical states tau+16 through tau+35 (20 points), averaged across episodes within each trained seed; delta=swapped minus original, negative favors swap.",
                secondary_metrics="Squared error in same window; MAE through remaining episode; probe-sign subgroups; time-resolved MAE.",
                cohorts={
                    "figure3": "Exact original 192 episodes per seed, environment seed 93000000+seed",
                    "independent": "1536 fresh episodes per seed: 8 batches of 192, environment seed 94000000+100*seed+batch",
                },
                training_seeds=list(range(1, 11)),
                episodes_ineligible=int((~episodes.eligible).sum()),
                statistics="10 paired seed-level means; pointwise 95% percentile bootstrap intervals (20,000 resamples); two-sided one-sample t tests, Holm-corrected across the four cohort-by-intervention primary contrasts.",
                limitations="One-time six-component interventions, not optimal control. Forward swap is a false forecast in an omitted-probe world. Reciprocal removal tests contribution of this message subset in a genuine-probe world. Delayed action cannot affect the tau+11 event forecast by the swapped message; its first state effect is tau+16. Long-horizon divergence includes endogenous feedback.",
            ),
            indent=2,
        )
    )
    plot(seed, curves, summary)
    print(summary.to_string(index=False), flush=True)


def plot(seed, curves, summary):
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
        left=0.09, right=0.98, bottom=0.15, top=0.86, hspace=0.48, wspace=0.30
    )
    colors = {"figure3": "#007e9c", "independent": "#b85c16"}
    for col, test in enumerate(TESTS):
        ax = axes[0, col]
        for cohort, color in colors.items():
            z = (
                curves[
                    (curves.test == test)
                    & (curves.cohort == cohort)
                    & (curves.group == "all")
                ]
                .groupby("lag")
                .delta_mae.agg(["mean", "std", "count"])
            )
            se = z["std"] / np.sqrt(z["count"])
            ax.plot(
                z.index,
                z["mean"],
                color=color,
                label="Figure 3 episodes"
                if cohort == "figure3"
                else "Independent episodes",
            )
            ax.fill_between(
                z.index, z["mean"] - se, z["mean"] + se, color=color, alpha=0.18
            )
        ax.axhline(0, color=".5", lw=0.8)
        ax.axvline(5, color=".5", ls=":", lw=1)
        ax.axvline(16, color=".3", ls="--", lw=1)
        ax.set(
            xlim=(0, 48),
            xlabel="Steps after selected probe",
            ylabel="Δ absolute tracking error",
            title=LABELS[test],
        )
        ax.legend(fontsize=9, frameon=False)
        ax = axes[1, col]
        for i, (cohort, color) in enumerate(colors.items()):
            v = seed[(seed.test == test) & (seed.cohort == cohort)].delta_mae.to_numpy()
            z = summary[(summary.test == test) & (summary.cohort == cohort)].iloc[0]
            ax.scatter(i + np.linspace(-0.1, 0.1, 10), v, color=color, s=24)
            ax.errorbar(
                i,
                z.delta_mae,
                yerr=[[z.delta_mae - z.ci_low], [z.ci_high - z.delta_mae]],
                fmt="_",
                color="black",
                ms=15,
                capsize=5,
            )
        ax.axhline(0, color=".5", lw=0.8)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Figure 3 episodes", "Independent episodes"],
            xlim=(-0.5, 1.5),
            ylabel="Δ MAE over steps +16…+35",
            title="Closed-loop behavioral effect (10 trained seeds)",
        )
    fig.suptitle(
        "Does a one-time forecast-message swap change subsequent tracking?",
        fontsize=15,
        y=0.96,
    )
    fig.text(
        0.5,
        0.04,
        "Δ = swapped − original: positive means worse tracking. Top bands: ±SEM across seeds; bottom bars: pointwise 95% paired bootstrap CI.\nDotted line: message intervention (+5). Dashed line: first possible state effect (+16). No manuscript changes.",
        ha="center",
        fontsize=9,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"closed_loop_message_swap.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
