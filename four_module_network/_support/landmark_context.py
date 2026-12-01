"""Same A50 target after familiar AB or swapped BA prefix; frozen paired replay.
Run from repository: python -m four_module_network._support.landmark_context
"""

from pathlib import Path
from dataclasses import replace
import argparse, json, hashlib
import numpy as np
import pandas as pd
import torch
from scipy.signal import fftconvolve
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits
from four_module_network._support import landmark_surprise as base
from four_module_network._support._common import REGIONS
from four_module_network._support._common import fdr
from four_module_network._support._bold import hrf
from four_module_network._support._bold import landmark_scale

LEGACY_OUT = (
    base.ROOT / "artifacts/four_module_network/landmark_context_sensory3_30seeds"
)
OUT = LEGACY_OUT.with_name(LEGACY_OUT.name + "_centered")
OFF = np.arange(-16, 81)
DT = 0.25
PLAN = dict(
    prefix="normal A10-B30 versus swapped B10-A30, only before physical position35 on first lap",
    target="A50 in identical original scene; visual input identical from position35 onward",
    assignment="20% Bernoulli first passes; same assignment as prior insertion experiment",
    replay="all issued commands, movement, reward draws and noise fixed to autonomous intact reference; hidden states evolve freely; altered MOTOR outputs do not drive environment",
    alignment="first reference observation at position>=50 plus sensory delay3; this is target crossing, not visual onset",
    primary="post-target neural contribution to BOLD: set paired neural-proxy difference before target to zero, then HRF-convolve; mean4<=seconds<12; normalize by normal-run full BOLD SD",
    full_bold="ordinary HRF-convolved paired difference, including pretarget carryover; same4:12 window; separately labeled",
    secondary="raw activity/updating, hidden-state RMS difference, VIS5-step prediction MSE and HPC successor TD consistency residual, mean0:4 seconds",
    correction="BH across26 signed scalar tests: 8 post-target BOLD,8 full BOLD,8 raw proxy,2 prediction diagnostics; nonnegative state-distance is descriptive only",
    inference="30 seed means; paired bootstrap10000; two-sided one-sample t-test; descriptive pointwise curves",
    caveat="exploratory context dependence; preceding sensory inputs and state histories differ. Target-input equality does not isolate a uniquely hippocampal memory or expectation computation. Post-target-only BOLD is a synthetic decomposition, not total observable BOLD.",
)


@torch.no_grad()
def replay(net, cfg, models, seed, selected, normal, changed):
    original_env = net.VariableGainCorridor
    original_scene = net.visual_scene
    original_squash = net.squash_velocity
    alt = replace(cfg, A_positions=(30.0, 50.0, 90.0), B_positions=(10.0, 70.0))
    counter = [0]

    def squash(mean, config):
        t = counter[0]
        counter[0] += 1
        return torch.from_numpy(normal["action"][:, t].copy())[:, None]

    class ContextEnvironment(original_env):
        def observe(self):
            def scene(pos, config, rng=None):
                clean = original_scene(pos, config, None)
                if changed:
                    altered = original_scene(pos, alt, None)
                    use = selected & (self.lap_count == 0) & (self.pos < 35)
                    clean[use] = altered[use]
                if rng is not None and config.visual_noise > 0:
                    noise = rng.normal(
                        0, config.visual_noise, size=clean[:, :32].shape
                    ).astype(np.float32)
                    clean[:, :32] = np.clip(clean[:, :32] + noise, 0, None)
                return clean

            net.visual_scene = scene
            try:
                return super().observe()
            finally:
                net.visual_scene = original_scene

    net.VariableGainCorridor = ContextEnvironment
    net.squash_velocity = squash
    try:
        ev = base.collect(net, cfg, models, seed, selected, "normal")
    finally:
        net.VariableGainCorridor = original_env
        net.squash_velocity = original_squash
        net.visual_scene = original_scene
    assert counter[0] == base.T
    return ev


def run_seed(seed, *, corrected=True, eval_seed=None, assignment_seed=None):
    eval_seed = 810000 + seed if eval_seed is None else eval_seed
    assignment_seed = 910000 + seed if assignment_seed is None else assignment_seed
    folder = OUT / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    ck = base.SOURCE / f"seed_{seed}/update_{base.UPDATES}/checkpoint.pt"
    identity = dict(
        checkpoint=hashlib.sha256(ck.read_bytes()).hexdigest(),
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        plan=PLAN,
        normalization="centered_reference_startup_excluded" if corrected else "legacy",
        bold_helper=hashlib.sha256(Path(__file__).with_name("_bold.py").read_bytes()).hexdigest(),
        eval_seed=eval_seed,
        assignment_seed=assignment_seed,
    )
    if (folder / "complete.json").exists() and json.loads(
        (folder / "complete.json").read_text()
    ) == identity:
        return
    net, cfg, models, ck = base.load(seed)
    selected = np.random.default_rng(assignment_seed).random(base.N) < 0.2
    normal = base.collect(net, cfg, models, eval_seed, selected, "normal")
    same = replay(net, cfg, models, eval_seed, selected, normal, False)
    for k in ["visual", "pos", "action", "reward", *REGIONS]:
        assert np.array_equal(same[k], normal[k]), ("identity replay", k)
    del same
    altered = replay(net, cfg, models, eval_seed, selected, normal, True)
    for k in ["pos", "action", "reward", "speed", "gain"]:
        assert np.array_equal(altered[k], normal[k]), ("fixed trajectory", k)
    for k in ["visual", *REGIONS]:
        assert np.array_equal(altered[k][~selected], normal[k][~selected]), (
            "unselected",
            k,
        )
    crossed = normal["distance"] >= 50
    onset = crossed.argmax(1) + cfg.sensory_delay
    common = (normal["distance"] >= 35).argmax(1) + cfg.sensory_delay
    ids = np.flatnonzero(
        selected & crossed.any(1) & (onset >= 16) & (onset + 80 < base.T)
    )
    assert len(ids) > 30
    for i in ids:
        assert np.array_equal(
            altered["visual"][i, common[i] :], normal["visual"][i, common[i] :]
        )
    assert np.min(onset[ids] - common[ids]) >= cfg.D_vh
    for ev in [normal, altered]:
        base.diagnostics(ev, models[0], cfg)
        base.bold(ev)
    rows = []
    curves = []
    sessions = []
    ix = onset[ids, None] + OFF[None, :]

    def save(region, metric, delta, window):
        assert np.isfinite(delta).all()
        mean = delta[:, (OFF >= window[0]) & (OFF < window[1])].mean(1)
        rows.append(
            dict(
                seed=seed,
                region=region,
                metric=metric,
                value=mean.mean(),
                n_events=len(ids),
            )
        )
        curves.extend(
            dict(seed=seed, region=region, metric=metric, seconds=t * DT, value=v)
            for t, v in zip(OFF, delta.mean(0))
        )
        sessions.extend(
            dict(seed=seed, session=int(i), region=region, metric=metric, value=v)
            for i, v in zip(ids, mean)
        )

    for r in REGIONS:
        for proxy in ["activity", "updating"]:
            k = r + "_" + proxy
            raw = altered[k] - normal[k]
            save(r, proxy, raw[ids[:, None], ix], (0, 16))
            scale = (
                landmark_scale(normal[k])
                if corrected
                else normal[k + "_bold"][:, 20:180].std()
            )
            assert scale > 0
            full = (altered[k + "_bold"] - normal[k + "_bold"]) / scale
            save(r, "full_bold_" + proxy, full[ids[:, None], ix], (16, 48))
            post = raw.copy()
            post[np.arange(base.T)[None, :] < onset[:, None]] = 0
            post = (
                fftconvolve(post.astype(float), hrf(DT)[None, :], mode="full", axes=1)[
                    :, : base.T
                ]
                / scale
            )
            save(r, "post_bold_" + proxy, post[ids[:, None], ix], (16, 48))
        state = np.sqrt(np.mean((altered[r] - normal[r]) ** 2, -1))
        save(r, "state_distance", state[ids[:, None], ix], (0, 16))
    for r, key in [("VIS", "vis_error"), ("HPC", "hpc_error")]:
        save(
            r,
            "prediction_error",
            (altered[key] - normal[key])[ids[:, None], ix],
            (0, 16),
        )
    pd.DataFrame(rows).to_csv(folder / "scores.csv", index=False)
    pd.DataFrame(curves).to_csv(folder / "curves.csv", index=False)
    pd.DataFrame(sessions).to_csv(folder / "sessions.csv", index=False)
    (folder / "verification.json").write_text(
        json.dumps(
            dict(
                assigned=int(selected.sum()),
                eligible=len(ids),
                identity_replay_exact=True,
                trajectory_reward_exact=True,
                target_inputs_exact=True,
                min_identical_input_steps_before_target=int(
                    np.min(onset[ids] - common[ids])
                ),
                max_identical_input_steps_before_target=int(
                    np.max(onset[ids] - common[ids])
                ),
            ),
            indent=2,
        )
    )
    (folder / "complete.json").write_text(json.dumps(identity, indent=2))
    print(seed, len(ids), "matched targets; checks passed", flush=True)


def aggregate(seeds):
    out = OUT / "figures"
    out.mkdir(exist_ok=True)
    scores = pd.concat([pd.read_csv(OUT / f"seed_{s}/scores.csv") for s in seeds])
    curves = pd.concat([pd.read_csv(OUT / f"seed_{s}/curves.csv") for s in seeds])
    scores.to_csv(out / "seed_scores.csv", index=False)
    draws = np.random.default_rng(7114).integers(0, len(seeds), (10000, len(seeds)))

    def stats(v):
        lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
        return v.mean(), lo, hi

    rows = []
    for key, g in scores.groupby(["region", "metric"], sort=False):
        v = g.set_index("seed").loc[seeds, "value"].to_numpy()
        mean, lo, hi = stats(v)
        p = (
            np.nan
            if key[1] == "state_distance"
            else (1 if np.all(v == 0) else ttest_1samp(v, 0).pvalue)
        )
        rows.append(
            dict(
                region=key[0],
                metric=key[1],
                mean=mean,
                ci_low=lo,
                ci_high=hi,
                p=p,
                n_seeds=len(seeds),
            )
        )
    summary = pd.DataFrame(rows)
    assert len(summary) == 30
    summary["q"] = np.nan
    valid = summary.p.notna()
    assert valid.sum() == 26
    summary.loc[valid, "q"] = fdr(summary.loc[valid, "p"])
    summary.to_csv(out / "summary.csv", index=False)
    rows = []
    for key, g in curves.groupby(["region", "metric", "seconds"], sort=False):
        mean, lo, hi = stats(g.set_index("seed").loc[seeds, "value"].to_numpy())
        rows.append(
            dict(
                region=key[0],
                metric=key[1],
                seconds=key[2],
                mean=mean,
                ci_low=lo,
                ci_high=hi,
            )
        )
    c = pd.DataFrame(rows)
    c.to_csv(out / "curves_summary.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    colors = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    fig.subplots_adjust(
        left=0.07, right=0.99, bottom=0.13, top=0.83, wspace=0.4, hspace=0.60
    )
    for row, proxy in enumerate(["activity", "updating"]):
        for col, (r, color) in enumerate(zip(REGIONS, colors)):
            ax = axes[row, col]
            for prefix, style, label in [
                ("post_bold_", "-", "Post-target contribution"),
                ("full_bold_", "--", "Full response (includes history)"),
            ]:
                metric = prefix + proxy
                d = c.query("region==@r and metric==@metric")
                ax.plot(d.seconds, d["mean"], ls=style, color=color, label=label)
                if prefix == "post_bold_":
                    ax.fill_between(
                        d.seconds, d.ci_low, d.ci_high, color=color, alpha=0.18
                    )
            metric = "post_bold_" + proxy
            q = summary.query("region==@r and metric==@metric").q.iloc[0]
            ax.set_title(f"{r}: {proxy}\nPost-target q={q:.3g}")
            ax.axvline(0, color="gray", ls=":", lw=0.8)
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_xlabel("Seconds from target reaching VIS")
            ax.set_xlim(-4, 20)
            if col == 0:
                ax.set_ylabel("Altered − familiar context\n(normal-run BOLD SD)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"Same A landmark after A–B versus B–A context • {len(seeds)} frozen networks\nIdentical movement, motor commands, reward and target input; 20% altered first passes",
        fontsize=15,
    )
    fig.text(
        0.07,
        0.035,
        "Solid: BOLD contribution generated by neural differences at/after the target; dashed: full BOLD including earlier history.\nShading: 95% across-seed bootstrap intervals. Tests: predefined 4–12 s window; BH across 26 signed comparisons. Positive = larger proxy-derived response.",
        fontsize=10,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out / f"context_bold.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    fig.subplots_adjust(
        left=0.07, right=0.99, bottom=0.13, top=0.83, wspace=0.4, hspace=0.60
    )
    for row, metric in enumerate(["activity", "updating"]):
        for col, (r, color) in enumerate(zip(REGIONS, colors)):
            ax = axes[row, col]
            d = c.query("region==@r and metric==@metric and seconds<=8")
            q = summary.query("region==@r and metric==@metric").q.iloc[0]
            ax.plot(d.seconds, d["mean"], color=color)
            ax.fill_between(d.seconds, d.ci_low, d.ci_high, color=color, alpha=0.18)
            ax.axvline(0, color="gray", ls=":")
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title(f"{r}: {metric}\nq={q:.3g}")
            ax.set_xlabel("Seconds from target reaching VIS")
            if col == 0:
                ax.set_ylabel(
                    "Altered − familiar context\n(mean-square proxy difference)"
                )
    fig.suptitle(
        f"Same target, different history: raw neural responses • {len(seeds)} seeds\nCurrent sensory input and movement are matched; earlier internal states can differ",
        fontsize=15,
    )
    fig.text(
        0.07,
        0.035,
        "Tests: predefined 0–4 s window, BH across 26 signed comparisons. Shading: 95% across-seed bootstrap intervals.\nA difference at time zero may be inherited from the preceding context; it is not necessarily a new target-evoked response.",
        fontsize=10,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out / f"context_neural.{ext}", dpi=180)
    plt.close(fig)
    (out / "methods.json").write_text(
        json.dumps(dict(seeds=seeds, plan=PLAN, bootstrap=10000), indent=2)
    )
    print(summary.to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(18, 48)))
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not a.plot_only:
            for s in a.seeds:
                run_seed(s)
        if len(a.seeds) > 1:
            aggregate(a.seeds)


if __name__ == "__main__":
    main()
