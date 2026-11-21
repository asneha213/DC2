"""Recompute every Figure 6 panel for the module-only checkpoint; no paper writes.

Retains published split sizes, temporal windows, fitting and bootstrap methods.
Unavailable innovation/HPC feedback expectation controls are omitted, never imputed.
"""

# Full Figure 6 analysis: collect frozen sessions -> construct predictors ->
# fit raw-proxy diagnostics -> simulate BOLD -> compare full/reduced OLS fits.
# 512 train/192 validation/1,024 test sessions reproduce the saved analysis.
# Validation sessions tune raw-proxy ridge fits only; BOLD uses train and test.
# Bootstrap indices resample complete sessions jointly across comparisons.

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits
from four_module_network import tdas as net
from four_module_network._support import _cost as cost
from four_module_network._support import _bold as bold
from four_module_network._support import _signals as rpe
from four_module_network._support._common import REGIONS
from four_module_network._support._common import PairedRewards
from four_module_network._support._common import fdr

from four_module_network._paths import ROOT

SOURCE = ROOT / "results_four_module_hpc_module_only_seed18"
OUT = SOURCE / "manuscript_replication/figure6_analysis_centered"
SPLITS = [("train", 512, 910021), ("validation", 192, 920021), ("test", 1024, 930021)]
PROXIES = ["updating", "activity"]
SIGNALS = [
    "event_outcome",
    "physical_velocity",
    "physical_magnitude",
    "reward_proximity",
]


# Record hidden-state proxies and environmental events from a frozen model.
# Always remove hooks and restore the original environment after collection.
@torch.no_grad()
def collect(models, n, seed):
    cfg, rep, bg, motor = models
    recorder = cost.Recorder(models)
    recorder.layout["VIS"] = recorder.layout["VIS"][
        :-1
    ]  # This VIS has no innovation input.
    visual = []
    steps = []
    hook = rep.vis_rnn.register_forward_pre_hook(
        lambda cell, args: visual.append(args[0][:, :34].numpy().copy())
    )
    original = net.VariableGainCorridor

    def factory(number, config, unused_seed):
        env = original(number, config, seed)
        env.reward_rng = PairedRewards(number, seed)
        old = env.step

        def step(command):
            result = old(command)
            steps.append(result[3])
            return result

        env.step = step
        return env

    oldn = cfg.eval_episodes
    cfg.eval_episodes = n
    net.VariableGainCorridor = factory
    try:
        ev = net.evaluate(rep, bg, motor, cfg)
    finally:
        net.VariableGainCorridor = original
        cfg.eval_episodes = oldn
        recorder.close()
        hook.remove()
    ev["visual"] = np.stack(visual, 1)
    for name, key in [
        ("applied_velocity", "applied_action"),
        ("crossing", "reward_site_crossing"),
        ("delivered", "reward_event"),
    ]:
        ev[name] = np.stack([s[key] for s in steps], 1)
    ev["bg_prob"] = ev["bg_events"]
    ev["bg_tag"] = ev["bg_reward_tag"]
    ev["forecast_VIS"] = (
        rep.vis_head(torch.from_numpy(ev["VIS"]))
        .reshape(n, cfg.horizon, len(cfg.visual_horizons), 34)[
            :, :, cfg.visual_horizons.index(5)
        ]
        .numpy()
    )
    ev["sensory"] = rep.sensory_message(torch.from_numpy(ev["visual"])).numpy()
    for r in REGIONS:
        for metric in cost.CORE:
            ev[r + "__" + metric] = np.stack(recorder.data[r + "__" + metric], 1)
    return ev, dict(gru_reconstruction_max_error=recorder.max_reconstruction_error)


# Return design values, column names, per-signal controls and diagnostic events.
# Environmental outcome/opportunity explicitly override the BG-clock diagnostics.
def design(ev, cfg):
    x, _, names = bold.neural(ev)
    fields = {k: x[..., j] for j, k in enumerate(names)}
    rs, events = rpe.signals(ev, cfg)
    fields.update({k: z[:, 20:] for k, z in rs.items()})
    visual = ev["visual"][..., :32].astype(float)
    physical = cost.difference(ev["distance"].astype(float))
    vp = cost.lag(ev["forecast_VIS"][..., :32].astype(float), 5)
    rms = lambda z: np.sqrt(np.mean(z * z, axis=-1))
    extra = dict(
        physical_velocity=physical,
        stimulus_rms=rms(visual),
        sensory_rms=rms(ev["sensory"]),
        vis_forecast_rms=rms(vp),
        vis_forecast_error_rms=rms(visual - vp),
    )
    for label, z in [
        ("issued", ev["action"]),
        ("applied", ev["applied_velocity"]),
        ("physical", physical),
    ]:
        dz = cost.difference(z.astype(float))
        extra[label + "_signed"] = dz
        extra[label + "_magnitude"] = abs(dz)
    assert np.allclose(
        ev["applied_velocity"][:, 20:], ev["action"][:, 17:-3], atol=1e-7
    )
    fields.update({k: z[:, 20:] for k, z in extra.items()})
    for label, z in [
        ("visual", visual),
        ("visual_change", cost.difference(visual)),
        ("visual_abs_change", abs(cost.difference(visual))),
    ]:
        fields.update({label + str(j): z[:, 20:, j] for j in range(32)})
    # Environmental timing for outcome and proximity; retain the original
    # BG-clock opportunity control for the two physical-velocity comparisons.
    environmental_opportunity = cost.lag(ev["crossing"], 1)
    fields["environment_opportunity"] = environmental_opportunity[:, 20:]
    fields["event_outcome"] = cost.lag(ev["delivered"], 1)[:, 20:]
    fields["reward_proximity"] = np.remainder(
        cfg.reward_pos - ev["pos"], cfg.corridor_len + cfg.blank_length_cm
    )[:, 20:]
    outcome = [
        "task_box",
        "issued_command",
        "applied_command",
        "sensory_change",
        "blank",
        "gain",
        "environment_opportunity",
    ]
    outcome += [k for k in fields if k.startswith("position_")]
    motorcommon = names + [
        "physical_velocity",
        "stimulus_rms",
        "sensory_rms",
        "vis_forecast_rms",
    ]
    motorcommon += [
        label + str(j)
        for label in ["visual", "visual_change", "visual_abs_change"]
        for j in range(32)
    ]
    change = motorcommon + ["physical_signed", "vis_forecast_error_rms"]
    motorchanges = [
        "issued_signed",
        "issued_magnitude",
        "applied_signed",
        "applied_magnitude",
        "physical_signed",
        "physical_magnitude",
    ]
    specs = dict(
        event_outcome=outcome,
        physical_magnitude=change,
        physical_velocity=[k for k in change if k != "physical_velocity"]
        + ["physical_magnitude"],
        reward_proximity=motorcommon + motorchanges + ["environment_opportunity"],
    )
    for signal, controls in specs.items():
        assert signal not in controls and len(controls) == len(set(controls))
    return np.stack(list(fields.values()), -1), list(fields), specs, events


def fit_bold(data, names, specs, *, corrected=True, network_seed=None, noise_sd=0.5):
    z, diagnostics = bold.prepare(
        data, corrected=corrected, network_seed=network_seed, noise_sd=noise_sd
    )
    bold.SOURCES = [r + "__" + p for p in PROXIES for r in REGIONS]
    boot = np.random.default_rng(110921).integers(
        0, len(data["test"][0]), (2000, len(data["test"][0]))
    )
    records = []
    for signal in SIGNALS:
        rr = bold.assess(
            *z["train"],
            *z["test"],
            [names.index(k) for k in specs[signal] if not corrected or k != "task_box"],
            names.index(signal),
            boot,
            centered_denominator=corrected,
        )
        for r in rr:
            region, proxy = r["source"].split("__")
            r.update(
                region=region,
                proxy=proxy,
                signal=signal,
                n_episodes=len(data["test"][0]),
            )
            if (
                np.ptp(data["train"][0][..., names.index(signal)]) == 0
                or np.ptp(data["test"][0][..., names.index(signal)]) == 0
            ):
                for key in ["incremental_r2", "ci_low", "ci_high", "p"]:
                    r[key] = np.nan
                r["status"] = "Unavailable: constant task variable"
        records += rr
        print("BOLD", signal, "fitted", flush=True)
    # Correct one joint family: 4 signals × 4 regions × 2 generating proxies.
    df = pd.DataFrame(records)
    df["q"] = fdr(df.p.fillna(1.0))
    df.loc[df.p.isna(), "q"] = np.nan
    assert len(df) == 32
    return df, diagnostics


def main(*, corrected=True):
    global net
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    saved = torch.load(SOURCE / "checkpoint.pt", map_location="cpu", weights_only=False)
    if saved.get("training_signature", {}).get("hpc_input_ablation"):
        from four_module_network._support.hpc_input_ablation import training_runtime

        net = training_runtime(saved["training_signature"]["hpc_input_ablation"])
    cfg = net.config_from_checkpoint(saved)
    assert net._cache_matches(saved, cfg)
    net.DEVICE = torch.device("cpu")
    net.VIS_W, net.VIS_B = net.make_visual_detector_bank(cfg)
    net.set_seed(cfg.seed)
    rep = net.PredictiveVisHpc(cfg, 34)
    bg = net.BasalGanglia(cfg)
    motor = net.MotorPolicy(cfg, 34)
    for model, key in [(rep, "representation"), (bg, "bg"), (motor, "motor")]:
        model.load_state_dict(saved[key + "_state_dict"])
        model.eval()
        model.requires_grad_(False)
    data = {}
    checks = {}
    splits = [
        (s, n, bold.stream_seed(cfg.seed, i + 1) if corrected else seed)
        for i, (s, n, seed) in enumerate(SPLITS)
    ]
    for split, n, seed in splits:
        ev, checks[split] = collect((cfg, rep, bg, motor), n, seed)
        x, names, specs, events = design(ev, cfg)
        y = np.stack([ev[r + "__" + p] for p in PROXIES for r in REGIONS], -1)[
            :, 20:
        ].astype(float)
        data[split] = (x, y)
        events.to_csv(OUT / f"{split}_bg_clock_events.csv", index=False)
        checks[split]["environment_opportunities"] = int(
            x[..., names.index("environment_opportunity")].sum()
        )
        del ev
        print(split, "collected", flush=True)
    xt, yt = data["train"]
    xv, yv = data["validation"]
    xs, ys = data["test"]
    boot = np.random.default_rng(111109).integers(0, len(xs), (3000, len(xs)))
    rows = []
    fits = {}
    for signal in SIGNALS:
        cols = [names.index(k) for k in specs[signal]]
        idx = names.index(signal)
        for pi, proxy in enumerate(PROXIES):
            sl = slice(pi * 4, (pi + 1) * 4)
            tr = yt[..., sl]
            va = yv[..., sl]
            te = ys[..., sl]
            errs = []
            fm = []
            for cc in [cols, cols + [idx]]:
                fit = cost.fit_model(
                    xt.reshape(-1, len(names)),
                    tr.reshape(-1, 4),
                    xv.reshape(-1, len(names)),
                    va.reshape(-1, 4),
                    cc,
                )
                pred = cost.predict(fit, xs.reshape(-1, len(names)), cc).reshape(
                    te.shape
                )
                errs.append(((te - pred) ** 2).mean(1))
                fm.append(fit[-1])
            den = ((te - te.mean((0, 1))) ** 2).mean((0, 1))
            g = (errs[0] - errs[1]) / den
            fits[proxy + "__" + signal] = fm
            np.savez_compressed(
                OUT / f"{proxy}_{signal}_episode_gains.npz", gains=g, regions=REGIONS
            )
            for j, r in enumerate(REGIONS):
                lo, hi = np.quantile(g[:, j][boot].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        proxy=proxy,
                        condition="intact",
                        region=r,
                        signal=signal,
                        incremental_r2=g[:, j].mean(),
                        ci_low=lo,
                        ci_high=hi,
                        p=ttest_1samp(g[:, j], 0).pvalue,
                        n_episodes=len(xs),
                    )
                )
            print("raw", proxy, signal, "fitted", flush=True)
    for proxy in PROXIES:
        df = pd.DataFrame([r for r in rows if r["proxy"] == proxy])
        df["q"] = fdr(df.p.fillna(1.0))
        assert len(df) == 16
        df.to_csv(OUT / f"{proxy}_associations.csv", index=False)
    df, bold_diagnostics = fit_bold(
        data,
        names,
        specs,
        corrected=corrected,
        network_seed=cfg.seed if corrected else None,
    )
    df.to_csv(OUT / "bold_associations.csv", index=False)
    meta = dict(
        checkpoint=str(SOURCE / "checkpoint.pt"),
        checkpoint_sha256=hashlib.sha256(
            (SOURCE / "checkpoint.pt").read_bytes()
        ).hexdigest(),
        model_script=net.__file__,
        splits=splits,
        bold_diagnostics=bold_diagnostics,
        controls=specs,
        verification=checks,
        fits=fits,
        omitted_unavailable_controls=[
            "selected_expectation_rms",
            "hpc_forecast_rms",
            "innovation_rms",
            "hpc_forecast_error_rms",
        ],
        raw="steps20–179; train-only scaling, validation-selected ridge;3000 paired whole-session bootstrap;BH16 tests per proxy",
        bold="HRF dt=.25 shape6, TR1s; AR1 rho=.4 noiseSD=.5 before final detrending; OLS;2000 whole-session bootstrap;BH32 tests; see bold_diagnostics for normalization",
        interpretation="All four task comparisons refit on the new model. Unavailable innovation and HPC feedback forecast controls omitted. Conditional associations from one checkpoint; not direct model/module difference tests.",
    )
    (OUT / "methods.json").write_text(json.dumps(meta, indent=2))
    print("Figure 6 analysis complete", flush=True)
