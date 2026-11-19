"""Acute pathway silencing with autonomous behavior and condition-specific decoding."""

import argparse
from dataclasses import replace
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits
from .hpc_input_ablation import training_runtime
from . import position_communication as pos
from . import reward_distance_communication as reward
from .vis_cross_gain_lesion import samples

ROOT = Path(__file__).resolve().parents[1]
PATHS = list(dict.fromkeys(pos.PATHS + reward.PATHS))


def collect(m, nets, c, path=None, identity=False):
    """Evaluate autonomous behavior with one pathway silenced by a temporary hook.

    Learned messages are zeroed before their delay queue; efference copies are
    zeroed at the receiver. Identity hooks verify timing without changing values.
    Actions remain free to affect later observations; this is not replay.
    """
    rep, bg, motor = nets
    heads = {
        "HPC_to_VIS": rep.h_to_v,
        "VIS_to_HPC": rep.v_to_h,
        "HPC_to_BG": rep.h_to_bg,
        "VIS_to_BG": rep.v_to_bg,
        "BG_to_MOTOR": bg.to_motor,
        "HPC_to_MOTOR": rep.h_to_motor,
        "VIS_to_MOTOR": rep.v_to_motor,
    }
    calls = 0
    handle = None
    records = []
    original = m.VariableGainCorridor

    class Recorder(original):
        def step(self, action):
            obs, r, done, info = super().step(action)
            records.append((r.copy(), info))
            return obs, r, done, info

    def head_hook(module, args, out):
        nonlocal calls
        calls += 1
        return out if identity else torch.zeros_like(out)

    def ec_hook(module, args):
        nonlocal calls
        calls += 1
        x, h = args
        if identity:
            return args
        x = x.clone()
        index = rep.visual_dim if path == "MOTOR_to_VIS" else 0
        x[:, index : index + 1] = 0
        return x, h

    try:
        if path in heads:
            handle = heads[path].register_forward_hook(head_hook)
        elif path:
            module = rep.vis_rnn if path == "MOTOR_to_VIS" else rep.hpc_rnn
            handle = module.register_forward_pre_hook(ec_hook)
        m.VariableGainCorridor = Recorder
        ev = m.evaluate(*nets, c)
    finally:
        # Restore shared runtime state even if evaluation fails mid-session.
        m.VariableGainCorridor = original
        if handle:
            handle.remove()
    assert calls == (c.horizon if path else 0), (path, calls)
    behavior = {
        "task_return": float(np.stack([r for r, i in records]).sum(0).mean()),
        "completion": float(records[-1][1]["end_crossed"].mean()),
        "distance_cm": float(records[-1][1]["distance"].mean()),
        "mean_command": float(ev["action"].mean()),
    }
    data = {
        "distance": ev["distance"],
        "gain": ev["gain"],
        "reward_tag": ev["vis_reward_tag"],
    }
    return ev, data, behavior


def run(seed, out, episodes):
    folder = out / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        metadata = json.loads((folder / "complete.json").read_text())
        # Existing manuscript caches predate the explicit episode-count field.
        # Their documented evaluation count is 600; never relabel a cached run.
        if metadata.get("episodes", 600) != episodes:
            raise ValueError(
                "Cached session count differs; use a fresh --out directory"
            )
        return
    checkpoint = (
        ROOT
        / f"artifacts/hpc_learned_only_delay1_sensory3_bg_unmasked_updates1600/seed_{seed}/update_1600/checkpoint.pt"
    )
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    m = training_runtime("learned_only")
    m.DEVICE = torch.device("cpu")
    c = m.config_from_checkpoint(ck)
    assert m._cache_matches(ck, c) and not c.lesion_hpc and c.sensory_delay == 3
    c = replace(c, eval_episodes=episodes)
    m.set_seed(seed + 200000)
    m.VIS_W, m.VIS_B = m.make_visual_detector_bank(c)
    nets = [
        m.PredictiveVisHpc(c, c.n_visual_feature_units + 2),
        m.BasalGanglia(c),
        m.MotorPolicy(c, c.n_visual_feature_units + 2),
    ]
    for net, key in zip(nets, ["representation", "bg", "motor"]):
        net.load_state_dict(ck[key + "_state_dict"])
        net.eval().requires_grad_(False)
    before = [[p.clone() for p in net.parameters()] for net in nets]
    base, data, behavior = collect(m, nets, c)
    if seed == 18:
        for path in PATHS:
            sham, _, _ = collect(m, nets, c, path, identity=True)
            for key in ["action", "distance", *pos.REGIONS]:
                np.testing.assert_array_equal(base[key], sham[key])
        del sham
    train = pos.split(data["gain"][:, 0], np.random.default_rng(seed + 600000))
    rows = []
    beh = []
    checks = []
    sessions = {}
    designs = {}
    coverage = []
    for condition in ["intact", *PATHS]:
        if condition == "intact":
            ev, ds, b = base, data, behavior
        else:
            ev, ds, b = collect(m, nets, c, condition)
        np.testing.assert_array_equal(ds["gain"], data["gain"])
        sessions[condition] = {r: ev[r] for r in pos.REGIONS}
        # Position sampling is the expensive scan: compute it once per rollout
        # and share it between position and first-approach reward-distance fits.
        (sample_ep, sample_t, sample_bins), phase = samples(ds["distance"], c)
        for panel, module, conditions in [
            ("b", pos, pos.PATHS),
            ("c", reward, reward.PATHS),
        ]:
            if condition != "intact" and condition not in conditions:
                continue
            ep, t, bins = sample_ep, sample_t, sample_bins
            if panel == "c":
                keep = ds["distance"][ep, t] < c.reward_pos
                ep, t, bins = ep[keep], t[keep], bins[keep]
            y = phase[ep, t].astype(float)
            if panel == "c":
                y = np.column_stack([c.reward_pos - y, y])
            g = ds["gain"][ep, 0]
            groups = {"low": g < 0.85, "high": g >= 1.15}
            support = set(np.unique(bins))
            for mask in groups.values():
                support &= set(bins[mask & train[ep]])
                support &= set(bins[mask & ~train[ep]])
            designs[panel, condition] = (ep, t, bins, y, groups, support)
        beh.append(dict(seed=seed, condition=condition, **b))
        checks.append(
            dict(
                condition=condition,
                max_distance_change=float(abs(ev["distance"] - base["distance"]).max()),
                max_action_change=float(abs(ev["action"] - base["action"]).max()),
                **{
                    f"{r}_max_change": float(abs(ev[r] - base[r]).max())
                    for r in pos.REGIONS
                },
            )
        )
        print(seed, condition, b["task_return"], flush=True)
    for panel, module, conditions in [
        ("b", pos, pos.PATHS),
        ("c", reward, reward.PATHS),
    ]:
        conditions = ["intact", *conditions]
        common = sorted(set.intersection(*(designs[panel, k][-1] for k in conditions)))
        assert len(common) >= 10, (
            f"Insufficient common spatial coverage: {seed}, {panel}, {common}"
        )
        coverage.append(
            dict(panel=panel, bins=list(map(int, common)), n_bins=len(common))
        )
        for condition in conditions:
            ep, t, bins, y, groups, _ = designs[panel, condition]
            chosen = {k: [] for k in groups}
            tests = {}
            rng = np.random.default_rng(seed + 620000)
            for b in common:
                ids = {
                    k: np.where(train[ep] & mask & (bins == b))[0]
                    for k, mask in groups.items()
                }
                n = min(map(len, ids.values()))
                for k in chosen:
                    chosen[k].extend(rng.choice(ids[k], n, replace=False))
            for k in groups:
                chosen[k] = np.asarray(chosen[k], int)
                tests[k] = np.where(~train[ep] & groups[k] & np.isin(bins, common))[0]
            design = ep, t, bins, y, chosen, tests
            decoded, _ = module.decode(sessions[condition], design)
            rows.extend(
                dict(seed=seed, condition=condition, panel=panel, **r) for r in decoded
            )
    (folder / "spatial_coverage.json").write_text(json.dumps(coverage))
    for net, old in zip(nets, before):
        for p, v in zip(net.parameters(), old):
            assert torch.equal(p, v)
    pd.DataFrame(rows).to_csv(folder / "scores.csv", index=False)
    pd.DataFrame(beh).to_csv(folder / "behavior.csv", index=False)
    pd.DataFrame(checks).to_csv(folder / "validation.csv", index=False)
    (folder / "complete.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
                "weights_unchanged": True,
                "identity_all_pathways_exact": seed == 18,
                "episodes": episodes,
            }
        )
    )


def aggregate(out):
    raw = pd.concat(
        [pd.read_csv(p) for p in sorted(out.glob("seed_*/scores.csv"))],
        ignore_index=True,
    )
    displayed = raw[
        ((raw.panel == "b") & (raw.metric == "within_gain"))
        | ((raw.panel == "c") & (raw.target == "reward_distance"))
    ]
    scores = (
        displayed.groupby(["seed", "panel", "condition", "region"])
        .rmse_cm.mean()
        .reset_index()
    )
    scores.to_csv(out / "seed_scores.csv", index=False)
    rows = []
    for (panel, condition, region), d in scores[scores.condition != "intact"].groupby(
        ["panel", "condition", "region"]
    ):
        baseline = (
            scores[
                (scores.panel == panel)
                & (scores.condition == "intact")
                & (scores.region == region)
            ]
            .set_index("seed")
            .rmse_cm
        )
        delta = d.set_index("seed").rmse_cm - baseline
        p = stats.ttest_1samp(delta, 0).pvalue if np.max(abs(delta)) > 1e-10 else 1.0
        rows.append(
            dict(
                panel=panel,
                condition=condition,
                region=region,
                n_seeds=len(delta),
                delta_cm=delta.mean(),
                p=p,
            )
        )
    summary = pd.DataFrame(rows)
    for panel in ["b", "c"]:
        mask = summary.panel == panel
        summary.loc[mask, "p_holm"] = pos.holm(summary.loc[mask, "p"])
    summary.to_csv(out / "paired_summary.csv", index=False)
    pd.concat([pd.read_csv(p) for p in out.glob("seed_*/behavior.csv")]).to_csv(
        out / "behavior_seed_scores.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(18, 28)))
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "artifacts/four_module_network/closed_loop_pathway_silencing_common_support_sensory3_10seeds",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Summarize saved per-seed scores without evaluation",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.aggregate_only:
        aggregate(out)
        return
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                seeds=args.seeds,
                sessions=args.episodes,
                method="Acute zeroing of one communication pathway in frozen intact networks. Native evaluate controls environment; no trajectory replay. Learned heads zeroed before native transport; motor efference copy zeroed at receiving input after native transport. VIS-to-BG preserves native reward tags and outcomes. No retraining.",
                decoding="Refitted condition-specific decoders and samples; same gain-stratified whole-session splits, 2.5cm position bins and equal-bin MSE. Within each seed/panel restrict all conditions to common bins with fitting and test support in both low and high gain. Position within-gain and pre-first-crossing reward distance; average low/high gains within seed.",
                inference="Paired two-sided t tests across ten seeds; Holm families: all 16 position and all 20 reward-distance module/pathway comparisons, including HPC-to-MOTOR. No donor assignments or fixed decoders.",
            ),
            indent=2,
        )
    )
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            run(seed, out, args.episodes)
        aggregate(out)


if __name__ == "__main__":
    main()
