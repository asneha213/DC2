"""Full sampling, decoding and selectivity reproduction for Figure 5a,b."""

# Figure 5a–b analysis coordinator. decoding samples frozen networks and fits
# held-out decoders; selectivity tests unit associations; summarize_* aggregates
# results across the trained seed cohort. selectivity_all dispatches independent
# seed/condition jobs. Whole episodes, not correlated frames, define CV groups.

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from two_module_network._paths import REGIMES
from two_module_network._paths import checkpoint_path
from two_module_network._support._evaluation import restore
from two_module_network._support._evaluation import rollout
from two_module_network._support._evaluation import decode
from two_module_network._support._evaluation import digest
from two_module_network._support._evaluation import VARIABLES
from two_module_network._support import _statistics as stats
from two_module_network._support._selectivity import CLASSES
from two_module_network._support._selectivity import TESTS
from two_module_network._support._selectivity import VARIABLES as SELECTIVITY_VARIABLES
from two_module_network._support._selectivity import classify
from two_module_network._support._selectivity import correct
from two_module_network._support._selectivity import analyze_population
from two_module_network._support._selectivity import holm

CONDITIONS = REGIMES
sha = digest


# Generate frozen samples and fit held-out decoders for the manuscript cohorts.
def decoding(
    out,
    checkpoint_root=None,
    seeds=range(1, 11),
    regimes=REGIMES,
    resolver=None,
    sampler=rollout,
):
    OUT = Path(out)
    OUT.mkdir(exist_ok=True, parents=True)
    scores = []
    behaviors = []
    correlations = []
    histories = []
    for seed in seeds:
        for regime in regimes:
            path = (
                resolver(regime, seed)
                if resolver
                else checkpoint_path(regime, seed, checkpoint_root)
            )
            folder = path.parent.parent
            a, b, c = restore(path)
            _, ev = sampler(a, b, c, 20000000 + seed, c["args"]["eval_episodes"])
            np.testing.assert_allclose(
                ev["true_mae"], c["eval_mae"], atol=1e-10, rtol=0
            )
            history = pd.read_csv(folder / "periodic_evaluation.csv")
            # New training drivers store all seeds together; historical runs
            # stored one seed per directory. Include this checkpoint only.
            history = history[history.regime.eq(c["regime"]) & history.seed.eq(seed)]
            if history.empty:
                raise ValueError(f"No training history for {regime} seed {seed}")
            histories.append(history)
            dest = OUT / f"{regime}_seed_{seed}"
            dest.mkdir(exist_ok=True)
            samples = []
            parts = []
            batch_metrics = []
            rng = np.random.default_rng(40000000 + seed)
            for batch in range(8):
                anchors = rng.integers(40, 108, 192)
                env_seed = 30000000 + seed * 100 + batch
                part, met = sampler(a, b, c, env_seed, 192, anchors)
                parts.append(part)
                batch_metrics.append(met)
                samples.extend(
                    dict(
                        episode=batch * 192 + i,
                        environment_seed=env_seed,
                        episode_within_batch=i,
                        anchor=int(t),
                    )
                    for i, t in enumerate(anchors)
                )
            data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            sampling = pd.DataFrame(samples)
            assert len(sampling) == sampling.episode.nunique() == 1536
            assert not sampling.duplicated(
                ["environment_seed", "episode_within_batch"]
            ).any()
            folds = list(
                KFold(3, shuffle=True, random_state=seed + 333).split(sampling)
            )
            for f, (_, test) in enumerate(folds):
                sampling.loc[test, "test_fold"] = f
            if regime != "prediction":
                pd.testing.assert_frame_equal(
                    sampling,
                    pd.read_csv(OUT / f"prediction_seed_{seed}" / "sampling.csv"),
                )
            sampling.to_csv(dest / "sampling.csv", index=False)
            np.savez_compressed(dest / "sampled_data.npz", **data)
            y = data["observed"]
            predictions = {"observed": y}
            # Causal history controls quantify available information, separately from neural decoders.
            features = {k: data[k] for k in ("hA", "hB") if k in data}
            features["sensory_history"] = data["sensory_history"]
            features["sensory_ec_history"] = np.column_stack(
                [data["sensory_history"], data["ec_history"]]
            )
            for population, x in features.items():
                pred, penalties = decode(x, y, folds)
                predictions[population] = pred
                r2 = stats.score(y[:, None], pred[:, None])
                rmse = np.sqrt(np.mean((y - pred) ** 2, axis=0))
                null = []
                for repetition in range(5 if population.startswith("h") else 1):
                    p, _ = decode(x, y, folds, 88000 + seed * 10 + repetition)
                    null.append(stats.score(y[:, None], p[:, None]))
                for j, v in enumerate(VARIABLES):
                    scores.append(
                        dict(
                            regime=regime,
                            seed=seed,
                            population=population,
                            variable=v,
                            r2=r2[j],
                            rmse=rmse[j],
                            shuffled_r2=np.mean(null, axis=0)[j],
                            target_sd=y[:, j].std(),
                            selected_update=c["update"],
                        )
                    )
                pd.DataFrame(penalties).to_csv(
                    dest / f"{population}_penalties.csv", index=False
                )
            np.savez_compressed(dest / "held_out_predictions.npz", **predictions)
            for lag, col in [(3, 8), (5, 9)]:
                correlations.append(
                    dict(
                        regime=regime,
                        seed=seed,
                        lag=lag,
                        r=np.corrcoef(y[:, 0], y[:, col])[0, 1],
                    )
                )
            behaviors.append(
                dict(
                    regime=regime,
                    seed=seed,
                    selected_update=c["update"],
                    validation_mae=c["eval_mae"],
                    **{
                        k: np.mean([m[k] for m in batch_metrics])
                        for k in batch_metrics[0]
                    },
                )
            )
            (dest / "methods.json").write_text(
                json.dumps(
                    dict(
                        checkpoint=str(path),
                        checkpoint_sha256=digest(path),
                        sources={
                            str(p): digest(p)
                            for p in Path(__file__).parent.glob("*.py")
                        },
                        target_order=VARIABLES,
                        episodes=1536,
                        anchors_per_episode=1,
                        task_config=c["args"]["task_config_values"],
                        sampling_sha256=digest(dest / "sampling.csv"),
                    ),
                    indent=2,
                )
            )
            print(
                f"DECODED {regime} seed={seed}, best update={c['update']}, fresh MAE={behaviors[-1]['true_mae']:.4f}",
                flush=True,
            )
    pd.DataFrame(behaviors).to_csv(OUT / "tracking_by_seed.csv", index=False)
    pd.DataFrame(correlations).to_csv(
        OUT / "current_delayed_correlations.csv", index=False
    )
    pd.concat(histories).to_csv(OUT / "training_curves.csv", index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "decoding_by_seed.csv", index=False)
    summarize_decoding(scores, OUT)


# Aggregate saved decoder outputs for plotting without retraining the networks.
def summarize_decoding(scores, out):
    OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261023)
    rows = []
    for keys, g in scores.groupby(["regime", "population", "variable"]):
        v = g.sort_values("seed").r2.to_numpy()
        n = len(v)
        boot = v[rng.integers(n, size=(20000, n))].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(
            dict(
                zip(["regime", "population", "variable"], keys),
                mean_r2=v.mean(),
                sem_r2=v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                ci_low=lo,
                ci_high=hi,
                mean_rmse=g.rmse.mean(),
                mean_shuffled_r2=g.shuffled_r2.mean(),
                n_seeds=n,
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    neural = summary[summary.population.isin(["hA", "hB"])]
    neural.pivot(
        index=["regime", "population"], columns="variable", values="mean_r2"
    ).to_csv(OUT / "population_table.csv")


# Analyze one condition/seed using the saved decoding samples and their anchors.
def selectivity(condition, seed, permutations, source_dir, out):
    SOURCE = Path(source_dir)
    OUT = Path(out)
    source = SOURCE / f"{condition}_seed_{seed}"
    dest = OUT / source.name
    dest.mkdir(parents=True, exist_ok=True)
    m = json.loads((source / "methods.json").read_text())
    assert sha(m["checkpoint"]) == m["checkpoint_sha256"]
    sampling = pd.read_csv(source / "sampling.csv")
    assert sha(source / "sampling.csv") == m["sampling_sha256"]
    assert len(sampling) == sampling.episode.nunique() == 1536
    assert not sampling.duplicated(["environment_seed", "episode_within_batch"]).any()
    pd.testing.assert_frame_equal(
        sampling, pd.read_csv(SOURCE / f"prediction_seed_{seed}" / "sampling.csv")
    )
    folds = list(KFold(3, shuffle=True, random_state=seed + 333).split(sampling))
    for f, (_, test) in enumerate(folds):
        assert sampling.iloc[test].test_fold.eq(f).all()
    frames = []
    diagnostics = []
    with np.load(source / "sampled_data.npz") as data:
        for net, delay in [("A", 3), ("B", 5)]:
            if "h" + net not in data:
                continue
            cols = [
                m["target_order"].index(v)
                for v in ["current_state", f"delayed_state_{delay}", "nominal_command"]
            ]
            x = data["observed"][:, cols][:, None, :].astype(float)
            h = data["h" + net][:, None, :].astype(float)
            u, predictions, penalties = analyze_population(
                x,
                h,
                sampling.anchor.to_numpy(),
                folds,
                permutations,
                93000000 + seed,
                net,
            )
            u["delayed_state_lag"] = delay
            frames.append(u)
            np.savez_compressed(
                dest / f"{net}_held_out_encoding.npz",
                observed_activity=h[:, 0],
                behavior=x[:, 0],
                **predictions,
            )
            pd.DataFrame(penalties).to_csv(
                dest / f"{net}_ridge_penalties.csv", index=False
            )
            diagnostics.append(
                dict(
                    network=net,
                    delayed_state_lag=delay,
                    predictor_sd=x[:, 0].std(0).tolist(),
                    predictor_correlations=np.corrcoef(x[:, 0].T).tolist(),
                    standardized_design_condition_number=float(
                        np.linalg.cond((x[:, 0] - x[:, 0].mean(0)) / x[:, 0].std(0))
                    ),
                )
            )
    units = correct(pd.concat(frames, ignore_index=True))
    assert np.isfinite(units.select_dtypes("number")).all().all()
    units.to_csv(dest / "unit_selectivity.csv", index=False)
    sampling.to_csv(dest / "sampling.csv", index=False)
    (dest / "methods.json").write_text(
        json.dumps(
            dict(
                condition=condition,
                seed=seed,
                checkpoint=m["checkpoint"],
                checkpoint_sha256=m["checkpoint_sha256"],
                source_activity=str(source / "sampled_data.npz"),
                cached_activity_sha256=sha(source / "sampled_data.npz"),
                cached_metadata_sha256=sha(source / "methods.json"),
                episodes=1536,
                anchors_per_episode=1,
                sampling_sha256=sha(dest / "sampling.csv"),
                predictor_order=SELECTIVITY_VARIABLES,
                delayed_state_rule="A: x(t-3); B: x(t-5), same labels across conditions within each population",
                command_definition="own nominal policy command at t, before probe",
                diagnostics=diagnostics,
                permutations=permutations,
                permutation_seed=93000000 + seed,
                permutation_strata="exact anchor t",
                holm_family_size=4 * len(units),
                effect_threshold=0.015,
                alpha=0.05,
                sources={str(p): sha(p) for p in Path(__file__).parent.glob("*.py")},
            ),
            indent=2,
        )
    )
    print(
        f"{condition} seed {seed}: "
        + str(units.groupby(["network", "selectivity_class"]).size().to_dict()),
        flush=True,
    )


# Aggregate per-unit classifications and effect summaries across trained seeds.
def summarize_selectivity(source_dir, out=None, conditions=CONDITIONS):
    SOURCE = Path(source_dir)
    OUT = Path(out) if out else SOURCE
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    counts = []
    meta = []
    sens = []
    transitions = []
    for c in conditions:
        for seed in range(1, 11):
            dest = SOURCE / f"{c}_seed_{seed}"
            m = json.loads((dest / "methods.json").read_text())
            assert m["episodes"] == 1536 and m["permutations"] == 19999
            assert (
                sha(m["checkpoint"]) == m["checkpoint_sha256"]
                and sha(m["source_activity"]) == m["cached_activity_sha256"]
            )
            u = pd.read_csv(dest / "unit_selectivity.csv")
            assert np.array_equal(classify(u), u.selectivity_class)
            assert len(u) == (64 if c == "raw" else 128)
            u["condition"] = c
            u["seed"] = seed
            frames.append(u)
            meta.append(m)
            for net, g in u.groupby("network"):
                assert len(g) == g.neuron.nunique() == 64
                assert g.delayed_state_lag.eq(3 if net == "A" else 5).all()
                for cat in CLASSES:
                    n = int(g.selectivity_class.eq(cat).sum())
                    counts.append(
                        dict(
                            condition=c,
                            seed=seed,
                            network=net,
                            category=cat,
                            count=n,
                            percent=100 * n / 64,
                        )
                    )
                joint = (g.delta_r2 >= 0.015) & g.joint_p_holm.le(0.05)
                nselect = np.zeros(64, dtype=int)
                for v in SELECTIVITY_VARIABLES:
                    mask = (
                        joint
                        & g["delta_r2_" + v + "_unique"].ge(0.015)
                        & g[v + "_p_holm"].le(0.05)
                    )
                    nselect += mask.to_numpy()
                    counts.append(
                        dict(
                            condition=c,
                            seed=seed,
                            network=net,
                            category="any " + v,
                            count=int(mask.sum()),
                            percent=100 * mask.mean(),
                        )
                    )
                counts.append(
                    dict(
                        condition=c,
                        seed=seed,
                        network=net,
                        category="any mixed",
                        count=int((nselect >= 2).sum()),
                        percent=100 * np.mean(nselect >= 2),
                    )
                )
            if c == "raw":
                padded = holm(
                    np.r_[
                        u[[t + "_p" for t in TESTS]].to_numpy().T.ravel(), np.ones(256)
                    ]
                )[:256].reshape(4, 64)
                alt = u.copy()
                for j, t in enumerate(TESTS):
                    alt[t + "_p_holm"] = padded[j]
                alt["selectivity_class"] = classify(alt)
                for cat in CLASSES:
                    sens.append(
                        dict(
                            seed=seed,
                            category=cat,
                            native_256=int(u.selectivity_class.eq(cat).sum()),
                            padded_512=int(alt.selectivity_class.eq(cat).sum()),
                        )
                    )
    units = pd.concat(frames, ignore_index=True)
    counts = pd.DataFrame(counts)
    assert (
        counts[counts.category.isin(CLASSES)]
        .groupby(["condition", "seed", "network"])["count"]
        .sum()
        .eq(64)
        .all()
    )
    units.to_csv(OUT / "all_units.csv", index=False)
    counts.to_csv(OUT / "proportions_by_seed.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "raw_holm_family_sensitivity.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "provenance.csv", index=False)
    rng = np.random.default_rng(20261023)
    boot = rng.integers(10, size=(20000, 10))
    rows = []
    for keys, g in counts.groupby(["condition", "network", "category"]):
        v = g.sort_values("seed").percent.to_numpy()
        assert len(v) == 10
        lo, hi = np.quantile(v[boot].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                zip(["condition", "network", "category"], keys),
                mean_percent=v.mean(),
                sem_percent=v.std(ddof=1) / np.sqrt(10),
                ci_low=lo,
                ci_high=hi,
                n_seeds=10,
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)


def _selectivity_job(job):
    """One independent model, with BLAS limited to one thread per worker."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        selectivity(*job)


# Run independent condition/seed jobs; each job retains its own fixed RNG seed.
def selectivity_all(source_dir, out, workers=1, regimes=REGIMES):
    """Fit all thirty models; worker count does not change seeds or statistics."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    jobs = [
        (regime, seed, 19999, source_dir, out)
        for regime in regimes
        for seed in range(1, 11)
    ]
    if workers == 1:
        for job in jobs:
            _selectivity_job(job)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            list(pool.map(_selectivity_job, jobs))
