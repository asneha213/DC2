"""Natural probe + single-probe-omitted counterfactuals, new task, ten seeds."""

# Analysis behind Figure 5c–f. Compare natural probes with matched omissions,
# EC withholding, and message swaps using the same checkpoints and random seeds.
# run evaluates one intervention; recompute aggregates the manuscript seed cohort.
# These are frozen-network interventions, not additional training.

from pathlib import Path
from collections import deque
import json
import numpy as np
import pandas as pd
import torch
from two_module_network.task import TrackingTask
from two_module_network.task import TaskConfig
from two_module_network._support._evaluation import restore
from two_module_network._support._evaluation import digest
from two_module_network._paths import checkpoint_path


# Return the environment, sensory predictions and pre-update motor states.
# Withholding substitutes the omitted-run command copy at its arrival time.
@torch.no_grad()
def run(a, b, c, es, n, anchors, mode, baseline=None):
    env = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
    ids = np.arange(n)
    if mode == "omitted":
        env.probes[ids, anchors] = 0
    q = deque([torch.zeros(n, 22) for _ in range(2)], maxlen=2)
    ha = torch.zeros(n, 64)
    hb = torch.zeros(n, 64)
    predictions = []
    before = []
    for t in range(128):
        sensory, ec = env.observe()
        if mode == "withheld":
            selected = anchors + 2 == t
            ec[selected] = baseline.issued[ids[selected], anchors[selected]]
        inp = torch.cat(
            [
                torch.tensor(sensory, dtype=torch.float32),
                torch.tensor(ec, dtype=torch.float32)[:, None],
            ],
            1,
        )
        ha, p, msg = a(inp, ha)
        predictions.append(p.numpy().copy())
        before.append(hb.numpy().copy())
        mu, _, _, hb = b(q[0], hb)
        env.step(torch.tanh(mu)[:, 0].numpy())
        q.append(msg)
    return env, np.stack(predictions, 1), np.stack(before, 1)


# Use the first eligible natural probe per episode as the alignment anchor.
# Paired differences isolate the selected probe while keeping other noise fixed.
def recompute(out, checkpoint_root=None, seeds=range(1, 11), resolver=None):
    OUT = Path(out)
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    paths = []
    for seed in seeds:
        path = (
            resolver(seed)
            if resolver
            else checkpoint_path("prediction", seed, checkpoint_root)
        )
        a, b, c = restore(path)
        n = 192
        es = 93000000 + seed
        design = TrackingTask(TaskConfig(**c["args"]["task_config_values"]), n, es)
        events = design.probes[:, 40:100] != 0
        assert events.any(1).all()
        anchors = 40 + events.argmax(1)
        ids = np.arange(n)
        sign = np.sign(design.probes[ids, anchors])
        base, p0, h0 = run(a, b, c, es, n, anchors, "omitted")
        natural, p1, _ = run(a, b, c, es, n, anchors, "natural")
        withheld, pw, _ = run(a, b, c, es, n, anchors, "withheld", base)
        lag = np.arange(15)
        times = anchors[:, None] + lag
        dx = natural.x[ids[:, None], times] - base.x[ids[:, None], times]
        du = natural.issued[ids, anchors] - base.issued[ids, anchors]
        expected = design.config.gain * (
            np.tanh(natural.issued[ids, anchors]) - np.tanh(base.issued[ids, anchors])
        )
        np.testing.assert_allclose(dx[:, :11], 0, atol=1e-12)
        np.testing.assert_allclose(dx[:, 11], expected, atol=1e-12)
        np.testing.assert_allclose(
            natural.nominal[ids, anchors], base.nominal[ids, anchors], atol=1e-12
        )
        fl = np.arange(3, 14)
        ft = anchors[:, None] + fl
        idx = 2 * (13 - fl)
        df = p1[ids[:, None], ft, idx] - p0[ids[:, None], ft, idx]
        dw = pw[ids[:, None], ft, idx] - p0[ids[:, None], ft, idx]
        np.testing.assert_allclose(dw[:, 0], 0, atol=1e-7)
        # Message produced at anchor+3 reaches B at anchor+5. Only horizons 6..11 state entries change.
        m0 = p0[ids, anchors + 3]
        m1 = p1[ids, anchors + 3]
        changed = m0.copy()
        changed[:, 10::2] = m1[:, 10::2]
        hidden = torch.tensor(h0[ids, anchors + 5])
        with torch.no_grad():
            y0 = torch.tanh(b(torch.tensor(m0), hidden)[0])[:, 0].numpy()
            y1 = torch.tanh(b(torch.tensor(changed), hidden)[0])[:, 0].numpy()
        np.testing.assert_allclose(y0, base.nominal[ids, anchors + 5], atol=1e-7)
        np.savez_compressed(
            OUT / f"seed_{seed}.npz",
            anchors=anchors,
            sign=sign,
            delta_actual_command=du,
            state_effect=dx,
            forecast_effect=df,
            withheld_forecast_effect=dw,
            message_state_change=m1[:, -2] - m0[:, -2],
            nominal_response=y1 - y0,
            baseline_nominal=base.nominal[ids, anchors],
            probe_actual=natural.issued[ids, anchors],
        )
        for i in range(n):
            rows.append(
                dict(
                    seed=seed,
                    episode=i,
                    environment_seed=es,
                    anchor=anchors[i],
                    sign=sign[i],
                    delta_command=du[i],
                    actual_state_effect=dx[i, 11],
                    forecast_at_lag3=df[i, 0],
                    withheld_at_lag3=dw[i, 0],
                    message_state_change=m1[i, -2] - m0[i, -2],
                    nominal_response=y1[i] - y0[i],
                )
            )
        paths.append(dict(seed=seed, checkpoint=str(path), sha256=digest(path)))
        print(
            "seed",
            seed,
            "forecast RMSE",
            np.sqrt(np.mean((df[:, 0] - dx[:, 11]) ** 2)),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "contexts.csv", index=False)
    (OUT / "methods.json").write_text(
        json.dumps(
            dict(
                checkpoints=paths,
                episodes_per_seed=192,
                anchor="First naturally scheduled probe in steps 40..99, one per episode",
                counterfactual="Omit only selected probe; closed-loop policies, identical exogenous noise/target/other probes",
                withheld="Replace only EC of selected probe at anchor+2 with counterfactual actual command; all other EC intact",
                forecast="State at anchor+11; available from anchor+3. Horizons index=13-lag, zero based.",
                message_intervention="Swap state horizons 6..11 of message at anchor+3 into omitted-probe motor context at anchor+5. Target entries and motor hidden fixed. Nominal output before current perturbation.",
                checks="Pre-effect differences zero; step11 effect exact dynamics; early withheld forecast difference zero; baseline motor action reproduced.",
                source_sha256=digest(__file__),
            ),
            indent=2,
        )
    )
