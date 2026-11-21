# Construct BG-clock reward-error diagnostics from recorded evaluation data.
# A crossing in transition c is observed at c+1+sensory_delay and reaches BG after D_vb more
# steps. These diagnostic signals do not set the displayed Figure 6 outcome clock:
# _figure6_analysis.design explicitly uses environmental delivery for that test.

import numpy as np
import pandas as pd
from four_module_network._support import _cost as cost


def signals(ev, cfg, horizon=12, gamma=0.95):
    n, t = ev["pos"].shape
    expected = np.zeros((n, t))
    outcome = np.zeros((n, t))
    opportunity = np.zeros((n, t))
    signed = np.zeros((n, t))
    rows = []
    # A physical crossing during transition c reaches VIS at c+1+sensory_delay;
    # VIS->BG transmission then takes D_vb steps. Omission times use this same
    # externally logged opportunity schedule; the network gets no omission tag.
    delay = 1 + cfg.sensory_delay + cfg.D_vb
    assert np.array_equal(cost.lag(ev["delivered"], delay), ev["bg_tag"])
    for i, c in zip(*np.where(ev["crossing"] > 0)):
        arrival = c + delay
        if arrival >= t or arrival - horizon < 20:
            continue
        prior = arrival - horizon
        p = float(ev["bg_prob"][i, prior, cfg.bg_reward_horizons.index(horizon)])
        r = float(ev["delivered"][i, c] > 0)
        assert float(np.max(ev["bg_tag"][i, prior + 1 : arrival + 1])) == r
        opportunity[i, arrival] = 1
        expected[i, arrival] = p
        outcome[i, arrival] = r
        signed[i, arrival] = r - p
        rows.append(
            dict(
                episode=i,
                crossing_step=c,
                arrival_step=arrival,
                forecast_step=prior,
                forecast=p,
                outcome=r,
                signed_error=r - p,
                absolute_error=abs(r - p),
            )
        )
    value = ev["bg_values"][..., cfg.bg_value_gammas.index(gamma)] / (1 - gamma)
    td = np.zeros_like(value)
    td[:, 1:] = ev["bg_tag"][:, 1:] + gamma * value[:, 1:] - value[:, :-1]
    return dict(
        outcome_signed=signed,
        outcome_absolute=abs(signed),
        td_signed=td,
        td_absolute=abs(td),
        opportunity=opportunity,
        event_expectation=expected,
        event_outcome=outcome,
        value=value,
    ), pd.DataFrame(rows)
