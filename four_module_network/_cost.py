# Instrument recurrent cells without changing their outputs or weights.
# Recorder reconstructs each GRU update as a consistency check and records
# activity, updating, and input/recurrent-drive proxies. fit_model/predict provide
# validation-selected ridge fits for raw-proxy diagnostics, not the BOLD OLS fits.

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

CORE = ["activity", "updating", "input_drive", "recurrent_drive"]


# Install GRU hooks; close removes them after collection.
# The current VIS model omits the legacy innovation input in the caller’s layout.
class Recorder:
    def __init__(self, models):
        cfg, rep, bg, motor = models
        self.data = {}
        self.max_reconstruction_error = 0.0
        self.layout = {
            "VIS": [
                ("visual", cfg.n_visual_feature_units + 2),
                ("motor_copy", 1),
                ("hpc_context", cfg.comm_dim),
                ("innovation", cfg.sensory_channel_dim),
            ],
            "HPC": [
                ("motor_copy", 1),
                ("vis_correction", cfg.comm_dim),
                ("vis_sensory", cfg.sensory_channel_dim),
            ],
            "BG": [
                ("hpc_weighted", cfg.comm_dim),
                ("vis_context", cfg.vis_bg_context_dim),
                ("reward_tag", 1),
            ],
            "MOTOR": [
                (
                    "vis_message",
                    len(cfg.visual_horizons) * (cfg.n_visual_feature_units + 2),
                ),
                ("hpc_message", cfg.motor_context_dim),
                ("bg_message", cfg.bg_motor_context_dim),
                ("previous_command", 1),
                ("previous_change", 1),
            ],
        }
        self.handles = []
        for name, cell in [
            ("VIS", rep.vis_rnn),
            ("HPC", rep.hpc_rnn),
            ("BG", bg.gru),
            ("MOTOR", motor.gru),
        ]:
            self.handles.append(cell.register_forward_hook(self.hook(name)))

    def hook(self, name):
        def record(cell, args, h):
            x, prev = args
            inp = F.linear(x, cell.weight_ih)
            rec = F.linear(prev, cell.weight_hh)
            ir, iz, inn = F.linear(x, cell.weight_ih, cell.bias_ih).chunk(3, -1)
            hr, hz, hn = F.linear(prev, cell.weight_hh, cell.bias_hh).chunk(3, -1)
            reset = torch.sigmoid(ir + hr)
            update = torch.sigmoid(iz + hz)
            candidate = torch.tanh(inn + reset * hn)
            reconstructed = (1 - update) * candidate + update * prev
            err = float((h - reconstructed).abs().max())
            self.max_reconstruction_error = max(self.max_reconstruction_error, err)
            assert err < 1e-5, err
            metrics = dict(
                activity=h.square().mean(-1),
                updating=(h - prev).square().mean(-1),
                input_drive=inp.square().mean(-1),
                recurrent_drive=rec.square().mean(-1),
                reset_mean=reset.mean(-1),
                update_gate_mean=update.mean(-1),
                candidate_gated_recurrent=(reset * rec.chunk(3, -1)[2])
                .square()
                .mean(-1),
                input_bias_cost=cell.bias_ih.square().mean().expand(len(x)),
                recurrent_bias_cost=cell.bias_hh.square().mean().expand(len(x)),
            )
            for gate, a, b in zip(
                ["reset", "update", "candidate"], inp.chunk(3, -1), rec.chunk(3, -1)
            ):
                metrics["input_" + gate] = a.square().mean(-1)
                metrics["recurrent_" + gate] = b.square().mean(-1)
            offset = 0
            for source, width in self.layout[name]:
                drive = F.linear(
                    x[:, offset : offset + width],
                    cell.weight_ih[:, offset : offset + width],
                )
                metrics["source_" + source] = drive.square().mean(-1)
                offset += width
            assert offset == x.shape[-1]
            for metric, value in metrics.items():
                self.data.setdefault(name + "__" + metric, []).append(
                    value.detach().cpu().numpy().copy()
                )

        return record

    def close(self):
        for h in self.handles:
            h.remove()


# One-step difference along time; define the initial difference as zero.
def difference(x):
    return np.concatenate([np.zeros_like(x[:, :1]), np.diff(x, axis=1)], axis=1)


# Shift a signal forward by k steps, filling the missing startup values with zero.
def lag(x, k):
    if k == 0:
        return x
    return np.concatenate([np.zeros_like(x[:, :k]), x[:, :-k]], axis=1)


# Fit input/output scalers on training rows and select ridge strength on validation.
# The returned tuple includes preprocessing, estimator and fit metadata.
def fit_model(x, y, xv, yv, columns):
    sx = StandardScaler().fit(x[:, columns])
    sy = StandardScaler().fit(y)
    xx = sx.transform(x[:, columns])
    yy = sy.transform(y)
    vv = sx.transform(xv[:, columns])
    vy = sy.transform(yv)
    trials = []
    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        fit = Ridge(alpha=alpha).fit(xx, yy)
        loss = float(np.mean((fit.predict(vv) - vy) ** 2))
        trials.append((loss, alpha, fit))
    loss, alpha, fit = min(trials, key=lambda q: q[0])
    return sx, sy, fit, dict(alpha=alpha, validation_standardized_mse=loss)


# Apply the stored scalers and return predictions in the response’s original units.
def predict(model, x, columns):
    sx, sy, fit, _ = model
    return sy.inverse_transform(fit.predict(sx.transform(x[:, columns])))
