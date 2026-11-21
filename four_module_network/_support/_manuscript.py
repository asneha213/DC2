"""Current manuscript datasets and small, auditable rendering utilities.

Cached numerical results are inputs, never silently recomputed or replaced by
an older cohort. A build records their hashes alongside the output figures.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/four_module_network"
CURRENT = ART / "delay1_sensory3_updates1600_10seeds"
EXAMPLE = CURRENT / "example_seed18"
SILENCING = ART / "closed_loop_pathway_silencing_common_support_sensory3_10seeds"
ASSETS = Path(__file__).resolve().parents[1] / "manuscript_assets"
REGIONS = ["VIS", "HPC", "BG", "MOTOR"]
COLORS = ["#377eb8", "#8555a5", "#38976d", "#d77f28"]
SEEDS = list(range(18, 28))


class Sources:
    """Track every data/vector input read during this build."""

    def __init__(self):
        self.paths = set()

    def use(self, path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required manuscript input missing: {path}")
        self.paths.add(path)
        return path

    def table(self, path):
        return pd.read_csv(self.use(path))

    def arrays(self, path):
        with np.load(self.use(path), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def json(self, path):
        return json.loads(self.use(path).read_text())

    def write(self, out, outputs):
        def record(path):
            return dict(
                path=str(path.relative_to(ROOT))
                if path.is_relative_to(ROOT)
                else str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )

        (out / "manifest.json").write_text(
            json.dumps(
                dict(
                    inputs=[record(p) for p in sorted(self.paths)],
                    outputs=[record(p) for p in outputs],
                    code=[
                        record(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                    ],
                    cohorts={
                        "figure4": SEEDS,
                        "figure5_example": 18,
                        "figure5_summary": SEEDS,
                        "figure6abc": SEEDS,
                        "figure6de": list(range(18, 48)),
                    },
                    figure6bc="Acute zero-message silencing; autonomous behavior; no replay or retraining",
                    context_contrast="familiar minus altered",
                ),
                indent=2,
            )
        )


def seed_interval(values, seed=4618):
    """Equal-weight mean and pointwise 95% bootstrap CI; bounded peak memory."""
    values = np.asarray(values)
    assert values.shape[0] == 10 and np.isfinite(values).all()
    draws = np.random.default_rng(seed).integers(10, size=(10000, 10))
    boot = np.concatenate([values[d].mean(1) for d in np.array_split(draws, 40)])
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return values.mean(0), lo, hi


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=160)
    plt.close(fig)


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
