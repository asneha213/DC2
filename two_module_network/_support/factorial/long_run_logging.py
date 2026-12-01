"""Optional monitoring for long runs; does not draw randomness or update weights."""

import json
import random
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import torch
from two_module_network._paths import ROOT
from two_module_network._paths import checkpoint_path


def record(
    args, regime, seed, update, A, B, optA, optB, history, best_mae, best_update
):
    out = Path(args.out)
    pd.DataFrame(history).to_csv(out / "periodic_evaluation.csv", index=False)
    # Save optimizer and RNG states as well as weights for a future exact resume.
    state = dict(
        A=None if A is None else A.state_dict(),
        B=B.state_dict(),
        optA=None if optA is None else optA.state_dict(),
        optB=optB.state_dict(),
        torch_rng=torch.get_rng_state(),
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
        update=update,
        args=vars(args),
        regime=regime,
        seed=seed,
        history=history,
        best_mae=best_mae,
        best_update=best_update,
    )
    tmp = out / "checkpoints/resume.tmp"
    torch.save(state, tmp)
    tmp.replace(out / "checkpoints/resume.pt")
    if update == 550 and getattr(args, "audit_original_550", True):
        old_path = (
            checkpoint_path("prediction" if regime == "prediction_ec" else "raw", seed)
            if regime in ("prediction_ec", "raw")
            else ROOT
            / "artifacts/two_module_factorial/training"
            / regime
            / f"seed_{seed}/checkpoints/{regime}_seed_{seed}_best.pt"
        )
        old = torch.load(old_path, map_location="cpu", weights_only=False)
        current_path = out / f"checkpoints/{regime}_seed_{seed}_best.pt"
        current = torch.load(current_path, map_location="cpu", weights_only=False)
        equal = all(
            (old[name] is None and current[name] is None)
            or (
                old[name] is not None
                and current[name] is not None
                and all(torch.equal(old[name][k], current[name][k]) for k in old[name])
            )
            for name in ("A", "B")
        )
        audit = dict(
            weights_bitwise_equal=equal,
            original_update=old["update"],
            repeated_update=current["update"],
            original_mae=old["eval_mae"],
            repeated_mae=current["eval_mae"],
            original_checkpoint=str(old_path),
        )
        (out / "original_550_audit.json").write_text(json.dumps(audit, indent=2))
        if not equal or old["eval_mae"] != current["eval_mae"]:
            raise RuntimeError(f"550-update reproduction failed: {audit}")
    if update in (550, 1100, 2200) or update == args.updates:
        shutil.copy2(
            out / f"checkpoints/{regime}_seed_{seed}_best.pt",
            out / f"checkpoints/best_through_{update}.pt",
        )
