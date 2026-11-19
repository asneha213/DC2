"""Matched communication-delay manipulation without changing EC/plant timing."""

from dataclasses import replace

# Context, sensory-feature, reward-tag/outcome and BG-to-MOTOR pathways.
# MOTOR efference copies and the actuator deliberately retain their original timing.
SCALED_PATHWAYS = ("D_vh", "D_hv", "D_vb", "D_vm", "D_hm", "D_hb", "D_bm")


def scaled_communication_config(cfg, scale=1):
    if isinstance(scale, bool) or int(scale) != scale or scale < 1:
        raise ValueError(
            "Communication delay scale must be a positive integer; zero-delay requires a different recurrent update convention."
        )
    return replace(
        cfg, **{key: int(getattr(cfg, key) * scale) for key in SCALED_PATHWAYS}
    )


def delay_description(cfg):
    return {
        **{key: getattr(cfg, key) for key in SCALED_PATHWAYS},
        "D_mv_queue": cfg.D_mv,
        "D_mh_queue": cfg.D_mh,
        "MOTOR_to_VIS_effective": 1 + cfg.D_mv,
        "MOTOR_to_HPC_effective": 1 + cfg.D_mh,
        "actuator_delay": cfg.actuator_delay,
        "sensory_delay": cfg.sensory_delay,
    }
