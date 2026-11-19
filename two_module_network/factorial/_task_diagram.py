"""Vector illustration of the tracking task; positions are schematic."""

import numpy as np
from matplotlib.patches import Circle, Ellipse


def draw_tracking_task(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    teal, orange, magenta, gray = "#007e9c", "#b85c16", "#9b2d65", "#64748b"
    ax.set_title(
        "Keep the state near the target", loc="left", weight="semibold", pad=15
    )
    ax.text(
        0.5,
        0.96,
        "One-dimensional tracking · schematic",
        ha="center",
        fontsize=8,
        color=gray,
    )

    # A continuous one-dimensional track, with a movable state and target ring.
    ax.plot(
        [0.10, 0.90],
        [0.65, 0.65],
        color="#e2e8f0",
        lw=13,
        solid_capstyle="round",
        zorder=1,
    )
    ax.plot([0.10, 0.90], [0.65, 0.65], color="#94a3b8", lw=1, zorder=2)
    for x in np.linspace(0.12, 0.88, 13):
        ax.plot([x, x], [0.635, 0.665], color="#94a3b8", lw=0.7, zorder=2)
    ax.text(0.10, 0.59, "−", ha="center", color=gray, fontsize=12)
    ax.text(0.90, 0.59, "+", ha="center", color=gray, fontsize=12)
    ax.add_patch(Circle((0.39, 0.65), 0.043, color=teal, zorder=5))
    ax.add_patch(Circle((0.39, 0.65), 0.018, color="white", alpha=0.8, zorder=6))
    for radius in [0.047, 0.030, 0.010]:
        ax.add_patch(
            Circle(
                (0.77, 0.65),
                radius,
                facecolor="white",
                edgecolor="#253449",
                lw=1.4,
                zorder=5,
            )
        )
    ax.text(0.32, 0.75, "Controlled\nstate $x_t$", ha="center", color=teal, fontsize=10)
    ax.text(
        0.80, 0.75, "Moving\ntarget $x_t^*$", ha="center", color="#253449", fontsize=10
    )
    ax.annotate(
        "",
        (0.90, 0.715),
        (0.69, 0.715),
        arrowprops=dict(arrowstyle="<->", color=gray, lw=1),
    )
    ax.annotate(
        "",
        (0.77, 0.875),
        (0.39, 0.875),
        arrowprops=dict(arrowstyle="<->", color=magenta, lw=1.4),
    )
    ax.text(0.58, 0.9, "Tracking error", ha="center", color=magenta, fontsize=10)

    # Orange lightning glyphs depict command perturbations, not target changes.
    for x, y, scale in [(0.16, 0.43, 1), (0.21, 0.48, 0.7)]:
        verts = (
            np.array(
                [
                    [0, 0.10],
                    [-0.035, 0.035],
                    [0.005, 0.035],
                    [-0.015, -0.025],
                    [0.055, 0.05],
                    [0.015, 0.05],
                ]
            )
            * scale
        )
        ax.fill(verts[:, 0] + x, verts[:, 1] + y, color=orange, zorder=5)
    ax.text(0.07, 0.36, "Random ±\ncommand probes", ha="left", color=orange, fontsize=9)
    ax.text(
        0.07, 0.29, "25% of steps\nfrom step 20", ha="left", color=orange, fontsize=8
    )

    # A joystick is an illustrative controller, not a network architecture box.
    ax.add_patch(
        Ellipse((0.40, 0.13), 0.24, 0.075, facecolor="#e2e8f0", edgecolor=gray, lw=1.2)
    )
    ax.add_patch(
        Ellipse((0.40, 0.145), 0.13, 0.038, facecolor="#94a3b8", edgecolor=gray, lw=1)
    )
    ax.plot([0.40, 0.36], [0.15, 0.25], color="#334155", lw=5, solid_capstyle="round")
    ax.add_patch(Circle((0.36, 0.26), 0.035, facecolor=teal, edgecolor="white", lw=1))
    ax.annotate(
        "",
        (0.49, 0.24),
        (0.26, 0.24),
        arrowprops=dict(
            arrowstyle="<->", color=gray, lw=0.9, connectionstyle="arc3,rad=-.25"
        ),
    )
    ax.text(
        0.40,
        0.04,
        "Controller",
        ha="center",
        color=teal,
        fontsize=11,
        weight="semibold",
    )
    ax.annotate(
        "",
        (0.39, 0.60),
        (0.43, 0.30),
        arrowprops=dict(
            arrowstyle="->", color=teal, lw=1.8, connectionstyle="arc3,rad=-.2"
        ),
    )
    ax.text(
        0.49,
        0.43,
        "Action\n10-step delay",
        ha="left",
        color=teal,
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1),
        zorder=8,
    )

    # Eye icon: the controller sees delayed state and target.
    ax.add_patch(
        Ellipse((0.82, 0.20), 0.17, 0.075, facecolor="white", edgecolor=gray, lw=1.3)
    )
    ax.add_patch(Circle((0.82, 0.20), 0.027, facecolor=gray))
    ax.add_patch(Circle((0.82, 0.20), 0.011, facecolor="#1e293b"))
    ax.plot([0.78, 0.40], [0.25, 0.60], color=gray, lw=1, ls=":")
    ax.plot([0.86, 0.77], [0.25, 0.59], color=gray, lw=1, ls=":")
    ax.text(0.82, 0.11, "Delayed sensing\n3 steps", ha="center", color=gray, fontsize=8)
    ax.text(
        0.5,
        -0.055,
        "The controller acts on delayed observations.\nCommand probes and process noise disturb tracking.",
        ha="center",
        va="top",
        fontsize=8,
        color=gray,
    )
