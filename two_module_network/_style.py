"""Moderate print emphasis for manuscript diagrams and cached-data plots."""

# Shared presentation settings for Matplotlib panels and TikZ diagrams.
# These helpers change visual emphasis only; they do not transform result data.

import re


def tikz_print_style(source):
    source = re.sub(
        r"line width=([\d.]+)pt",
        lambda m: f"line width={max(0.85, float(m[1]) * 1.18):.3f}pt",
        source,
    )
    source = re.sub(
        r"(draw|text)=black!(45|55|65|70)\b", lambda m: m[1] + "=black!80", source
    )
    source = re.sub(
        r"(fill=[\w\\]+)!(2|3|4|5|6|7)\b(?!\!)",
        lambda m: m[1] + "!" + str(int(m[2]) + 4),
        source,
    )
    sizes = {
        "tiny": (6.5, 7.5),
        "scriptsize": (8, 9.2),
        "footnotesize": (9.2, 10.6),
        "small": (10.3, 11.8),
    }
    return re.sub(
        r"\\(tiny|scriptsize|footnotesize|small)\b",
        lambda m: r"\fontsize{%s}{%s}\selectfont" % sizes[m[1]],
        source,
    )


def emphasize_plot(fig):
    """Preserve plotted samples, color scales, and scatter/band opacity."""
    from matplotlib.text import Text

    for text in fig.findobj(Text):
        if text.get_text():
            size = text.get_fontsize()
            text.set_fontsize(size * (1.08 if size < 15 else 1.03))
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_linewidth(1.15)
        ax.tick_params(width=1.1)
        ax.title.set_fontweight("semibold")
        for line in ax.lines:
            line.set_linewidth(line.get_linewidth() * 1.22)
