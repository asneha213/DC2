"""Add vector clock glyphs to Figure 4a without rerendering scientific results.

Run from the repository root: python -m four_module_network.add_communication_clocks
The pre-edit figure is preserved in artifacts/figure4_communication_clocks/before.
"""

from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/figure4_communication_clocks"


def clock(page, x, y, color, radius=7):
    page.draw_circle((x, y), radius, color=color, fill=(1, 1, 1), width=1.3)
    page.draw_polyline(
        [(x, y - radius * 0.65), (x, y), (x + radius * 0.5, y + radius * 0.3)],
        color=color,
        width=1.2,
    )
    page.draw_circle((x, y), 0.9, color=color, fill=color)


def main():
    source = OUT / "before/placefields_four_regions.pdf"
    doc = pymupdf.open(source)
    page = doc[0]
    blue, purple, green, orange = (
        (0, 0, 0.8),
        (0.45, 0, 0.45),
        (0, 0.65, 0),
        (0.9, 0.4, 0),
    )
    paths = [
        ("VIS to HPC", 280, 63.5, blue),
        ("HPC to VIS", 280, 83.5, purple),
        ("VIS to BG", 232, 135.5, blue),
        ("HPC to BG", 427, 135.5, purple),
        ("VIS to MOTOR", 278, 251, blue),
        ("HPC to MOTOR", 553, 159, purple),
        ("BG to MOTOR", 395, 229.5, green),
        ("MOTOR to VIS", 278, 272.5, orange),
        ("MOTOR to HPC", 500, 195, orange),
        ("Sensory input to VIS", 109.5, 280, blue),
        ("MOTOR actuation", 510.5, 331, orange),
    ]
    for _, x, y, color in paths:
        clock(page, x, y, color)
    clock(page, 270, 38, (0.3, 0.3, 0.3), radius=5)
    page.insert_text(
        (280, 41),
        "Transmission delay",
        fontsize=9,
        fontname="helv",
        color=(0.3, 0.3, 0.3),
    )
    output = OUT / "placefields_four_regions.pdf"
    doc.save(output)
    page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(OUT / "figure4_clocks.png")
    page.get_pixmap(
        matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(0, 0, 630, 405)
    ).save(OUT / "figure4a_clocks.png")
    (
        ROOT / "paper/brain-wide representations/figures/placefields_four_regions.pdf"
    ).write_bytes(output.read_bytes())


if __name__ == "__main__":
    main()
