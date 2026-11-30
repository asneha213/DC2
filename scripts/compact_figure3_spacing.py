"""Remove empty horizontal bands so Figure 3 renders larger on a manuscript page."""
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT / 'paper/brain-wide representations/figures/figure3_representations.pdf'
BASE = ROOT / 'artifacts/figure3_typography/figure3_before_page_compaction.pdf'
# Bands verified to contain only whitespace in the current figure.
GAPS = [(177, 197), (312, 322), (348, 360), (591, 608), (974, 990)]

def main():
    BASE.parent.mkdir(parents=True, exist_ok=True)
    if not BASE.exists():
        BASE.write_bytes(FIGURE.read_bytes())
    with pymupdf.open(BASE) as source:
        width, height = source[0].rect.width, source[0].rect.height
        output = pymupdf.open()
        page = output.new_page(width=width, height=height-sum(b-a for a,b in GAPS))
        start = offset = 0
        for end, next_start in GAPS + [(height, height)]:
            span = end-start
            page.show_pdf_page(pymupdf.Rect(0, offset, width, offset+span), source, 0,
                               clip=pymupdf.Rect(0, start, width, end))
            offset += span
            start = next_start
        output.save(FIGURE, garbage=4, deflate=True)

if __name__ == '__main__':
    main()
