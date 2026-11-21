"""Enlarge Figure 2b equations and learning label without changing connectors."""
from pathlib import Path
import pymupdf


def enlarge_equations(page):
    base = Path(__file__).resolve().parents[1] / 'artifacts/figure2_typography/figure2_before_uniform_headings.pdf'
    with pymupdf.open(base) as source:
        # Exclude the neighboring reward-box corner from the equation crop.
        source[0].draw_rect(pymupdf.Rect(537,384,563,389), color=None, fill=(1,1,1))
        for clip, center, scale in [
            (pymupdf.Rect(554,171.5,737,194), (645.5,182), 1.15),
            (pymupdf.Rect(537,385,754,414), (690,394), 1.15),
            (pymupdf.Rect(617.5,370,674.7,380.5), (646.1,375.25), 1.22),
        ]:
            w, h = clip.width * scale, clip.height * scale
            target = pymupdf.Rect(center[0]-w/2,center[1]-h/2,center[0]+w/2,center[1]+h/2)
            clear = pymupdf.Rect(clip)
            # Preserve the reward box and the panel letters beneath this equation.
            if clip.y0 == 385:
                clear.y0 = 389
                clear.y1 = 409.8
            page.draw_rect(clear, color=None, fill=(1,1,1))
            page.draw_rect(target, color=None, fill=(1,1,1))
            page.show_pdf_page(target, source, 0, clip=clip)
