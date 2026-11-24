"""Arrange existing vector plots into one appendix figure; no data changes."""
from pathlib import Path
import pymupdf as fitz
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'paper/brain-wide representations/figures'
doc = fitz.open()
page = doc.new_page(width=600, height=710)
page.insert_text((3, 13), 'a  Paired module readouts', fontsize=12, fontname='hebo')
src = fitz.open(FIG / 'appendix_bold_roi_paired.pdf')
page.show_pdf_page(fitz.Rect(0, 20, 600, 285), src, 0)
for k, (proxy, label) in enumerate([('activity', 'b  Activity magnitude'), ('updating', 'c  Hidden-state updating')]):
    x0 = k * 304
    page.insert_text((x0 + 3, 300), label, fontsize=12, fontname='hebo')
    src = fitz.open(FIG / f'appendix_bold_pairwise_{proxy}.pdf')
    w, h = src[0].rect.width / 3, src[0].rect.height / 2
    for i in range(6):
        clip = fitz.Rect((i % 3)*w, (i//3)*h, (i % 3+1)*w, (i//3+1)*h)
        x, y = x0 + (i % 2)*148, 307 + (i//2)*134
        page.show_pdf_page(fitz.Rect(x,y,x+148,y+134), src, 0, clip=clip)
doc.save(FIG / 'appendix_bold_combined.pdf', garbage=4, deflate=True)
