"""Use one title font size throughout Figure 3, preserving panels and row gaps."""
from pathlib import Path
import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'paper/brain-wide representations/figures/figure3_representations.pdf'
OUT=ROOT/'artifacts/figure3_typography'
BASE=OUT/'figure3_before_uniform_titles.pdf'
if not BASE.exists():BASE.write_bytes(FIG.read_bytes())
doc=pymupdf.open(BASE);p=doc[0];w,h=p.rect.width,p.rect.height
fig=plt.figure(figsize=(w/72,h/72));fig.patch.set_alpha(0)
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
def title(rect,x,y,text,align='center',fontsize=15.62):
 p.add_redact_annot(pymupdf.Rect(rect),fill=False)
 fig.text(x/w,1-y/h,text,ha=align,va='top',fontsize=fontsize,fontweight='bold',linespacing=1.05)
title((77,3,800,31),81,8,'Population decoding of sensorimotor signals in $DC^2$ and matched controls','left')
title((77,368,1005,396),81,373,'Neural population decoding compared with sensory and command histories','left')
for x,label in [(147,'Current state'),(304,r'State $t-\tau_s$'),(461,r'State $t-\tau_s-\tau_{sm}$'),(618,'Nominal motor\naction'),(775,'Actual motor\naction'),(932,'Tracking error')]:
 title((x-77,35,x+77,68),x,38 if '\n' in label else 51,label,fontsize=13.5)
title((325,612,700,636),504,615,'Empirical signatures of $DC^2$')
for x,label in [(148,'Motor commands have\ndelayed effects'),(402,'Sensory forecasts\nanticipate those effects'),(656,'Anticipation depends\non efference copy'),(911,'Sensory forecasts\ninfluence motor commands')]:
 title((x-101,644,min(w,x+104),677),x,643 if x!=911 else 631,label if x!=911 else 'Sensory forecasts\ninfluence motor\ncommands',fontsize=13.5)
title((77,944,900,974),81,949,'Disrupting sensory forecasts impairs tracking','left',fontsize=13.5)
# Remove the left overhang of the original panel-f title.
p.add_redact_annot(pymupdf.Rect(783,659,811,677),fill=False)
p.apply_redactions(images=0,graphics=1)
buf=io.BytesIO();fig.savefig(buf,format='pdf',transparent=True);plt.close(fig)
with pymupdf.open(stream=buf.getvalue(),filetype='pdf') as labels:p.show_pdf_page(p.rect,labels,0)
FIG.write_bytes(doc.tobytes(garbage=4,deflate=True))
p.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(OUT/'figure3_uniform_titles.png')
