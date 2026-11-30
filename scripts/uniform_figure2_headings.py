"""Uniform bold headings and privileged inverse-controller labels in Figure 2."""
from pathlib import Path
import pymupdf
from matplotlib.font_manager import FontProperties,findfont
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'paper/brain-wide representations/figures/figure2_coordination.pdf'
OUT=ROOT/'artifacts/figure2_typography';OUT.mkdir(parents=True,exist_ok=True)
BASE=OUT/'figure2_before_uniform_headings.pdf'
if not BASE.exists():BASE.write_bytes(FIG.read_bytes())
doc=pymupdf.open(BASE);p=doc[0]
fontfile=findfont(FontProperties(family='DejaVu Sans',weight='bold'));font=pymupdf.Font(fontfile=fontfile)
blue=(0,0,.7);orange=(.8,.4,0);teal=(0,.35,.35);green=(0,.35,0)
labels=[]
def heading(rect,text,x,y,color=(0,0,0),center=True):
 p.add_redact_annot(pymupdf.Rect(rect),fill=False)
 labels.append((text,x,y,color,center))
heading((130,57,320,73),'Delayed sensorimotor loop',225,21)
heading((45,86,157,102),'Sensory module',101,99,blue)
heading((302,86,406,102),'Motor module',353,99,orange)
heading((168,233,284,247),'Physical system',225,245)
heading((185,86,278,101),'State forecast',229,98,teal)
heading((173,138,285,151),'Motor efference copy',229,149,orange)
heading((515,9,778,24),'Sensory module: forecasting future sensory states',645,21)
heading((503,200,756,215),'Motor module: choosing actions from sensory forecasts',645,212)
for r,t,x,y,c in [
 ((449,37,558,49),'Delayed sensory inputs',495.5,47,blue),
 ((459,117,551,129),'Delayed motor input',495.5,127,orange),
 ((467,225,550,235),'Sensory forecasts',501.5,234,teal),
 ((472,348,549,359),'Tracking reward',501.5,358,green),
 ((575,55,664,71),'Sensory module',619,67,blue),
 ((698,55,829,71),'Predicted future inputs',763,67,teal),
 ((585,243,668,259),'Motor module',625,255,orange),
 ((699,243,830,259),'Action and value heads',763,255,orange),
 ]:heading(r,t,x,y,c)
heading((29,417,210,445),'Track a non-stationary target',120.5,440)
heading((260,445,420,463),'Model held-out\nperformance',331,435)
heading((480,433,690,447),'Model tracking',580,440)
heading((748,444,864,464),'Efference copy\nablations',795,435)
# Original label geometry locates the glyph outlines in the enlarged figure.
ref=pymupdf.open(OUT/'figure2_before_enlargement.pdf')[0]
keys=['Inverse (target preview)','Prediction + EC','Prediction, no EC','Reconstruction + EC','Reconstruction, no EC','Raw delayed state (2D)','Zero-command controller']
for b in ref.get_text('dict')['blocks']:
 for l in b.get('lines',[]):
  text=''.join(s['text'] for s in l['spans'])
  if text not in keys:continue
  r=pymupdf.Rect(l['bbox']);x=r.x0;y=(r.y0+r.y1)/2
  heading((x-1,r.y0-2,x+r.width*1.20+3,r.y1+2),
          'Inverse controller (privileged)' if text==keys[0] else ('$DC^2$ (prediction + EC)' if text=='Prediction + EC' else text),
          x,y+3.4,pymupdf.sRGB_to_pdf(l['spans'][0]['color']),False)
panel_labels=[('a',(20,8,43,34),25,25),('b',(445,3,474,29),452,25),
              ('c',(3,418,26,445),9,423),('d',(211,418,238,445),218,423),
              ('e',(450,418,479,445),459,423),('f',(724,418,752,445),730,423)]
for text,rect,x,y in panel_labels:p.add_redact_annot(pymupdf.Rect(rect),fill=False)
# Remove the probe-frequency annotation from panel c.
p.add_redact_annot(pymupdf.Rect(19,606,87,629),fill=False)
# Keep the action label without its redundant command symbol.
p.add_redact_annot(pymupdf.Rect(355,228,374,246),fill=False)
# Replace verbose delay labels in a with tau annotations beside the clocks.
for rect in [(172,124,287,139),(172,169,287,185),(84,288,158,307),(289,288,374,307)]:
 p.add_redact_annot(pymupdf.Rect(rect),fill=False)
# Remove only the three original diagonal incoming-arrow paths.
for rect in [(545,63,567,74),(550,86,567,96),(554,131,567,151)]:
 p.add_redact_annot(pymupdf.Rect(rect),fill=False)
p.apply_redactions(images=0,graphics=1)
p.draw_rect(pymupdf.Rect(49,443,60,448),color=None,fill=(1,1,1))
p.insert_font(fontname='uniformheading',fontfile=fontfile)
primary=['Delayed sensorimotor loop','Sensory module:','Motor module:','Track a','Model held-out','Model tracking','Efference copy']
for text,x,y,color,center in labels:
 size=11.55 if any(text.startswith(t) for t in primary) else 10.5
 if text.startswith(('Delayed sensorimotor loop','Track a','Model held-out','Model tracking','Efference copy')):size=12.7
 for line in text.split('\n'):
  xx=x-font.text_length(line,fontsize=size)/2 if center else x
  p.insert_text((xx,y),line,fontname='uniformheading',fontsize=size,color=color)
  y+=size*.94
for text,rect,x,y in panel_labels:
 p.insert_text((x,y),text,fontname='uniformheading',fontsize=18)
# Clear the old arrow ink in the open gaps; PDF clipping nests these paths.
for rect in [(546.7,63,565.6,74),(551.8,86,565.6,96),(555.7,131,565.6,151)]:
 p.draw_rect(pymupdf.Rect(rect),color=None,fill=(1,1,1))
p.draw_line((565.6,63),(565.6,151),color=blue,width=1.7)
# Horizontal inputs, from the center of each input box to the sensory module.
for start,y,color in [(546.5,67.17,blue),(551.6,92.55,blue),(555.6,147.68,orange)]:
 end=565.0
 p.draw_line((start,y),(end-4,y),color=color,width=1.6)
 p.draw_polyline([(end-4.5,y-1.8),(end,y),(end-4.5,y+1.8)],color=color,fill=color,width=.5,closePath=True)
from figure2_internal_recurrence import draw_recurrence
draw_recurrence(p)
from figure2_larger_input_labels import enlarge_inputs
enlarge_inputs(p)
from figure2_larger_equations import enlarge_equations
enlarge_equations(p)
FIG.write_bytes(doc.tobytes(garbage=4,deflate=True))
p.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(OUT/'figure2_uniform_headings.png')
