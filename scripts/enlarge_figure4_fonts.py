"""Enlarge Figure 4 glyphs in place, preserving artwork and original fonts."""
from pathlib import Path
import xml.etree.ElementTree as ET
import re
import pymupdf
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/figure4_typography';OUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'paper/brain-wide representations/figures/placefields_four_regions.pdf'
BASE=OUT/'figure4_before_font_enlargement.pdf'
if not BASE.exists():BASE.write_bytes(FIG.read_bytes())
doc=pymupdf.open(BASE);page=doc[0]
lines=[]
for block in page.get_text('dict')['blocks']:
 for line in block.get('lines',[]):
  r=pymupdf.Rect(line['bbox'])
  if r.width and r.height:lines.append({'rect':r,'spans':line['spans']})
def is_subplot_title(line):
 text=''.join(s['text'] for s in line['spans'])
 r=line['rect']
 return (text.startswith(('Delayed four-module','Training the VIS','VIS:','HPC:','BG:','MOTOR:'))
         or (750<r.y0<775 and text in ['Training return','Motor velocity by gain','BG reward expectation','Module training losses']))
subplot_titles=[line for line in lines if is_subplot_title(line)]
axis_label_texts={'Training return','Corridor position (cm)','Motor command (cm/step)',
                  'Expected discounted reward','Training update','Loss'}
axis_labels=[line for line in lines if line['rect'].y0>775
             and ''.join(s['text'] for s in line['spans']) in axis_label_texts]
# Merge overlapping math fragments into a single label, preserving their alignment.
groups=[]
for line in lines:
 r=line['rect']; groups.append({'rect':pymupdf.Rect(r),'lines':[line]})
changed=True
while changed:
 changed=False
 for i in range(len(groups)):
  for j in range(i):
   a,b=groups[i]['rect'],groups[j]['rect']
   if min(a.x1,b.x1)>max(a.x0,b.x0) and min(a.y1,b.y1)>max(a.y0,b.y0):
    groups[j]['rect']=a|b;groups[j]['lines']+=groups[i]['lines'];groups.pop(i);changed=True;break
  if changed:break
drawings=page.get_drawings()
for g in groups:
 r=g['rect'];size=max(s['size'] for l in g['lines'] for s in l['spans'])
 g['factor']=1 if size>=19 else (1.55 if r.y0>713 else (1.42 if size<10 else 1.25))
 label=' '.join(s['text'] for l in g['lines'] for s in l['spans'])
 if label.strip()=='tanh':g['factor']=0.85
 if r.y0<713 and r.x0>640 and any(word in label.lower() for word in ['context','message','reward tag','last command','sender head','recurrent','actor:']):
  g['factor']=min(g['factor'],1.15)
 # Increase the incoming-signal labels in the VIS and HPC schematics.
 if 650 < r.x0 < 805 and r.y1 < 375:
  if label.strip() in ['Inputs to VIS','Inputs to HPC']:
   g['factor']=1.55
  elif label.strip() in ['visual scene','motor copy','HPC context','Learned context']:
   g['factor']=1.65 if label.strip() in ['visual scene','motor copy'] else 1.5
 # Preserve edge alignment for labels that already nearly touch the page edge.
 g['cx']=(r.x0+r.x1)/2;g['cy']=(r.y0+r.y1)/2
 if r.x0<20:g['cx']=r.x0
 if r.x1>1130:g['cx']=r.x1
 if r.y0<8:g['cy']=r.y0
 if r.y1>975:g['cy']=r.y1
 def enlarged(g):
  r=g['rect'];f=g['factor'];x=g['cx'];y=g['cy']
  return pymupdf.Rect(x+(r.x0-x)*f,y+(r.y0-y)*f,x+(r.x1-x)*f,y+(r.y1-y)*f)
 # Constrain glyphs to their existing enclosing node, where applicable.
 for d in drawings:
  box=d['rect']
  if d['fill'] is not None and box.width>30 and box.height>20 and box.contains(r):
   if box.width<600 and box.height<350:
    while g['factor']>1 and not box.contains(enlarged(g)):
     g['factor']=max(1,g['factor']-.02)
 for l in g['lines']:l['group']=g
# Avoid new collisions with neighboring labels, without relocating any text.
for _ in range(60):
 changed=False
 for i,a in enumerate(groups):
  ar=enlarged(a)
  for b in groups[:i]:
   br=enlarged(b)
   if ar.intersects(br) and not a['rect'].intersects(b['rect']):
    for g in (a,b):
     if g['factor']>1.01:g['factor']=max(1,g['factor']-.02);changed=True
 if not changed:break
for g in groups:
 r=g['rect'];label=''.join(s['text'] for l in g['lines'] for s in l['spans'])
 if r.y0>775 and r.x0>350 and (label in ['Low gain','Middle gain','High gain','VIS','HPC','BG'] or label.startswith('γ=')):
  g['factor']=14/max(s['size'] for l in g['lines'] for s in l['spans'])
  g['cx']=r.x0
# Use consistent label sizes throughout panel a, retaining smaller math notation.
for g in groups:
 r=g['rect']
 if r.x1>=635 or r.y1>=400:continue
 label=' '.join(s['text'] for l in g['lines'] for s in l['spans']).strip()
 size=max(s['size'] for l in g['lines'] for s in l['spans'])
 if label=='a':continue
 target=18 if label.startswith('Delayed four-module') else (11 if '→' in label else 14)
 g['factor']=target/size
# Use a shared type hierarchy for every module in panel b.
for g in groups:
 r=g['rect']
 if r.x0<=640 or r.y1>=713:continue
 label=' '.join(s['text'] for l in g['lines'] for s in l['spans']).strip()
 size=max(s['size'] for l in g['lines'] for s in l['spans'])
 if label=='b':continue
 if any(label.startswith(x+':') for x in ['VIS','HPC','BG','MOTOR']):target=20.58
 elif label in ['VIS','HPC','BG','MOTOR','V','H','M','V/H']:target=13
 elif label.startswith('Inputs to') or label in ['Predicted visual input','Successors of received','sensory features','Reward-event predictions','Next velocity command','Value estimate']:target=12
 elif label=='tanh':target=9
 elif 'recurrent' in label:target=9
 elif label in ['sender heads','sender head','critic head','delayed','motor copy','FeatureShort','Long','...'] or '∆' in label or label.startswith('H'):target=9.5
 else:target=11
 g['factor']=1.15*target/size
 # Uniform input/output annotation size, separate from module names and math.
 label=' '.join(label.split())
 if (label.startswith('Inputs to') or label in [
     'Predicted visual input','Successors of received sensory features',
     'Successors of received','sensory features','Reward-event predictions',
     'Next velocity command','Value estimate','Learned context',
     'context + reward tag','context +','reward tag','context message','context','message',
     'PPO message','actor: bounded speed','critic head','delayed','motor copy']):
  g['factor']=15/size
  if label in ['Learned context','context + reward tag','context +','reward tag',
               'context message','context','message','PPO message','delayed','motor copy']:
   g['cx']=r.x0
def expanded_y(x,y):
 if y>=713:return y+100
 if x>=635:return y*(793/713)+(20 if y>=375 else 0)
 return y*1.2 if y<400 else y+80
for g in groups:
 label=' '.join(s['text'] for l in g['lines'] for s in l['spans'])
 if label.startswith(('Delayed four-module','Training the VIS')) or label in ['Training return','Motor velocity by gain','BG reward expectation','Module training losses']:
  g['factor']=23.67/max(s['size'] for l in g['lines'] for s in l['spans'])
root=ET.fromstring(page.get_svg_image(text_as_path=True))
root.set('height','1087')
root.set('width','1245')
root.set('viewBox','0 0 1245 1087')
visible=[(ch['origin'][0],ch['origin'][1],ch['c']) for block in page.get_text('rawdict')['blocks'] for line in block.get('lines',[]) for span in line['spans'] for ch in span['chars']]
selected=[]
for el in root.iter():
 if 'data-text' not in el.attrib:continue
 vals=[float(v) for v in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',el.get('transform',''))]
 if len(vals)!=6:continue
 a,b,c,d,x,y=vals
 if not any(abs(x-vx)<.15 and abs(y-vy)<.15 and el.get('data-text')==ch for vx,vy,ch in visible):continue
 candidates=[l for l in lines if l['rect'].x0-2<=x<=l['rect'].x1+2 and l['rect'].y0-2<=y<=l['rect'].y1+2]
 if not candidates:continue
 l=min(candidates,key=lambda l:min(abs(y-s['origin'][1])+abs(x-s['origin'][0])*.01 for s in l['spans']))
 label=''.join(span['text'] for span in l['spans'])
 if l['rect'].x0>900 and l['rect'].y1<713 and label.strip() in ['Learned context','context','message','context message','PPO message','context +','reward tag']:continue
 if label=='actor: bounded speed':continue
 if is_subplot_title(l):continue
 # Input labels are drawn once by draw_inputs, at their final uniform size.
 if 650<l['rect'].x0<805 and l['rect'].y1<713:continue
 if l in axis_labels:continue
 if l['rect'].y0>775 and l['rect'].x0>350 and (label in ['Low gain','Middle gain','High gain','VIS','HPC','BG'] or label.startswith('γ=')):continue
 if 'sender head' in label.lower():continue
 if l['rect'].x1<630 and (
     label.strip()=='Transmission delay'
     or (465<l['rect'].x0<590 and 365<l['rect'].y0<405)
 ):
  continue
 label_text=''.join(span['text'] for span in l['spans'])
 if l['rect'].x0<220 and label_text in ['Motor','efference']:continue
 if '(learned input only)' in label_text or (l['rect'].x0>640 and label_text in ['FeatureShort','PPO message']):continue
 g=l['group'];f=g['factor'];cx=g['cx'];cy=g['cy']
 bg_shift=10 if (264<l['rect'].x0 and l['rect'].x1<378 and 101<l['rect'].y0<199) else 0
 if label_text=='HPC context' and 380<l['rect'].x0<460 and 140<l['rect'].y0<160:bg_shift=15
 if label_text=='motor copy' and l['rect'].x0>1000:y+=10/f
 if l['rect'].x0>640 and any(label_text.startswith(name+':') for name in ['VIS','HPC','BG','MOTOR']):
  y-=(13 if label_text.startswith('HPC:') else 5)/f
  # Align all four module headings to the same left edge.
  bg_shift+=740-(cx+f*(l['rect'].x0-cx))
 el.set('transform',f'matrix({a*f},{b*f},{c*f},{d*f},{cx+f*(x-cx)+bg_shift},{expanded_y(cx,cy)+f*(y-cy)})')
 selected.append(el)
for child in list(root):
 if not child.tag.endswith('defs'):root.remove(child)
for el in selected:root.append(el)
ET.register_namespace('', 'http://www.w3.org/2000/svg')
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
svg=ET.tostring(root)
with pymupdf.open(stream=svg,filetype='svg') as vector:
 glyph_pdf=vector.convert_to_pdf()
for l in lines:page.add_redact_annot(l['rect'],fill=False)
page.apply_redactions(images=0,graphics=0)
# Expand diagram height while keeping glyph proportions and the lower plots unchanged.
expanded=pymupdf.open();newpage=expanded.new_page(width=1245,height=1087)
for source,target in [
 (pymupdf.Rect(0,0,635,400),pymupdf.Rect(0,0,635,480)),
 (pymupdf.Rect(0,400,635,713),pymupdf.Rect(0,480,635,793)),

 (pymupdf.Rect(635,0,1152,375),pymupdf.Rect(635,0,1152,375*793/713)),
 (pymupdf.Rect(635,375,1152,713),pymupdf.Rect(635,375*793/713+20,1152,813)),
 (pymupdf.Rect(0,713,1152,987),pymupdf.Rect(0,813,1152,1087))]:
 newpage.show_pdf_page(target,doc,0,clip=source,keep_proportion=False)
 xref=newpage.get_contents()[-1]
 content=expanded.xref_stream(xref)
 clip=f'q {target.x0} {1087-target.y1} {target.width} {target.height} re W n\n'.encode()
 expanded.update_stream(xref,clip+content+b'\nQ')
page=newpage;doc=expanded
# Remove the standalone clock key beneath panel a's title.
page.draw_rect(pymupdf.Rect(263,38,277,54),color=None,fill=(1,1,1))
# Nudge the BG artwork right by ten points and reconnect its pathways.
bg_area=pymupdf.Rect(263,120,378.5,240)
with pymupdf.open(stream=doc.tobytes(),filetype='pdf') as snapshot:
 page.draw_rect(bg_area,color=None,fill=(1,1,1))
 page.draw_rect(pymupdf.Rect(379,158,397,167),color=None,fill=(1,1,1))
 page.show_pdf_page(bg_area+(10,0,10,0),snapshot,0,clip=bg_area)
blue=(0,0,.8);purple=(.37647,0,.37647);green=(0,.6,0)
page.draw_rect(pymupdf.Rect(252,158,272,167),color=None,fill=(1,1,1))
page.draw_line((250,162.73),(269,162.73),color=blue,width=2)
page.draw_polyline([(265,160.7),(269,162.73),(265,164.7)],color=blue,width=2)
page.draw_line((392,162.73),(399,162.73),color=purple,width=2)
page.draw_polyline([(396,160.7),(392,162.73),(396,164.7)],color=purple,width=2)
page.draw_rect(pymupdf.Rect(319,240,332,277),color=None,fill=(1,1,1))
page.draw_polyline([(330.73,239),(330.73,275.2),(449.48,275.2)],color=green,width=2)
# Restore the physical-system outline obscured by the removed actuation label.
for drawing in drawings:
 r=drawing['rect']
 if 300<r.y0<350 and r.width>200 and r.x1<630:
  shape=page.new_shape()
  def physical_point(p):return pymupdf.Point(p.x,p.y*1.2)
  for item in drawing['items']:
   if item[0]=='l':shape.draw_line(physical_point(item[1]),physical_point(item[2]))
   elif item[0]=='c':shape.draw_bezier(*(physical_point(p) for p in item[1:]))
   elif item[0]=='re':shape.draw_rect(pymupdf.Rect(item[1].x0,item[1].y0*1.2,item[1].x1,item[1].y1*1.2))
  shape.finish(color=drawing['color'],width=drawing['width'],closePath=drawing['closePath'])
  shape.commit()
# Restore the dashed pathway beneath the former vertical label's white backing.
page.draw_line((183.5,218),(183.5,256),color=pymupdf.sRGB_to_pdf(13395456),
               width=2,dashes='[7 3] 0')
with pymupdf.open(stream=glyph_pdf,filetype='pdf') as glyphs:page.show_pdf_page(page.rect,glyphs,0)
from matplotlib.font_manager import FontProperties, findfont
motor_font_path=findfont(FontProperties(family='DejaVu Sans'))
motor_font=pymupdf.Font(fontfile=motor_font_path)
# Rebuild legends with 18-point row spacing and matching line keys.
legend_specs=[
 (360.17,382.6,991,[('Low gain','#377eb8'),('Middle gain','#ff7f0e'),('High gain','#38976d')],(997,1026)),
 (649.78,672.2,886,[('γ=0.5','#377eb8'),('γ=0.8','#ff7f0e'),('γ=0.95','#38976d'),('γ=0.99','#d62728')],(878,920)),
 (1088.68,1111.1,886,[('VIS','#0000b3'),('HPC','#600060'),('BG','#009900')],(878,908)),
]
for key_x,text_x,first_y,entries,old_y in legend_specs:
 page.draw_rect(pymupdf.Rect(key_x-1,old_y[0],key_x+17,old_y[1]),color=None,fill=(1,1,1))
 for row,(text,hex_color) in enumerate(entries):
  baseline=first_y+18*row
  color=tuple(int(hex_color[i:i+2],16)/255 for i in (1,3,5))
  page.draw_line((key_x,baseline-5),(key_x+16,baseline-5),color=color,width=1.5)
  page.insert_text((text_x,baseline),text,fontname='legend_regular',fontfile=motor_font_path,fontsize=14)
for line in axis_labels:
 text=''.join(s['text'] for s in line['spans']);r=line['rect']
 cx=(r.x0+r.x1)/2;cy=expanded_y(cx,(r.y0+r.y1)/2)
 if r.height>r.width:
  parts={'Motor command (cm/step)':['Motor command','(cm/step)'],
         'Expected discounted reward':['Expected discounted','reward']}.get(text,[text])
  for row,part in enumerate(parts):
   px=cx+5+(row-(len(parts)-1)/2)*17-(20 if len(parts)>1 else 0)
   page.insert_text((px,cy+motor_font.text_length(part,fontsize=16)/2),part,
                    fontname='axis_label',fontfile=motor_font_path,fontsize=16,rotate=90)
 else:
  page.insert_text((cx-motor_font.text_length(text,fontsize=16)/2,cy+5),text,
                   fontname='axis_label',fontfile=motor_font_path,fontsize=16)
title_font_path=findfont(FontProperties(family='DejaVu Sans',weight='bold'))
title_font=pymupdf.Font(fontfile=title_font_path)
for line in subplot_titles:
 text=''.join(s['text'] for s in line['spans'])
 r=line['rect'];cx=(r.x0+r.x1)/2;cy=(r.y0+r.y1)/2
 module_title=any(text.startswith(name+':') for name in ['VIS','HPC','BG','MOTOR'])
 parts=[text]
 size=17.6
 ty=expanded_y(cx,cy)+5
 if module_title:ty-=13 if text.startswith('HPC:') else 5
 for part in parts:
  tx=740 if module_title else cx-title_font.text_length(part,fontsize=size)/2
  page.insert_text((tx,ty),part,fontname='subplot_title_bold',fontfile=title_font_path,
                   fontsize=size,color=(0,0,0))
  ty+=24
motor_label='Motor efference'
page.insert_text((365-motor_font.text_length(motor_label,fontsize=14)/2,322),
                 motor_label,fontname='motor_efference_label',fontfile=motor_font_path,
                 fontsize=14,color=pymupdf.sRGB_to_pdf(13395456))
from figure4_uniform_inputs import draw_inputs
draw_inputs(page, yscale=793/713, fontscale=1.15, lower_gap=20)
data=doc.tobytes(garbage=4,deflate=True)
FIG.write_bytes(data)
with pymupdf.open(stream=data,filetype='pdf') as result:
 result[0].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(OUT/'figure4_larger_fonts.png')
print('Scaled',len(groups),'text groups; standardized panel b input arrows.')
