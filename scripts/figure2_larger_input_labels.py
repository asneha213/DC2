"""Enlarge input and output text while preserving every arrow endpoint."""
import re
import xml.etree.ElementTree as ET
import pymupdf

def enlarge_inputs(page):
 regions=[pymupdf.Rect(449,57,556,113),pymupdf.Rect(449,134,556,161),
          pymupdf.Rect(455,250,560,338),pymupdf.Rect(455,364,561,389),
          pymupdf.Rect(695,69,830,151),pymupdf.Rect(705,269,825,322)]
 lines=[]
 for b in page.get_text('dict')['blocks']:
  for l in b.get('lines',[]):
   r=pymupdf.Rect(l['bbox'])
   if any(q.contains(r) for q in regions):lines.append((r,l))
 groups=[pymupdf.Rect(r) for r,l in lines]
 again=True
 while again:
  again=False
  for i,a in enumerate(groups):
   for j,b in enumerate(groups[:i]):
    if min(a.y1,b.y1)>max(a.y0,b.y0) and max(a.x0-b.x1,b.x0-a.x1,0)<10:
     groups[j]=a|b;groups.pop(i);again=True;break
   if again:break
 # Center each input label within its box, including mathematical subscripts.
 def delay_line(r,l):
  text=''.join(span['text'] for span in l['spans'])
  return 'delay' in text or any(lo<=r.y0 and r.y1<=hi for lo,hi in [(102,113),(148.7,160),(254,265),(377,389)])
 centered={}
 for key,area,target in [('physical',pymupdf.Rect(449,57,556,79),(490.83,69.4)),
                         ('reference',pymupdf.Rect(449,80,556,104),(490.825,95.0)),
                         ('copy',pymupdf.Rect(449,134,556,153),(495.83,147.675)),
                         ('reward',pymupdf.Rect(480,364,530,378),(501.83,375.355))]:
  bounds=None
  for r,l in lines:
   if not area.contains(r) or delay_line(r,l):continue
   g=next(g for g in groups if g.contains(r));cx=(g.x0+g.x1)/2;cy=(g.y0+g.y1)/2
   shift=-14 if r.y0<102 else -5
   q=pymupdf.Rect(cx+1.25*(r.x0-cx)+shift,cy+1.25*(r.y0-cy),cx+1.25*(r.x1-cx)+shift,cy+1.25*(r.y1-cy))
   bounds=q if bounds is None else bounds|q
  centered[key]=(area,target[0]-(bounds.x0+bounds.x1)/2,target[1]-(bounds.y0+bounds.y1)/2)
 root=ET.fromstring(page.get_svg_image(text_as_path=True))
 visible=[(ch['origin'][0],ch['origin'][1],ch['c']) for b in page.get_text('rawdict')['blocks'] for l in b.get('lines',[]) for s in l['spans'] for ch in s['chars']]
 glyphs=[]
 for el in root.iter():
  if 'data-text' not in el.attrib:continue
  v=[float(n) for n in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',el.get('transform',''))]
  if len(v)!=6:continue
  a,b,c,d,x,y=v
  if not any(abs(x-vx)<.1 and abs(y-vy)<.1 and el.get('data-text')==t for vx,vy,t in visible):continue
  matches=[(r,l) for r,l in lines if r.x0-1<=x<=r.x1+1 and r.y0-1<=y<=r.y1+1]
  if not matches:continue
  r,l=min(matches,key=lambda pair:min(abs(y-s['origin'][1])+abs(x-s['origin'][0])*.01 for s in pair[1]['spans']))
  # Suppress the explicit delay annotations, including their separate subscripts.
  text=''.join(span['text'] for span in l['spans'])
  delay_bands=[(102,113),(148.7,160),(254,265),(377,389)]
  if 'delay' in text or any(lo<=r.y0 and r.y1<=hi for lo,hi in delay_bands):continue
  g=next(g for g in groups if g.contains(r));cx=(g.x0+g.x1)/2;cy=(g.y0+g.y1)/2
  f=1.15 if r.x0>690 else 1.25
  shift=0 if r.x0>690 else (-14 if r.y0<102 else -5)
  dx=dy=0
  for area,offset_x,offset_y in centered.values():
   if area.contains(r):dx,dy=offset_x,offset_y;break
  el.set('transform',f'matrix({a*f},{b*f},{c*f},{d*f},{cx+f*(x-cx)+shift+dx},{cy+f*(y-cy)+dy})')
  glyphs.append(el)
 for child in list(root):
  if not child.tag.endswith('defs'):root.remove(child)
 for el in glyphs:root.append(el)
 ET.register_namespace('','http://www.w3.org/2000/svg');ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
 with pymupdf.open(stream=ET.tostring(root),filetype='svg') as svg:overlay=svg.convert_to_pdf()
 for r,l in lines:page.add_redact_annot(r,fill=False)
 page.apply_redactions(images=0,graphics=0)
 # Preserve right-hand edges and all plotted content; widen leftwards by 14pt.
 for x,y0,y1,fill,color,width in [
  (459.34,57.89,76.45,(.92,.92,1),(0,0,.55),1.2),
  (454.25,83.27,101.83,(.92,.92,1),(0,0,.55),1.2),
  (450.26,135.13,160.22,(1,.945,.89),(.8,.4,0),1.2),
  (456.43,240.27,341.25,(.92,.96,.96),(0,.35,.35),1.7),
  (456.26,362.07,388.64,(.93,1,.93),(0,.45,0),.5)]:
  left=x-(24 if y0<100 else 14);r=2.5
  page.draw_rect(pymupdf.Rect(left-1,y0-1,x+5,y1+1),color=None,fill=(1,1,1))
  page.draw_rect(pymupdf.Rect(left,y0,x+5,y1),color=None,fill=fill)
  sh=page.new_shape()
  sh.draw_line((x+5,y0),(left+r,y0))
  sh.draw_bezier((left+r,y0),(left,y0),(left,y0),(left,y0+r))
  sh.draw_line((left,y0+r),(left,y1-r))
  sh.draw_bezier((left,y1-r),(left,y1),(left,y1),(left+r,y1))
  sh.draw_line((left+r,y1),(x+5,y1))
  sh.finish(color=color,width=width,closePath=False);sh.commit()
 # Clear the small white formula backings left behind by the removed annotations.
 for rect,fill in [((439,136.5,554,159),(1,.945,.89)),
                   ((449,250,559,266),(.92,.96,.96)),
                   ((444,375,560,388),(.93,1,.93))]:
  page.draw_rect(pymupdf.Rect(rect),color=None,fill=fill)
 with pymupdf.open(stream=overlay,filetype='pdf') as labels:page.show_pdf_page(page.rect,labels,0)
