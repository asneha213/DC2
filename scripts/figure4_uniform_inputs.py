"""Uniform input rows and clean arrows for the four Figure 4b schematics."""
import subprocess
import pymupdf

class VerticalPanel:
 def __init__(self,page,scale,gap=0):self.page=page;self.scale=scale;self.gap=gap
 def mapped_y(self,y):return y*self.scale+(self.gap if y>=375 else 0)
 def point(self,p):return (p[0],self.mapped_y(p[1]))
 def insert_font(self,**kw):return self.page.insert_font(**kw)
 def insert_text(self,p,*args,**kw):return self.page.insert_text(self.point(p),*args,**kw)
 def draw_rect(self,r,**kw):return self.page.draw_rect(pymupdf.Rect(r.x0,self.mapped_y(r.y0),r.x1,self.mapped_y(r.y1)),**kw)
 def draw_circle(self,p,*args,**kw):return self.page.draw_circle(self.point(p),*args,**kw)
 def draw_line(self,a,b,**kw):return self.page.draw_line(self.point(a),self.point(b),**kw)
 def draw_polyline(self,points,**kw):return self.page.draw_polyline([self.point(p) for p in points],**kw)

def draw_inputs(page,yscale=1,fontscale=1,lower_gap=0):
 page=VerticalPanel(page,yscale,lower_gap)
 regular=subprocess.check_output(['kpsewhich','cmss10.pfb'],text=True).strip()
 bold=subprocess.check_output(['kpsewhich','cmssbx10.pfb'],text=True).strip()
 page.insert_font(fontname='inputregular',fontfile=regular)
 page.insert_font(fontname='inputbold',fontfile=bold)
 font=pymupdf.Font(fontfile=regular);bf=pymupdf.Font(fontfile=bold)
 blue=(0,0,.7);purple=(.4,0,.4);orange=(.85,.4,0);green=(0,.6,0);gray=(.3,.3,.3)
 rows=[('VIS',blue,40,[(74,'V','visual scene',blue,False),(110,'M','motor copy',orange,True),(145,'H','HPC context',purple,True)]),
       ('HPC',purple,232,[(274,'M','motor copy',orange,True),(318,'V','VIS context',blue,True)]),
       ('BG',green,403,[(438,'V','VIS context',blue,True),(473,'H','HPC context',purple,True),(508,'r','reward tag',blue,True)]),
       ('MOTOR',orange,574,[(608,'V','VIS context',blue,True),(637,'H','HPC context',purple,True),(666,'BG','BG context',green,True),(695,'Δ','last command + change',gray,False)])]
 for name,col,top,inputs in rows:
  # Input artwork only: leave module boxes and their internals intact.
  page.draw_rect(pymupdf.Rect(657,top-5,804.5,min(712,inputs[-1][0]+(44 if name=='HPC' else 16))),color=None,fill=(1,1,1))
  heading='Inputs to '+name
  page.insert_text((730-bf.text_length(heading,fontsize=15)/2,top+9),heading,fontname='inputbold',fontsize=15,color=col)
  for y,symbol,label,color,dashed in inputs:
   x=688;r=11.5
   fill=tuple(.9+.1*c for c in color)
   page.draw_circle((x,y),r,color=color,fill=fill,width=1.35)
   if symbol=='Δ':
    page.draw_polyline([(x,y-5),(x-4.5,y+4),(x+4.5,y+4),(x,y-5)],color=color,width=.9)
   else:
    size=(13 if symbol!='BG' else 10.5)*fontscale
    page.insert_text((x-font.text_length(symbol,fontsize=size)/2,y+size*.34),symbol,fontname='inputregular',fontsize=size,color=color)
   start=701;end=803;yline=y+3
   page.draw_line((start,yline),(end-5,yline),color=color,width=1.35,dashes='[3 2] 0' if dashed else None)
   page.draw_polyline([(end-6,yline-2.4),(end,yline),(end-6,yline+2.4)],color=color,fill=color,closePath=True,width=.6)
   # Text sits above the shaft, so no opaque mask interrupts the arrow.
   size=15
   if label=='last command + change':
    # Longest input is split consistently with the original wording.
    label='last command';extra='+ change'
    page.insert_text((748-font.text_length(extra,fontsize=15)/2,y+14),extra,fontname='inputregular',fontsize=15,color=(0,0,0))
   page.insert_text((750-font.text_length(label,fontsize=size)/2,y-3),label,fontname='inputregular',fontsize=size,color=(0,0,0))

 # Match auxiliary labels to the same sans-serif type used throughout the panel.
 page.insert_text((936,246),'Feature',fontname='inputregular',fontsize=9*fontscale,color=(.3,.3,.3))
 page.insert_text((976,246),'Short',fontname='inputregular',fontsize=9*fontscale,color=(.3,.3,.3))

 # Show each efference-copy recipient explicitly, like the other output heads.
 page.draw_rect(pymupdf.Rect(1065,596,1151,708),color=None,fill=(1,1,1))
 page.draw_rect(pymupdf.Rect(970,649,1082,668),color=None,fill=(1,1,1))
 page.insert_text((980,663),'Value estimate',fontname='inputbold',fontsize=15,color=(0,.35,.35))
 page.draw_polyline([(1062,625),(1080,625),(1080,606),(1088,606)],color=orange,width=1.5,dashes='[3 2] 0')
 page.draw_polyline([(1080,625),(1080,651),(1088,651)],color=orange,width=1.5,dashes='[3 2] 0')
 for y,label,col in [(606,'VIS',blue),(651,'HPC',purple)]:
  page.draw_circle((1105,y),16,color=col,fill=tuple(.9+.1*c for c in col),width=1.6)
  page.draw_polyline([(1084,y-2.5),(1089,y),(1084,y+2.5)],color=orange,fill=orange,closePath=True,width=.6)
  page.insert_text((1105-bf.text_length(label,fontsize=13)/2,y+4.5),label,fontname='inputbold',fontsize=13,color=col)
 for y,label in [(680,'Efference'),(696,'copy')]:
  page.insert_text((1105-font.text_length(label,fontsize=15)/2,y),label,fontname='inputregular',fontsize=15,color=orange)

 # Place output headings beside their outgoing recipient heads.
 for name,col,x,y in [('VIS',blue,1060,139),('HPC',purple,1060,322),('BG',green,1060,497),('MOTOR',orange,1132,625)]:
  for row,label in enumerate(['Outputs from',name]):
   page.insert_text((x,y+row*17),label,fontname='inputbold',fontsize=15,color=col)
