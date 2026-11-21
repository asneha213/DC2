"""Place recurrent-state annotations and loops inside Figure 2b modules."""
import io
import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw_recurrence(page):
 fig=plt.figure(figsize=(864/72,812.25/72));fig.patch.set_alpha(0)
 plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
 for x0,x1,y0,bottom,label_y,external,fill,color,letter in [
  (590.16,647.47,137,154.5,150.2,(568,157,677,171),(.91,.91,1),(0,0,.55),'A'),
  (598.62,652.65,324,341.25,337.1,(574,343,679,365),(1,.95,.9),(.7,.35,0),'B')]:
  # Clear the old loop without touching neural nodes or the outer side borders.
  page.draw_rect(pymupdf.Rect(x0-4,y0-1,x1+4,bottom),color=None,fill=fill)
  page.draw_rect(pymupdf.Rect(x0-4,bottom+1,x1+4,external[3]),color=None,fill=(1,1,1))
  page.draw_rect(pymupdf.Rect(external),color=None,fill=(1,1,1))
  # Restore the short bottom-border segment crossed by the original loop.
  border=(0,0,.7) if letter=='A' else (.8,.4,0)
  page.draw_line((x0-5,bottom),(x1+5,bottom),color=border,width=1.7)
  y1=y0+7;r=2.5
  shape=page.new_shape()
  shape.draw_line((x1,y0),(x1,y1-r))
  shape.draw_bezier((x1,y1-r),(x1,y1),(x1,y1),(x1-r,y1))
  shape.draw_line((x1-r,y1),(x0+r,y1))
  shape.draw_bezier((x0+r,y1),(x0,y1),(x0,y1),(x0,y1-r))
  shape.draw_line((x0,y1-r),(x0,y0+1))
  shape.finish(color=color,width=1.4,closePath=False,lineCap=1,lineJoin=1);shape.commit()
  page.draw_polyline([(x0-1.8,y0+3),(x0,y0-1),(x0+1.8,y0+3)],color=color,fill=color,width=.4,closePath=True)
  fig.text(((x0+x1)/2)/864,1-label_y/812.25,
           rf'recurrent $h^{{{letter}}}_{{t-1}}\rightarrow h^{{{letter}}}_t$',
           fontsize=6.7,ha='center',va='baseline',color=color)
 for x,y,label,color in [(242,126,r'$\tau_{sm}$',(0,.35,.35)),(242,171,r'$\tau_{ms}$',(.8,.4,0)),(137,289,r'$\tau_s$',(0,0,.7)),(342,289,r'$\tau_a$',(.8,.4,0))]:
  fig.text(x/864,1-y/812.25,label,fontsize=10,ha='left',va='baseline',color=color)
 buf=io.BytesIO();fig.savefig(buf,format='pdf',transparent=True);plt.close(fig)
 with pymupdf.open(stream=buf.getvalue(),filetype='pdf') as labels:
  page.show_pdf_page(page.rect,labels,0)
