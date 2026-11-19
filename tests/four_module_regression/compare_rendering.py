from pathlib import Path
import importlib.util,json
import numpy as np
import pymupdf as fitz
ROOT=Path.cwd();out=ROOT/'artifacts/four_module_refactor/rendering';out.mkdir(exist_ok=True)
ref=ROOT/'scrap/four_module_refactor_reference_2026-11-10';source=ROOT/'results_four_module_hpc_module_only_seed18'
def load(n):
 s=importlib.util.spec_from_file_location(n,ref/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('figure4_seed18_training');m.build(out,source=source,stem='legacy4')
m=load('plot_figure6_module_only_bold');m.OUT=out;m.PAPER=out;m.DATA=source/'manuscript_replication/figure6_analysis/bold_associations.csv';m.main()
pairs=[(out/'legacy4.pdf',ROOT/'artifacts/four_module_network/figure4d_g/figure4d_g.pdf'),(out/'figure6_bold_only.pdf',ROOT/'artifacts/four_module_refactor/figure6/figure6_bold_only.pdf'),(source/'figure5abcd_hpc_module_only.pdf',ROOT/'artifacts/four_module_refactor/figure5a_d/figure5abcd_hpc_module_only.pdf'),(source/'figure5_gated_reward_outcome_analysis/timevarying_linear_selectivity_repeated_laps.pdf',ROOT/'artifacts/four_module_network/figure5i_n/timevarying_linear_selectivity_repeated_laps.pdf')]
rows=[]
for a,b in pairs:
 x=fitz.open(a);y=fitz.open(b);xp=x[0].get_pixmap();yp=y[0].get_pixmap();assert (xp.width,xp.height)==(yp.width,yp.height)
 xa=np.frombuffer(xp.samples,np.uint8);ya=np.frombuffer(yp.samples,np.uint8)
 rows.append(dict(reference=str(a),new=str(b),equal=bool(np.array_equal(xa,ya)),differing_fraction=float(np.mean(xa!=ya))))
# Current manuscript's already relabelled i–n panel group.
x=fitz.open(ROOT/'paper/brain-wide representations/figures/figure5_combined.pdf');y=fitz.open(ROOT/'artifacts/four_module_network/figure5i_n/figure5i_n.pdf')
xa=np.frombuffer(x[0].get_pixmap(clip=fitz.Rect(0,600,1152,1256)).samples,np.uint8);ya=np.frombuffer(y[0].get_pixmap().samples,np.uint8)
rows.append(dict(panel='Figure5i_n manuscript crop',equal=bool(np.array_equal(xa,ya)),differing_fraction=float(np.mean(xa!=ya))))
(out/'comparison.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
