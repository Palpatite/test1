"""Show saved pixel metal in the reference image style."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from geometry.pixel_design import load_geometry, baseline_directory

root=Path(__file__).resolve().parent.parent
g=load_geometry(); output=baseline_directory(g)
grid=json.loads((output/'grid.json').read_text(encoding='utf-8'))['grid']
rows,cols=g['rows_y'],g['columns_x']
if len(grid)!=rows or any(len(row)!=cols or any(v not in (0,1) for v in row) for row in grid):
    raise ValueError('Saved grid does not match geometry')
fig,ax=plt.subplots(figsize=(11,10),constrained_layout=True)
p=g['pixel_size']; r=g['optimization_region']; s=g['substrate']; fw=g['feed']['width_nominal']
fl=g['feed']['length']; pad=g['feed']['pad_size']; left=r['x_min']-fl-pad/2; right=r['x_max']+fl+pad/2
ax.add_patch(Rectangle((s['x_min'],s['y_min']),s['x_max']-s['x_min'],s['y_max']-s['y_min'],facecolor='#aaa9ad',edgecolor='#494950',linewidth=1.5))
ax.add_patch(Rectangle((r['x_min']-g['feed']['length'],-fw/2),g['feed']['length'],fw,facecolor='#ffa500',edgecolor='#a35b00',linewidth=.8))
ax.add_patch(Rectangle((r['x_max'],-fw/2),g['feed']['length'],fw,facecolor='#ffa500',edgecolor='#a35b00',linewidth=.8))
for x in (left,right): ax.add_patch(Rectangle((x-pad/2,-pad/2),pad,pad,facecolor='#ffa500',edgecolor='#a35b00',linewidth=.8))
for j,row in enumerate(grid):
    for i,v in enumerate(row):
        ax.add_patch(Rectangle((r['x_min']+i*p,r['y_min']+j*p),p,p,facecolor='#ffa500' if v else '#aaa9ad',edgecolor='#68686d',linewidth=.3))
ax.plot([left,right],[0,0],'o',color='#c51d24',markersize=3,zorder=5)
height=r['y_max']-r['y_min']; width=r['x_max']-r['x_min']; centre=(r['x_min']+r['x_max'])/2
ax.annotate('Port 1 / Input',xy=(left,0),xytext=(left-.35,.35*height),arrowprops={'arrowstyle':'->','color':'#c51d24'},color='#a00',fontsize=12,ha='center')
ax.annotate('Port 2 / Output',xy=(right,0),xytext=(right+.35,.35*height),arrowprops={'arrowstyle':'->','color':'#c51d24'},color='#a00',fontsize=12,ha='center')
ax.annotate('',xy=(r['x_min'],r['y_min']-.3),xytext=(r['x_max'],r['y_min']-.3),arrowprops={'arrowstyle':'<->'})
ax.text(centre,r['y_min']-.55,f'{width:g} × {height:g} mm pixel region',ha='center',fontsize=12)
ax.text(centre,r['y_max']+.35,f'{cols} columns × {rows} rows, {p*1000:g} μm per pixel',ha='center',fontsize=15)
ax.set_xlim(left-.7,right+.7);ax.set_ylim(r['y_min']-.7,r['y_max']+.65);ax.set_aspect('equal');ax.axis('off')
out=root/'picture'/'actual_copper.png';fig.savefig(out,dpi=200);print(f'{out}  metal_pixels={sum(map(sum,grid))}')
