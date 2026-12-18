import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
FIG_DIR = os.path.expanduser('~/georag/ppt_figures'); os.makedirs(FIG_DIR, exist_ok=True)
DARK='#21384F'; BLUE='#2B5D8A'; BLUE_FILL='#DCE6F0'; AMBER='#B07A1E'; AMBER_FILL='#F2E6CC'; GREY='#5E6B78'; GREY_FILL='#EEF1F4'; INK='#1A1A1A'
plt.rcParams.update({'font.family':'DejaVu Serif'})
fig, ax = plt.subplots(figsize=(11, 11)); ax.set_xlim(0,10); ax.set_ylim(0,12); ax.axis('off')
def box(ax,cx,cy,w,h,title,sub,kind):
    if kind=='blue': fc,ec,tc=BLUE_FILL,BLUE,DARK
    elif kind=='amber': fc,ec,tc=AMBER_FILL,AMBER,'#5C3F0E'
    else: fc,ec,tc=GREY_FILL,GREY,INK
    lw=2.2 if kind in ('blue','amber') else 1.1
    ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle='round,pad=0.02,rounding_size=0.10',facecolor=fc,edgecolor=ec,linewidth=lw,zorder=3))
    if sub:
        ax.text(cx,cy+0.16,title,ha='center',va='center',fontsize=12.5,fontweight='bold',color=tc,zorder=4)
        ax.text(cx,cy-0.20,sub,ha='center',va='center',fontsize=10.5,color=tc,zorder=4)
    else:
        ax.text(cx,cy,title,ha='center',va='center',fontsize=12.5,fontweight='bold',color=tc,zorder=4)
def arrow(ax,x,y1,y2):
    ax.add_patch(FancyArrowPatch((x,y1),(x,y2),arrowstyle='-|>',mutation_scale=16,color=GREY,linewidth=1.4,zorder=2))
L,R=2.7,7.3; W,H=3.6,0.92
ax.text(L,11.55,'GeoRAG (baseline)',ha='center',fontsize=15,fontweight='bold',color=DARK)
ax.text(L,11.18,'R@1 = 0.650',ha='center',fontsize=12,color=GREY,style='italic')
ax.text(R,11.55,'GeoRAG (full)',ha='center',fontsize=15,fontweight='bold',color=BLUE)
ax.text(R,11.18,'R@1 = 0.711',ha='center',fontsize=12,color=BLUE,style='italic')
by=[10.4,9.0,7.6,6.2,4.8]
box(ax,L,by[0],W,H,'Multilingual query','','grey')
box(ax,L,by[1],W,H,'Single-encoder retrieval','dense embeddings only','grey')
box(ax,L,by[2],W,H,'Knowledge augmentation','KB + Wikipedia','grey')
box(ax,L,by[3],W,H,'LLM generation','predicted entity','grey')
box(ax,L,by[4],W,H,'Grounded result','','grey')
for i in range(len(by)-1): arrow(ax,L,by[i]-H/2,by[i+1]+H/2)
ry=[10.4,9.0,7.6,6.2,4.8,3.4,2.0]
box(ax,R,ry[0],W,H,'Multilingual query','','grey')
box(ax,R,ry[1],W,H,'Hybrid retrieval + fusion','dense + sparse + BM25 (RRF)','blue')
box(ax,R,ry[2],W,H,'Cross-encoder reranker','BGE-reranker  (+2.7 pp *)','blue')
box(ax,R,ry[3],W,H,'Knowledge augmentation','multi-source + fusion','grey')
box(ax,R,ry[4],W,H,'LLM generation','predicted entity','grey')
box(ax,R,ry[5],W,H,'Verification stage','coord + disambig  (n.s.)','amber')
box(ax,R,ry[6],W,H,'Grounded result','','grey')
for i in range(len(ry)-1): arrow(ax,R,ry[i]-H/2,ry[i+1]+H/2)
ly=0.7
def chip(x,fc,ec,label):
    ax.add_patch(FancyBboxPatch((x,ly-0.13),0.30,0.26,boxstyle='round,pad=0.01,rounding_size=0.05',facecolor=fc,edgecolor=ec,linewidth=1.6,zorder=3))
    ax.text(x+0.42,ly,label,ha='left',va='center',fontsize=10.5,color=INK)
chip(0.5,BLUE_FILL,BLUE,'New - significant gain')
chip(3.9,AMBER_FILL,AMBER,'New - no significant gain')
chip(7.5,GREY_FILL,GREY,'Shared with baseline')
ax.text(5,0.05,'* statistically significant component (McNemar, Holm-corrected, p < 0.05)',ha='center',fontsize=9.5,color=GREY,style='italic')
fig.tight_layout()
out=os.path.join(FIG_DIR,'13_pipeline_comparison.png')
fig.savefig(out,dpi=300,bbox_inches='tight',facecolor='white'); print('Saved:',out)
