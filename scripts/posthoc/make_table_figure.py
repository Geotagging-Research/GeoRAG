import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
INK='#1A1A1A'; DARK='#21384F'; BLUE='#2B5D8A'; HEROBG='#DCE6F0'; ALT='#F4F6F9'; HEAD='#21384F'; GRID='#C9D2DC'
ROWS=[('tfidf','TF-IDF'),('bm25','BM25'),('bge_sparse','BGE-M3 Sparse'),('bge_dense','BGE-M3 Dense'),('bge_colbert','BGE-M3 ColBERT'),('labse','LaBSE'),('me5_large','mE5-large'),('translate_ret','Translate-Retrieve'),('georag_ce','GeoRAG+CE'),('georag_rag_kb','GeoRAG-KB'),('georag_rag_wiki','GeoRAG-Wiki'),('georag_v4','GeoRAG (baseline)'),('georag_v5_kb','GeoRAG (KB only)'),('georag_v5_norerank','GeoRAG (- reranker)'),('georag_v5_nocoord','GeoRAG (- coord)'),('georag_v5_nodisambig','GeoRAG (- disambig)'),('georag_v5','GeoRAG (Full)')]
HERO='georag_v5'; METRICS=['R@5','R@10','MRR@10','nDCG@10','MAP@10']
def boot_ci(x,n=2000,seed=0):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    m=x[rng.integers(0,len(x),size=(n,len(x)))].mean(axis=1)
    return np.percentile(m,2.5),np.percentile(m,97.5)
def load(k):
    f=os.path.join(RESULTS_DIR,'results_'+k+'.csv'); return pd.read_csv(f) if os.path.exists(f) else None
rows=[]
for key,label in ROWS:
    df=load(key)
    if df is None or 'R@1' not in df.columns: continue
    r1=df['R@1'].values; lo,hi=boot_ci(r1)
    rec=[label,format(r1.mean(),'.3f'),'['+format(lo,'.3f')+', '+format(hi,'.3f')+']']
    for m in METRICS: rec.append(format(df[m].mean(),'.3f') if m in df.columns else '-')
    rows.append((key,rec))
col_labels=['Method','R@1','95% CI','R@5','R@10','MRR@10','nDCG@10','MAP@10']; nrow=len(rows)
plt.rcParams.update({'font.family':'DejaVu Serif'})
fig_h=0.46*nrow+1.6
fig,ax=plt.subplots(figsize=(12.5,fig_h)); ax.axis('off')
xw=[0.26,0.10,0.16,0.095,0.095,0.10,0.105,0.095]; xpos=np.cumsum([0]+xw[:-1])
rh=1.0/(nrow+3.0); y_title=1.0-rh*0.8; y_head=1.0-rh*2.2; y0=y_head-rh
ax.text(0.5,y_title,'Main Results on GeoQueryCA  ($N=2{,}001$, 82 languages; bootstrap 95% CI on R@1)',transform=ax.transAxes,ha='center',va='center',fontsize=13,fontweight='bold',color=DARK)
ax.add_patch(plt.Rectangle((0,y_head-rh/2),1,rh,transform=ax.transAxes,facecolor=HEAD,edgecolor='none',zorder=0))
for j,(cl,xx,w) in enumerate(zip(col_labels,xpos,xw)):
    ax.text(xx+(0.01 if j==0 else w/2),y_head,cl,transform=ax.transAxes,ha='left' if j==0 else 'center',va='center',fontsize=11,fontweight='bold',color='white',zorder=2)
for i,(key,rec) in enumerate(rows):
    yy=y0-i*rh; is_hero=(key==HERO); bg=HEROBG if is_hero else (ALT if i%2 else 'white')
    ax.add_patch(plt.Rectangle((0,yy-rh/2),1,rh,transform=ax.transAxes,facecolor=bg,edgecolor='none',zorder=0))
    for j,(val,xx,w) in enumerate(zip(rec,xpos,xw)):
        ax.text(xx+(0.01 if j==0 else w/2),yy,val,transform=ax.transAxes,ha='left' if j==0 else 'center',va='center',fontsize=10,fontweight='bold' if is_hero else 'normal',color=DARK if is_hero else INK,zorder=2)
top_rule=y_head+rh/2; mid_rule=y_head-rh/2; bot_rule=y0-(nrow-1)*rh-rh/2
for yv in (top_rule,bot_rule): ax.add_line(plt.Line2D([0,1],[yv,yv],transform=ax.transAxes,color=DARK,lw=1.4,zorder=3))
ax.add_line(plt.Line2D([0,1],[mid_rule,mid_rule],transform=ax.transAxes,color=GRID,lw=0.8,zorder=3))
outs=[os.path.expanduser('~/georag/ppt_figures')]
q1=os.path.expanduser('~/georag/q1_figures')
if os.path.isdir(q1): outs.append(q1)
for od in outs:
    os.makedirs(od,exist_ok=True)
    fig.savefig(os.path.join(od,'00_main_results_table.png'),dpi=300,bbox_inches='tight',facecolor='white')
print('Saved 00_main_results_table.png to:',', '.join(outs))
