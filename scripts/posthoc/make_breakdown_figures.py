import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
FIG_DIR     = os.path.expanduser('~/georag/ppt_figures')
os.makedirs(FIG_DIR, exist_ok=True)
INK='#1A1A1A'; DARK='#21384F'; BLUE='#2B5D8A'; MIDBLUE='#5B8AB0'; LIGHTBLUE='#A9C3D9'; GREY='#8C99A6'; NEUTRAL='#B8AE9C'; AXIS='#5E6B78'; GRID='#E8EBEF'
plt.rcParams.update({'figure.dpi':120,'savefig.dpi':300,'font.family':'DejaVu Serif','axes.edgecolor':'#B6BEC7','axes.titlecolor':DARK,'text.color':INK,'axes.labelcolor':DARK,'xtick.color':AXIS,'ytick.color':AXIS})
def style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#B6BEC7'); ax.spines['bottom'].set_color('#B6BEC7')
    ax.yaxis.grid(True,color=GRID,lw=0.9,zorder=0); ax.set_axisbelow(True)
def boot_ci(x,n=2000,seed=0):
    x=np.asarray(x,float)
    if len(x)==0: return 0,0,0
    rng=np.random.default_rng(seed); m=x[rng.integers(0,len(x),size=(n,len(x)))].mean(axis=1)
    return x.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
def load(k):
    f=os.path.join(RESULTS_DIR,'results_'+k+'.csv'); return pd.read_csv(f) if os.path.exists(f) else None
def grouped(systems,col,cats,cat_labels,title,fname,ylabel='Recall@1'):
    fig,ax=plt.subplots(figsize=(12,6.8)); ncat=len(cats); nsys=len(systems); w=0.8/nsys
    for j,(key,lab,color) in enumerate(systems):
        df=load(key); means=[];los=[];his=[]
        for c in cats:
            v=df[df[col]==c]['R@1'].values if (df is not None and col in df.columns) else np.array([])
            m,lo,hi=boot_ci(v); means.append(m);los.append(m-lo);his.append(hi-m)
        x=np.arange(ncat)+(j-(nsys-1)/2)*w
        bars=ax.bar(x,means,width=w,color=color,edgecolor='white',linewidth=0.6,label=lab,zorder=3,yerr=[los,his],error_kw=dict(ecolor='#3A4A5C',elinewidth=0.9,capsize=2,alpha=0.8))
        for b,m,hi in zip(bars,means,his):
            ax.text(b.get_x()+b.get_width()/2,m+hi+0.015,format(m,'.3f'),ha='center',va='bottom',fontsize=7.5,fontweight='bold' if key=='georag_v5' else 'normal',color=DARK if key=='georag_v5' else AXIS,rotation=90)
    ax.set_xticks(np.arange(ncat)); ax.set_xticklabels(cat_labels,fontsize=10.5)
    ax.set_ylabel(ylabel,fontweight='bold'); ax.set_ylim(0,1.05)
    ax.set_title(title,fontsize=14,fontweight='bold',pad=12)
    style(ax); ax.legend(frameon=True,edgecolor='#CDD4DC',loc='upper right',framealpha=0.96,fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR,fname),bbox_inches='tight',facecolor='white'); plt.close(fig); print('wrote',fname)
diff_cats=['Easy (High Overlap)','Medium (Partial Overlap)','Hard (Zero Overlap)']
diff_labels=['Easy\n(high overlap)','Medium\n(partial overlap)','Hard\n(zero overlap)']
sysA=[('bge_dense','BGE-M3 Dense',GREY),('me5_large','mE5-large',NEUTRAL),('georag_v4','GeoRAG (baseline)',MIDBLUE),('georag_v5','GeoRAG (full)',BLUE)]
grouped(sysA,'Difficulty',diff_cats,diff_labels,'Performance by Query Difficulty Regime (Recall@1, N=2,001)','11_by_difficulty_multi.png')
tier_cats=['High-resource','Mid-resource','Low-resource']
sysB=[('bge_dense','BGE-M3 Dense',GREY),('labse','LaBSE',LIGHTBLUE),('me5_large','mE5-large',NEUTRAL),('georag_v4','GeoRAG (baseline)',MIDBLUE),('georag_v5','GeoRAG (full)',BLUE)]
grouped(sysB,'Tier',tier_cats,tier_cats,'Cross-Lingual Performance by Language Resource Tier (Recall@1, N=2,001)','12_by_tier_multi.png')
print('Done.')
