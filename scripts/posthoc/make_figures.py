import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
FIG_DIR     = os.path.expanduser('~/georag/figures')
os.makedirs(FIG_DIR, exist_ok=True)

NAVY='#1C3F6E'; TEAL='#0F7B72'; LIME='#16A34A'; STEEL='#5A82BF'
AMBER='#D97706'; RED='#C0392B'; GRAY='#9CA3AF'

LABELS = {
 'georag_v5':'GeoRAG v5.0 (full)','georag_v5_nocoord':'v5 -coord',
 'georag_v5_nodisambig':'v5 -disambig','georag_v5_kb':'v5 KB-only',
 'georag_v5_norerank':'v5 -reranker','georag_rag_wiki':'RAG +Wiki',
 'georag_rag_kb':'RAG KB-only','translate_ret':'Translate-Retrieve',
 'georag_v4':'GeoRAG v4.0','me5_large':'mE5-large',
 'bge_colbert':'BGE-M3 ColBERT','georag_ce':'GeoRAG+CE',
 'bge_dense':'BGE-M3 Dense','labse':'LaBSE','llm_zeroshot':'LLM zero-shot',
 'bge_sparse':'BGE-M3 Sparse','bm25':'BM25','tfidf':'TF-IDF',
 'gazetteer':'Gazetteer'}

def clean(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

data={}
for f in glob.glob(os.path.join(RESULTS_DIR,'results_*.csv')):
    k=os.path.basename(f).replace('results_','').replace('.csv','')
    try:
        df=pd.read_csv(f)
        if 'R@1' in df.columns: data[k]=df
    except Exception as e: print('skip',k,e)
print('Loaded',len(data),'systems')
REF='georag_v5'

summ=[]
for k,df in data.items():
    row={'key':k,'label':LABELS.get(k,k),'N':len(df),'R@1':df['R@1'].mean()}
    for m in ['R@3','R@5','R@10','MRR@10','nDCG@10']:
        if m in df.columns: row[m]=df[m].mean()
    summ.append(row)
S=pd.DataFrame(summ).sort_values('R@1',ascending=False).reset_index(drop=True)
S.to_csv(os.path.join(FIG_DIR,'summary_table.csv'),index=False)
print(S[['label','N','R@1']].to_string(index=False))

# main comparison
fig,ax=plt.subplots(figsize=(10,8)); Sx=S.sort_values('R@1')
colors=[LIME if k==REF else (RED if k=='gazetteer' else AMBER if k=='llm_zeroshot' else STEEL) for k in Sx['key']]
ax.barh(range(len(Sx)),Sx['R@1'],color=colors,edgecolor='white')
ax.set_yticks(range(len(Sx))); ax.set_yticklabels(Sx['label'],fontsize=9)
for i,(v,k) in enumerate(zip(Sx['R@1'],Sx['key'])):
    ax.text(v+0.005,i,f'{v:.3f}',va='center',fontsize=8)
ax.set_xlabel('Recall@1'); ax.set_xlim(0,0.80)
ax.set_title('GeoRAG v5.0 vs All Baselines (R@1, N=2001)',fontsize=13,fontweight='bold',color=NAVY)
clean(ax); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'fig_main_comparison.png'),dpi=150,bbox_inches='tight'); plt.close(fig)

# ablation
ak=['georag_v5','georag_v5_nocoord','georag_v5_nodisambig','georag_v5_kb','georag_v5_norerank']
abl=[(LABELS[k],data[k]['R@1'].mean()) for k in ak if k in data]
fig,ax=plt.subplots(figsize=(9,5))
labs=[a[0] for a in abl]; vals=[a[1] for a in abl]
bars=ax.bar(labs,vals,color=[LIME]+[STEEL]*(len(abl)-1),edgecolor='white')
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.002,f'{v:.4f}',ha='center',fontsize=9,fontweight='bold')
ax.set_ylabel('Recall@1'); ax.set_ylim(0.66,0.72)
ax.set_title('Ablation Study (N=2001)',fontsize=12,fontweight='bold',color=NAVY)
plt.setp(ax.get_xticklabels(),rotation=20,ha='right',fontsize=9)
clean(ax); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'fig_ablation.png'),dpi=150,bbox_inches='tight'); plt.close(fig)

# recall@k
ks=['R@1','R@3','R@5','R@10']; kx=[1,3,5,10]
show=['georag_v5','georag_v4','me5_large','bge_colbert','llm_zeroshot','bm25']
fig,ax=plt.subplots(figsize=(8,6))
for k in show:
    if k not in data: continue
    ys=[data[k][m].mean() for m in ks if m in data[k].columns]
    if len(ys)==len(kx): ax.plot(kx,ys,marker='o',lw=2,color=LIME if k==REF else None,label=LABELS.get(k,k))
ax.set_xlabel('k'); ax.set_ylabel('Recall@k'); ax.set_xticks(kx)
ax.set_title('Recall@k (N=2001)',fontsize=12,fontweight='bold',color=NAVY)
ax.legend(fontsize=8); ax.grid(alpha=0.2); clean(ax); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'fig_recall_at_k.png'),dpi=150,bbox_inches='tight'); plt.close(fig)

# significance
def mcnemar(a,b):
    a=np.asarray(a).astype(bool); b=np.asarray(b).astype(bool)
    b01=int((~a&b).sum()); b10=int((a&~b).sum()); nd=b01+b10
    p=1.0 if nd==0 else stats.binomtest(min(b01,b10),nd,0.5).pvalue
    return p,b10,b01
def holm(ps):
    ps=np.array(ps); m=len(ps); o=np.argsort(ps); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,min((m-r)*ps[i],1.0)); adj[i]=run
    return adj
ref=data[REF]['R@1'].values
comp=[k for k in S['key'] if k!=REF and k in data]
rows=[]; praw=[]
for k in comp:
    b=data[k]['R@1'].values; n=min(len(ref),len(b))
    p,b10,b01=mcnemar(ref[:n],b[:n])
    rows.append([LABELS.get(k,k),(ref[:n].mean()-b[:n].mean())*100,b10,b01,p]); praw.append(p)
padj=holm(praw)
R=pd.DataFrame(rows,columns=['label','dR1_pp','v5_wins','v5_loses','p']); R['p_holm']=padj
R=R.sort_values('dR1_pp')
def star(p): return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'
fig,ax=plt.subplots(figsize=(10,8))
cols=[LIME if p<0.05 else GRAY for p in R['p_holm']]
ax.barh(range(len(R)),R['dR1_pp'],color=cols,edgecolor='white')
ax.set_yticks(range(len(R))); ax.set_yticklabels(R['label'],fontsize=9)
for i,(v,p) in enumerate(zip(R['dR1_pp'],R['p_holm'])): ax.text(v+0.3,i,star(p),va='center',fontsize=9,fontweight='bold')
ax.set_xlabel('Delta R@1 vs GeoRAG v5.0 (pp)')
ax.set_title('Significance vs GeoRAG v5.0 (McNemar, Holm-corrected)',fontsize=12,fontweight='bold',color=NAVY)
clean(ax); fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'fig_significance.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
R.to_csv(os.path.join(FIG_DIR,'significance_table.csv'),index=False)

dfv=data[REF]
for col,fn,color,title in [('Difficulty','fig_by_difficulty.png',TEAL,'R@1 by Difficulty'),('Tier','fig_by_tier.png',STEEL,'R@1 by Resource Tier')]:
    if col in dfv.columns:
        g=dfv.groupby(col)['R@1'].mean().sort_values()
        fig,ax=plt.subplots(figsize=(8,5))
        bars=ax.bar(range(len(g)),g.values,color=color,edgecolor='white')
        ax.set_xticks(range(len(g))); ax.set_xticklabels([str(x)[:22] for x in g.index],rotation=15,ha='right',fontsize=9)
        for b,v in zip(bars,g.values): ax.text(b.get_x()+b.get_width()/2,v+0.005,f'{v:.3f}',ha='center',fontsize=9)
        ax.set_ylabel('Recall@1'); ax.set_ylim(0,1)
        ax.set_title('GeoRAG v5.0 - '+title,fontsize=12,fontweight='bold',color=NAVY)
        clean(ax); fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR,fn),dpi=150,bbox_inches='tight'); plt.close(fig)

print('\nDone. Figures in:',FIG_DIR)
for p in sorted(glob.glob(os.path.join(FIG_DIR,'*.png'))): print('  ',os.path.basename(p))
