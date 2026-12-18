import os
import numpy as np
import pandas as pd
RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
OUT_CSV = os.path.expanduser('~/georag/checkpoints/results/results_main_table.csv')
ROWS = [('tfidf','TF-IDF'),('bm25','BM25'),('bge_sparse','BGE-M3 Sparse'),('bge_dense','BGE-M3 Dense'),('bge_colbert','BGE-M3 ColBERT'),('labse','LaBSE'),('me5_large','mE5-large'),('translate_ret','Translate-Retrieve'),('georag_ce','GeoRAG+CE'),('georag_rag_kb','GeoRAG-KB'),('georag_rag_wiki','GeoRAG-Wiki'),('georag_v4','GeoRAG (baseline)'),('georag_v5_kb','GeoRAG (KB only)'),('georag_v5_norerank','GeoRAG (no reranker)'),('georag_v5_nocoord','GeoRAG (no coord)'),('georag_v5_nodisambig','GeoRAG (no disambig)'),('georag_v5','GeoRAG (Full) *')]
METRICS = ['R@5','R@10','MRR@10','nDCG@10','MAP@10']
def boot_ci(x,n=2000,seed=0):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    m=x[rng.integers(0,len(x),size=(n,len(x)))].mean(axis=1)
    return np.percentile(m,2.5),np.percentile(m,97.5)
def load(key):
    f=os.path.join(RESULTS_DIR,'results_'+key+'.csv')
    return pd.read_csv(f) if os.path.exists(f) else None
rows=[]
for key,label in ROWS:
    df=load(key)
    if df is None or 'R@1' not in df.columns:
        print('  (missing)',key); continue
    r1=df['R@1'].values; lo,hi=boot_ci(r1)
    rec={'Method':label,'N':len(df),'R@1':r1.mean(),'R@1_lo':lo,'R@1_hi':hi}
    for m in METRICS:
        rec[m]=df[m].mean() if m in df.columns else np.nan
    rows.append(rec)
T=pd.DataFrame(rows).set_index('Method')
disp=T.copy()
for c in disp.columns:
    if c!='N': disp[c]=disp[c].map(lambda v: format(v,'.4f') if pd.notna(v) else '-')
print('='*100)
print(' MAIN RESULTS TABLE  (N=2001, bootstrap 95% CI)')
print('='*100)
print(disp.to_string())
T.round(4).to_csv(OUT_CSV)
v5=load('georag_v5')['R@1'].mean()
for base,lab in [('georag_v4','prior v4'),('me5_large','mE5-large')]:
    b=load(base)
    if b is not None: print('  GeoRAG gain over '+lab+': '+format((v5-b['R@1'].mean())*100,'+.2f')+'pp R@1')
print('Saved:',OUT_CSV)
