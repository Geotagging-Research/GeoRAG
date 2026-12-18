#!/usr/bin/env python3
"""
make_ppt_figures.py — Presentation-grade figures for the GeoRAG deck.

Reads the saved per-query result CSVs and produces high-resolution,
slide-ready charts (vertical bars, bootstrap 95% CIs, recall curves,
significance, ablation). No model rerun — reads CSVs only.

    cd ~/georag
    python make_ppt_figures.py

Outputs PNGs (300 dpi, 16:9-friendly) to ~/georag/ppt_figures/.
"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.expanduser('~/georag/checkpoints/results')
FIG_DIR     = os.path.expanduser('~/georag/ppt_figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ── Design tokens ──────────────────────────────────────────────────────────
# Palette: deep academic navy + teal accent, warm highlight for the hero bar,
# muted slate for baselines, restrained red only for the keystone (gazetteer).
NAVY   = '#21384F'   # primary text / structure
TEAL   = '#5B8AB0'   # accent
HERO   = '#1FА8А0' if False else '#17B3A3'  # hero highlight (v5)
HERO   = '#2B5D8A'
SLATE  = '#8C99A6'   # baselines
SLATE_D= '#5E6B78'
AMBER  = '#B8AE9C'   # zero-shot (knowledge floor)
RED    = '#21384F'   # gazetteer (task-distinctness keystone)
GRIDC  = '#E4E9F0'
INK    = '#1B2A3A'
MUTE   = '#6B7C90'

plt.rcParams.update({
    'figure.dpi': 120,
    'savefig.dpi': 300,
    'font.family': 'DejaVu Serif',
    'axes.edgecolor': '#C7D0DC',
    'axes.linewidth': 1.0,
    'axes.titlesize': 17,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.titlecolor': NAVY,
    'text.color': INK,
    'axes.labelcolor': NAVY,
    'xtick.color': MUTE,
    'ytick.color': MUTE,
})

LABELS = {
 'georag_v5':'GeoRAG (full)','georag_v5_nocoord':'– Coord check',
 'georag_v5_nodisambig':'– Disambig','georag_v5_kb':'KB only',
 'georag_v5_norerank':'– Reranker','georag_rag_wiki':'RAG +Wiki',
 'georag_rag_kb':'RAG KB','translate_ret':'Translate→Ret',
 'georag_v4':'GeoRAG (baseline)','me5_large':'mE5-large',
 'bge_colbert':'BGE-M3 ColBERT','georag_ce':'GeoRAG+CE',
 'bge_dense':'BGE-M3 Dense','labse':'LaBSE','llm_zeroshot':'LLM zero-shot',
 'bge_sparse':'BGE-M3 Sparse','bm25':'BM25','tfidf':'TF-IDF',
 'gazetteer':'Gazetteer'}

def style_ax(ax, ygrid=True):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#C7D0DC')
    ax.spines['bottom'].set_color('#C7D0DC')
    if ygrid:
        ax.yaxis.grid(True, color=GRIDC, lw=1.1, zorder=0)
        ax.set_axisbelow(True)

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

# ── Load ───────────────────────────────────────────────────────────────────
data = {}
for f in glob.glob(os.path.join(RESULTS_DIR, 'results_*.csv')):
    k = os.path.basename(f).replace('results_','').replace('.csv','')
    try:
        df = pd.read_csv(f)
        if 'R@1' in df.columns: data[k] = df
    except Exception as e:
        print('skip', k, e)
print('Loaded', len(data), 'systems')
REF = 'georag_v5'

order = sorted(data, key=lambda k: data[k]['R@1'].mean(), reverse=True)

# =========================================================================
# FIG 1 — MAIN RESULT: vertical bars, all systems, bootstrap 95% CI
# =========================================================================
fig, ax = plt.subplots(figsize=(15, 7.2))
keys = order
means, los, his = [], [], []
for k in keys:
    m, lo, hi = boot_ci(data[k]['R@1'].values)
    means.append(m); los.append(m-lo); his.append(hi-m)
def barcolor(k):
    if k == REF: return HERO
    if k == 'gazetteer': return RED
    if k == 'llm_zeroshot': return AMBER
    return SLATE
colors = [barcolor(k) for k in keys]
x = np.arange(len(keys))
bars = ax.bar(x, means, yerr=[los, his], color=colors, edgecolor='white',
              linewidth=1.2, width=0.74, zorder=3,
              error_kw=dict(ecolor='#3A4A5C', elinewidth=1.3, capsize=3,
                            capthick=1.3, alpha=0.8))
for xi, m, k in zip(x, means, keys):
    ax.text(xi, m + (his[keys.index(k)] if False else 0) + 0.018,
            f'{m:.3f}', ha='center', va='bottom',
            fontsize=10.5, fontweight='bold',
            color=NAVY if k == REF else MUTE)
ax.set_xticks(x)
ax.set_xticklabels([LABELS.get(k, k) for k in keys], rotation=38,
                   ha='right', fontsize=10.5)
# bold the hero tick
for t, k in zip(ax.get_xticklabels(), keys):
    if k == REF: t.set_color(NAVY); t.set_fontweight('bold')
ax.set_ylabel('Recall@1', fontsize=13, fontweight='bold')
ax.set_ylim(0, 0.86)
ax.set_title('GeoRAG vs. All Baselines on GeoQueryCA  (N = 2,001 queries, 82 languages)',
             fontsize=17, fontweight='bold', pad=16)
style_ax(ax)
# annotate the three story beats
ax.annotate('Best system', xy=(0, means[0]), xytext=(1.4, 0.79),
            fontsize=10, color=HERO, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=HERO, lw=1.4))
gi = keys.index('gazetteer')
ax.annotate('Toponym lookup fails:\ntask is distinct', xy=(gi, 0.01),
            xytext=(gi-3.0, 0.13), fontsize=9.5, color=RED, fontweight='bold',
            ha='center', arrowprops=dict(arrowstyle='->', color=RED, lw=1.3))
zi = keys.index('llm_zeroshot')
ax.annotate('LLM parametric\nknowledge alone', xy=(zi, means[zi]),
            xytext=(zi-2.2, means[zi]+0.16), fontsize=9.5, color=AMBER,
            fontweight='bold', ha='center',
            arrowprops=dict(arrowstyle='->', color=AMBER, lw=1.3))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, '01_main_comparison.png'),
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# =========================================================================
# FIG 2 — ABLATION: vertical bars, v5 variants, zoomed, bootstrap CI
# =========================================================================
abl = ['georag_v5','georag_v5_nocoord','georag_v5_nodisambig',
       'georag_v5_kb','georag_v5_norerank']
abl = [k for k in abl if k in data]
fig, ax = plt.subplots(figsize=(11, 6.6))
m, lo, hi = [], [], []
for k in abl:
    a,b,c = boot_ci(data[k]['R@1'].values); m.append(a); lo.append(a-b); hi.append(c-a)
x = np.arange(len(abl))
cols = [HERO] + [SLATE]*(len(abl)-1)
bars = ax.bar(x, m, yerr=[lo,hi], color=cols, edgecolor='white', width=0.62,
              linewidth=1.2, zorder=3,
              error_kw=dict(ecolor='#3A4A5C', elinewidth=1.3, capsize=4, capthick=1.3))
for xi, v in zip(x, m):
    ax.text(xi, v+0.001, f'{v:.4f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color=NAVY)
# delta brackets from full pipeline
full = m[0]
for xi, v, k in zip(x[1:], m[1:], abl[1:]):
    d = (full - v)*100
    ax.text(xi, v-0.004, f'−{d:.2f} pp', ha='center', va='top',
            fontsize=9, color=RED if d>0 else MUTE, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([LABELS[k] for k in abl], fontsize=11)
for t,k in zip(ax.get_xticklabels(), abl):
    if k==REF: t.set_fontweight('bold'); t.set_color(NAVY)
ax.set_ylabel('Recall@1', fontsize=13, fontweight='bold')
ax.set_ylim(0.66, 0.725)
ax.set_title('Ablation Study — Component Contributions to GeoRAG',
             fontsize=16, fontweight='bold', pad=14)
style_ax(ax)
ax.text(0.5, -0.16, 'Reranker is the largest single contributor (−2.70 pp, p<0.05). '
        'Coordinate verification and disambiguation contribute within noise.',
        transform=ax.transAxes, ha='center', fontsize=9.5, color=MUTE, style='italic')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, '02_ablation.png'),
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# =========================================================================
# FIG 3 — RECALL@k curves (presentation styling)
# =========================================================================
ks = ['R@1','R@3','R@5','R@10']; kx=[1,3,5,10]
show = [('georag_v5',HERO,3.0,'o'),('georag_v4',SLATE_D,2.2,'s'),
        ('me5_large',TEAL,2.2,'^'),('bge_colbert',SLATE,2.0,'D'),
        ('llm_zeroshot',AMBER,2.2,'v'),('bm25','#B0BBC9',2.0,'x')]
fig, ax = plt.subplots(figsize=(10.5, 7))
for k,c,lw,mk in show:
    if k not in data: continue
    ys = [data[k][m].mean() for m in ks if m in data[k].columns]
    if len(ys)==len(kx):
        ax.plot(kx, ys, marker=mk, lw=lw, ms=9, color=c,
                label=LABELS.get(k,k), zorder=5 if k==REF else 3,
                markeredgecolor='white', markeredgewidth=1.1)
ax.set_xlabel('k', fontsize=13, fontweight='bold')
ax.set_ylabel('Recall@k', fontsize=13, fontweight='bold')
ax.set_xticks(kx); ax.set_xlim(0.5,10.5); ax.set_ylim(0.15,1.0)
ax.set_title('Recall@k — How Quickly the Correct Monument Surfaces',
             fontsize=16, fontweight='bold', pad=14)
style_ax(ax)
leg = ax.legend(fontsize=11, frameon=True, edgecolor='#D5DCE6',
                loc='lower right', framealpha=0.95)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, '03_recall_at_k.png'),
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# =========================================================================
# FIG 4 — STATISTICAL SIGNIFICANCE (McNemar, Holm) vertical bars + stars
# =========================================================================
def mcnemar(a,b):
    a=np.asarray(a).astype(bool); b=np.asarray(b).astype(bool)
    b01=int((~a&b).sum()); b10=int((a&~b).sum()); nd=b01+b10
    p=1.0 if nd==0 else stats.binomtest(min(b01,b10),nd,0.5).pvalue
    return p,b10,b01
def holm(ps):
    ps=np.array(ps); mm=len(ps); o=np.argsort(ps); adj=np.empty(mm); run=0
    for r,i in enumerate(o): run=max(run,min((mm-r)*ps[i],1.0)); adj[i]=run
    return adj
ref=data[REF]['R@1'].values
comp=[k for k in order if k!=REF]
diffs=[]; praw=[]
for k in comp:
    b=data[k]['R@1'].values; n=min(len(ref),len(b))
    p,_,_=mcnemar(ref[:n],b[:n]); diffs.append((ref[:n].mean()-b[:n].mean())*100); praw.append(p)
padj=holm(praw)
def star(p): return '∗∗∗' if p<0.001 else '∗∗' if p<0.01 else '∗' if p<0.05 else 'n.s.'
fig, ax = plt.subplots(figsize=(15, 7))
x=np.arange(len(comp))
cols=[TEAL if p<0.05 else '#C2CCD8' for p in padj]
bars=ax.bar(x, diffs, color=cols, edgecolor='white', width=0.74, zorder=3)
for xi,d,p in zip(x,diffs,padj):
    ax.text(xi, d+0.6, star(p), ha='center', va='bottom', fontsize=11,
            fontweight='bold', color=TEAL if p<0.05 else MUTE)
ax.set_xticks(x); ax.set_xticklabels([LABELS.get(k,k) for k in comp],
              rotation=38, ha='right', fontsize=10.5)
ax.set_ylabel('Δ Recall@1 vs GeoRAG  (percentage points)',
              fontsize=12.5, fontweight='bold')
ax.set_title('Statistical Significance — GeoRAG vs Each Baseline\n'
             'McNemar test on paired R@1, Holm–Bonferroni corrected   '
             '(∗ p<.05  ∗∗ p<.01  ∗∗∗ p<.001)',
             fontsize=15, fontweight='bold', pad=14)
ax.axhline(0, color='#3A4A5C', lw=1.0)
style_ax(ax)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, '04_significance.png'),
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# =========================================================================
# FIG 5 — THE STORY SLIDE: three-beat contrast (gazetteer / zero-shot / v5)
# =========================================================================
fig, ax = plt.subplots(figsize=(10, 7))
beats = [('Gazetteer\n(toponym lookup)', data['gazetteer']['R@1'].mean(), RED),
         ('LLM zero-shot\n(no retrieval)', data['llm_zeroshot']['R@1'].mean(), AMBER),
         ('GeoRAG\n(retrieval-grounded)', data[REF]['R@1'].mean(), HERO)]
x=np.arange(3); vals=[b[1] for b in beats]; cols=[b[2] for b in beats]
bars=ax.bar(x, vals, color=cols, edgecolor='white', width=0.6, zorder=3)
for xi,v in zip(x,vals):
    ax.text(xi, v+0.015, f'{v:.3f}', ha='center', fontsize=15, fontweight='bold', color=NAVY)
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in beats], fontsize=12)
ax.set_ylabel('Recall@1', fontsize=13, fontweight='bold'); ax.set_ylim(0,0.82)
ax.set_title('Why Retrieval Grounding Matters', fontsize=17, fontweight='bold', pad=14)
style_ax(ax)
ax.annotate('', xy=(2,0.74), xytext=(0,0.74),
            arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.6))
ax.text(1, 0.76, '+71 pp over gazetteer · +41 pp over zero-shot',
        ha='center', fontsize=11, color=NAVY, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, '05_story_contrast.png'),
            bbox_inches='tight', facecolor='white')
plt.close(fig)

# =========================================================================
# FIG 6 & 7 — breakdowns by difficulty and resource tier (v5)
# =========================================================================
dfv = data[REF]
for col, fn, accent, title in [
    ('Difficulty','06_by_difficulty.png',TEAL,'GeoRAG — Recall@1 by Query Difficulty'),
    ('Tier','07_by_tier.png',SLATE_D,'GeoRAG — Recall@1 by Language Resource Tier')]:
    if col not in dfv.columns: continue
    g = dfv.groupby(col)['R@1'].agg(['mean','count']).sort_values('mean', ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    x=np.arange(len(g))
    # bootstrap CI per group
    los=[]; his=[]
    for idx in g.index:
        vals=dfv[dfv[col]==idx]['R@1'].values
        mm,lo,hi=boot_ci(vals); los.append(mm-lo); his.append(hi-mm)
    bars=ax.bar(x, g['mean'], yerr=[los,his], color=accent, edgecolor='white',
                width=0.6, zorder=3,
                error_kw=dict(ecolor='#3A4A5C', elinewidth=1.2, capsize=4))
    for xi,(mn,cnt) in zip(x, zip(g['mean'],g['count'])):
        ax.text(xi, mn+max(his)+0.02, f'{mn:.3f}\n(n={cnt})', ha='center',
                va='bottom', fontsize=10, fontweight='bold', color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels([str(i)[:26] for i in g.index], fontsize=11)
    ax.set_ylabel('Recall@1', fontsize=13, fontweight='bold'); ax.set_ylim(0,1.0)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=14)
    style_ax(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fn), bbox_inches='tight', facecolor='white')
    plt.close(fig)

print('\nDone. Presentation figures in:', FIG_DIR)
for p in sorted(glob.glob(os.path.join(FIG_DIR,'*.png'))):
    print('  ', os.path.basename(p))
