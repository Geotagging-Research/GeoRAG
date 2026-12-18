"""Imports, constants (TOP_K, RAG_TOP_K, RRF_K, SEED), language tiers, colour palette.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 2 @@ original lines 413-529
# =========================================================================
# CELL 2 — Imports, Config & Colour Palette
# =========================================================================

import re, json, math, time, warnings, urllib.request, urllib.parse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import wilcoxon

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import ndcg_score
from tqdm.auto import tqdm
tqdm.pandas()
warnings.filterwarnings('ignore')

# ── Academic colour palette (identical to v4.0 for consistency) ──────────
C_NAVY   = '#1C3F6E'
C_BLUE   = '#2E5FA3'
C_STEEL  = '#5A82BF'
C_SKY    = '#8AAFD4'
C_ICE    = '#C7DCF0'
C_GREEN  = '#1D9E75'
C_RED    = '#C0392B'
C_AMBER  = '#D97706'
C_PURPLE = '#6B4FA0'
C_TEAL   = '#0F7B72'
C_GRAY   = '#6B7280'
C_LGRAY  = '#D1D5DB'
C_WHITE  = '#FFFFFF'
C_GOLD   = '#B7791F'   # GeoRAG v4.0 best system marker
C_LIME   = '#16A34A'   # GeoRAG v5.0 new best system marker

REGIME_COLORS = {
    'Hard (Zero Overlap)'     : C_RED,
    'Medium (Partial Overlap)': C_AMBER,
    'Easy (High Overlap)'     : C_GREEN,
}
TIER_COLORS = {
    'High-resource': C_NAVY,
    'Mid-resource' : C_SKY,
    'Low-resource' : C_RED,
}

# All methods including new v5.0
METHOD_META = {
    'tfidf'          : (C_GRAY,   'TF-IDF'),
    'bm25'           : (C_AMBER,  'BM25'),
    'bge_sparse'     : (C_SKY,    'BGE-M3 Sparse'),
    'bge_dense'      : (C_STEEL,  'BGE-M3 Dense'),
    'bge_colbert'    : (C_PURPLE, 'BGE-M3 ColBERT'),
    'labse'          : ('#8B5CF6', 'LaBSE'),
    'me5_large'      : ('#059669', 'mE5-large'),
    'translate_ret'  : (C_TEAL,   'Translate→Retrieve'),
    'georag_ce'      : (C_BLUE,   'GeoRAG+CE (retrieval)'),
    'georag_rag_kb'  : (C_GREEN,  'GeoRAG-KB (RAG, no Wiki)'),
    'georag_rag_wiki': (C_NAVY,   'GeoRAG-Wiki (RAG + Wiki)'),
    'georag_v4'      : (C_GOLD,   'GeoRAG v4.0 (Full RAG)'),
    'georag_v5'        : (C_LIME,    'GeoRAG v5.0 (Full RAG) ★'),
    'georag_v5_nocoord': ('#84CC16', 'GeoRAG v5.0 (no coord check)'),
    'georag_v5_nodisambig': ('#A3E635', 'GeoRAG v5.0 (no disambiguation)'),
}
METHOD_COLOR = {k: v[0] for k, v in METHOD_META.items()}
METHOD_LABEL = {k: v[1] for k, v in METHOD_META.items()}

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300,
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 12, 'axes.labelsize': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9CA3AF',
    'grid.color': '#E5E7EB', 'grid.linewidth': 0.6,
})

def clean_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# ── Run-time constants ────────────────────────────────────────────────────
SEED        = 42
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE  = 64 if torch.cuda.is_available() else 16
TOP_K       = 10
RAG_TOP_K   = 5       # passages fed to LLM
WIKI_CHARS  = 500     # max Wikipedia extract chars
RRF_K       = 60      # constant for Reciprocal Rank Fusion

# Language resource tiers (full-name strings as they appear in the CSV)
HIGH_RES = {
    'English','French','Spanish','German','Italian','Portuguese',
    'Russian','Japanese','Korean','Chinese','Mandarin','Arabic','Dutch',
}
MID_RES = {
    'Hindi','Turkish','Greek','Swedish','Bengali','Vietnamese',
    'Marathi','Punjabi','Tamil','Kannada',
}

def resource_tier(lang):
    if lang in HIGH_RES: return 'High-resource'
    if lang in MID_RES:  return 'Mid-resource'
    return 'Low-resource'

TIER_ORDER   = ['High-resource', 'Mid-resource', 'Low-resource']
REGIME_ORDER = [
    'Hard (Zero Overlap)', 'Medium (Partial Overlap)', 'Easy (High Overlap)'
]

print("Cell 2 OK — palette, config loaded")


