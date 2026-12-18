"""Encoders (mE5-large, BGE-M3, LaBSE, BGE-M3 sparse), FAISS/BM25/TF-IDF indices, checkpoints, ColBERT MaxSim and hybrid RRF retrieval.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 7 @@ original lines 801-907
# =========================================================================
# CELL 7 — Model Loading: mE5-large + BGE-M3 + BGE-Reranker-v2-M3
# =========================================================================
# ── VRAM budget on Colab GPUs ─────────────────────────────────────────────
# T4  (free tier)  : 16 GB  — tight but fits if loaded sequentially
# A100 (Colab Pro) : 40 GB  — comfortable
# V100 (Colab Pro+): 16 GB  — same as T4
#
# All models loaded with fp16 on GPU and explicit memory clearing between
# encoding steps so peak usage stays under 14 GB on T4.
# Models are loaded ONE AT A TIME — never all in GPU memory simultaneously.
# After encoding KB/queries, each model is moved to CPU to free VRAM
# before the next model loads.
#
# Total VRAM watermark (T4):
#   mE5-large  encode KB+Q : ~3.5 GB → offload → clear
#   BGE-M3     encode KB+Q : ~4.0 GB → offload → clear
#   BGE-Reranker            : ~0.5 GB → stays (reranker used at eval time)
#   LaBSE      encode KB+Q : ~1.5 GB → offload → clear
#   LLM Llama-3-8B 4-bit   : ~5.5 GB → stays (needed at eval time)
#   Peak simultaneous       : ~6.5 GB (reranker + LLM) ✓ fits T4
# =========================================================================

def _clear_gpu_cache():
    """Free unreferenced GPU tensors and clear PyTorch cache."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def _vram_used_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e9
    return 0.0

def _offload_model(model):
    """Move model to CPU to free GPU VRAM between encoding steps."""
    try:
        model.to('cpu')
    except Exception:
        pass
    _clear_gpu_cache()

from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel, FlagReranker
import faiss

# ── Issue 6: FlagEmbedding import path changed in recent versions ──────────
# BGEM3FlagModel moved between versions; add graceful fallback.
try:
    from FlagEmbedding import BGEM3FlagModel as _BGEM3
except ImportError:
    try:
        from FlagEmbedding.BGE_M3 import BGEM3FlagModel as _BGEM3
    except ImportError:
        from FlagEmbedding.flag_models import BGEM3FlagModel as _BGEM3
BGEM3FlagModel = _BGEM3

# ── mE5-large ─────────────────────────────────────────────────────────────
print(f"[VRAM before mE5-large: {_vram_used_gb():.2f} GB]")
print("Loading mE5-large …")
me5_model = SentenceTransformer(
    'intfloat/multilingual-e5-large', device=DEVICE)

def encode_me5(texts, prefix='passage: ', desc='mE5-large') -> np.ndarray:
    prefixed = [prefix + t for t in texts]
    vecs = me5_model.encode(
        prefixed, batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vecs.astype('float32')

# ── BGE-M3 (Dense + ColBERT — loaded after mE5 encoding to save VRAM) ─────
# NOTE: bgem3 is loaded here but encoding is deferred to Cell 8.
# After Cell 8 encoding, bgem3 is offloaded to CPU.
print(f"[VRAM after mE5-large: {_vram_used_gb():.2f} GB]")
print("Loading BGE-M3 …")
bgem3 = BGEM3FlagModel(
    'BAAI/bge-m3',
    use_fp16=(DEVICE == 'cuda'),
    device=DEVICE,
)

def encode_bge(texts, batch_size=BATCH_SIZE, desc='BGE-M3',
               dense=True, colbert=False):
    d_out, c_out = [], []
    for i in tqdm(range(0, len(texts), batch_size),
                  desc=desc, leave=False):
        batch = texts[i:i + batch_size]
        out   = bgem3.encode(
            batch, batch_size=len(batch), max_length=512,
            return_dense=dense, return_sparse=False,
            return_colbert_vecs=colbert,
        )
        if dense:   d_out.append(out['dense_vecs'])
        if colbert: c_out.extend(out['colbert_vecs'])
    r = {}
    if dense:   r['dense']   = np.vstack(d_out).astype('float32')
    if colbert: r['colbert'] = c_out
    return r

def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


#@@ CELL 8 @@ original lines 921-974
# =========================================================================
# CELL 8 — Encode KB and Queries
# =========================================================================

print(f"\n[VRAM before encoding: {_vram_used_gb():.2f} GB]")

print("Encoding KB with mE5-large (passage: prefix) …")
kb_me5 = encode_me5(KB_TEXTS, prefix='passage: ', desc='KB mE5')

print("Encoding queries with mE5-large (query: prefix) …")
q_me5  = encode_me5(df_test['Query_Norm'].tolist(), prefix='query: ',
                    desc='Query mE5')

# Offload mE5 to CPU — its job is done after FAISS index is built
_offload_model(me5_model)
print(f"[VRAM after mE5 offload: {_vram_used_gb():.2f} GB]")

print("Encoding KB with BGE-M3 Dense + ColBERT …")
kb_bge = encode_bge(KB_TEXTS, desc='KB BGE-M3', dense=True, colbert=True)
kb_dense_bge   = l2norm(kb_bge['dense'])
kb_colbert_bge = kb_bge['colbert']

print("Encoding queries with BGE-M3 Dense + ColBERT …")
q_bge = encode_bge(df_test['Query_Norm'].tolist(), desc='Q BGE-M3',
                   dense=True, colbert=True)
q_dense_bge   = l2norm(q_bge['dense'])
q_colbert_bge = q_bge['colbert']

# Offload BGE-M3 encoder to CPU after encoding
# (reranker stays on GPU; bgem3 encoder is no longer needed)
_offload_model(bgem3)
print(f"[VRAM after BGE-M3 offload: {_vram_used_gb():.2f} GB]")

# ── FAISS indices ─────────────────────────────────────────────────────────
# Always built on CPU — FAISS GPU indices require additional setup
# and are not needed for the dataset sizes in GeoQueryCA (< 10k entries).
D = kb_me5.shape[1]
index_me5 = faiss.IndexFlatIP(D)
index_me5.add(kb_me5)

D_bge = kb_dense_bge.shape[1]
index_bge = faiss.IndexFlatIP(D_bge)
index_bge.add(kb_dense_bge)

# ── BM25 ──────────────────────────────────────────────────────────────────
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi([t.lower().split() for t in KB_TEXTS])

print(f"mE5 KB shape: {kb_me5.shape}  Q shape: {q_me5.shape}")
print(f"BGE  KB shape: {kb_dense_bge.shape}  Q shape: {q_dense_bge.shape}")
print(f"[VRAM after all encoding: {_vram_used_gb():.2f} GB]")
print("Cell 8 OK — all indices built")



#@@ CELL 8B @@ original lines 975-1051
# =========================================================================
# CELL 8B — Carry-over Encodings for v4.0 Baselines
# =========================================================================
# LaBSE and BGE-M3 Sparse are needed to reproduce the v4.0 baseline table.
# These are kept identical to v4.0 so no baseline numbers change.

import gc
from sentence_transformers import SentenceTransformer as _ST

# ── Free ColBERT RAM before loading LaBSE ────────────────────────────────
# ColBERT stores per-token embeddings (~1-2 GB for GeoQueryCA).
# They are only needed for ColBERT scoring at eval time; we keep only
# the lists (already assigned) and delete the raw encode output.
del kb_bge, q_bge
gc.collect()
print(f"[VRAM before LaBSE: {_vram_used_gb():.2f} GB]")

# ── LaBSE on CPU — avoids VRAM contention with the reranker ──────────────
# LaBSE (~471 MB) encoding is fast enough on CPU for GeoQueryCA size.
# Forcing CPU here prevents T4 OOM when reranker is already resident.
_labse_device = 'cpu'
print(f"Loading LaBSE on {_labse_device} …")
labse_model = _ST('sentence-transformers/LaBSE', device=_labse_device)

def encode_sbert(model, texts, batch_size=BATCH_SIZE, desc='',
                 prefix='') -> np.ndarray:
    prefixed = [prefix + t for t in texts] if prefix else texts
    vecs = model.encode(
        prefixed, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True)
    return vecs.astype('float32')

kb_labse = encode_sbert(labse_model, KB_TEXTS, desc='KB LaBSE')
q_labse  = encode_sbert(labse_model, df_test['Query_Norm'].tolist(),
                         desc='Q LaBSE')

# Offload LaBSE after encoding — not needed at eval time
del labse_model
gc.collect()

D_lab = kb_labse.shape[1]
index_labse = faiss.IndexFlatIP(D_lab)
index_labse.add(kb_labse)

# BGE-M3 Sparse (for bge_sparse baseline)
# Re-load bgem3 on CPU just for sparse encoding, then offload again
print(f"[VRAM after LaBSE: {_vram_used_gb():.2f} GB]")
print("Encoding BGE-M3 Sparse for bge_sparse baseline …")
_bgem3_sparse = BGEM3FlagModel(
    'BAAI/bge-m3', use_fp16=False, device='cpu')
_bge_sp_kb = _bgem3_sparse.encode(
    KB_TEXTS, batch_size=16, max_length=512,
    return_dense=False, return_sparse=True, return_colbert_vecs=False)
kb_sparse = _bge_sp_kb['lexical_weights']
del _bge_sp_kb   # free intermediate dict immediately
gc.collect()

_bge_sp_q = _bgem3_sparse.encode(
    df_test['Query_Norm'].tolist(), batch_size=16, max_length=512,
    return_dense=False, return_sparse=True, return_colbert_vecs=False)
q_sparse = _bge_sp_q['lexical_weights']
del _bge_sp_q, _bgem3_sparse   # free before TF-IDF
gc.collect()
_clear_gpu_cache()

def sparse_score(q_w, kb_w):
    return sum(w * kb_w.get(t, 0.0) for t, w in q_w.items())

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
tfidf_vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
tfidf_mat = tfidf_vec.fit_transform(KB_TEXTS)

print(f"[VRAM after Cell 8B: {_vram_used_gb():.2f} GB]")
print("Cell 8B OK — LaBSE, BM25, TF-IDF, BGE-Sparse ready")


#@@ CELL 8C @@ original lines 1052-1134
# =========================================================================
# CELL 8C — Save Checkpoints to Google Drive
# =========================================================================
# Saves all encoded vectors + FAISS indices to Drive so that a kernel
# restart does not require re-encoding (the slowest part of the pipeline).
# On a fresh kernel: rerun Cells 0–7 (cheap + model loads), then run
# CELL 8R instead of the expensive encoding Cells 8 + 8B.
# =========================================================================

import os as _os
import pickle as _pickle

# Local-first checkpoint dir: env GEORAG_HOME, else ~/georag/checkpoints,
# else (Colab) Drive. Lets the same file run on a lab Linux box unchanged.
def _resolve_ckpt_dir():
    env = _os.environ.get('GEORAG_HOME', '').strip()
    if env:
        return _os.path.join(env, 'checkpoints')
    if _os.path.isdir('/content/drive/MyDrive'):     # Colab w/ Drive
        return '/content/drive/MyDrive/GeoRAG_v5_checkpoints'
    return _os.path.expanduser('~/georag/checkpoints')
CKPT_DIR = _resolve_ckpt_dir()
_os.makedirs(CKPT_DIR, exist_ok=True)
print(f"  Checkpoint dir: {CKPT_DIR}")

print("Saving checkpoints to Drive …")

# Numpy arrays
np.save(f'{CKPT_DIR}/kb_me5.npy',        kb_me5)
np.save(f'{CKPT_DIR}/q_me5.npy',         q_me5)
np.save(f'{CKPT_DIR}/kb_dense_bge.npy',  kb_dense_bge)
np.save(f'{CKPT_DIR}/q_dense_bge.npy',   q_dense_bge)
np.save(f'{CKPT_DIR}/kb_labse.npy',      kb_labse)
np.save(f'{CKPT_DIR}/q_labse.npy',       q_labse)
# ColBERT token vectors — pickled as a stream. The previous approach,
# np.save(np.array(list, dtype=object)), materialised a full in-RAM copy
# of the multi-GB ColBERT list before writing → frequent OOM on Colab.
with open(f'{CKPT_DIR}/kb_colbert_bge.pkl', 'wb') as f:
    _pickle.dump(kb_colbert_bge, f, protocol=4)
with open(f'{CKPT_DIR}/q_colbert_bge.pkl',  'wb') as f:
    _pickle.dump(q_colbert_bge,  f, protocol=4)

# Memory-mappable ColBERT KB store (free-tier RAM saver). The KB token
# vectors are the single largest RAM consumer in Cell 18; storing them as
# one concatenated .npy + an offsets table lets Cell 8R mmap the bulk and
# slice per-candidate, instead of holding the whole list in RAM.
def _write_colbert_mmap(vec_list, prefix):
    dims = {v.shape[1] for v in vec_list}
    assert len(dims) == 1, f'inconsistent ColBERT dim: {dims}'
    lengths = np.array([v.shape[0] for v in vec_list], dtype='int64')
    offsets = np.zeros(len(vec_list) + 1, dtype='int64')
    np.cumsum(lengths, out=offsets[1:])
    flat = np.concatenate(
        [np.ascontiguousarray(v, dtype='float32') for v in vec_list], axis=0)
    np.save(f'{CKPT_DIR}/{prefix}_flat.npy', flat)
    np.save(f'{CKPT_DIR}/{prefix}_offsets.npy', offsets)
    return flat.shape

_shp = _write_colbert_mmap(kb_colbert_bge, 'kb_colbert_bge')
print(f"  ColBERT mmap store written: kb_colbert_bge_flat.npy {_shp}")

# FAISS indices
faiss.write_index(index_me5,   f'{CKPT_DIR}/index_me5.faiss')
faiss.write_index(index_bge,   f'{CKPT_DIR}/index_bge.faiss')
faiss.write_index(index_labse, f'{CKPT_DIR}/index_labse.faiss')

# BM25 + TF-IDF + sparse weights
with open(f'{CKPT_DIR}/bm25.pkl',        'wb') as f: _pickle.dump(bm25,      f)
with open(f'{CKPT_DIR}/tfidf_vec.pkl',   'wb') as f: _pickle.dump(tfidf_vec, f)
with open(f'{CKPT_DIR}/kb_sparse.pkl',   'wb') as f: _pickle.dump(kb_sparse, f)
with open(f'{CKPT_DIR}/q_sparse.pkl',    'wb') as f: _pickle.dump(q_sparse,  f)

# Save tfidf_mat as scipy sparse
import scipy.sparse as _sp
_sp.save_npz(f'{CKPT_DIR}/tfidf_mat.npz', tfidf_mat)

print("✓ All checkpoints saved to Drive:")
for fn in sorted(_os.listdir(CKPT_DIR)):
    sz = _os.path.getsize(f'{CKPT_DIR}/{fn}') / 1e6
    print(f"  {fn}  ({sz:.1f} MB)")
print("Cell 8C OK")



#@@ CELL 15 @@ original lines 2551-2605
# =========================================================================
# CELL 15 — Retrieval Helpers
# =========================================================================

def colbert_maxsim(q_vecs, kb_vecs_list, candidates):
    qv  = q_vecs / (np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-9)
    out = []
    for j in candidates:
        kv  = kb_vecs_list[j]
        kv  = kv / (np.linalg.norm(kv, axis=1, keepdims=True) + 1e-9)
        sim = qv @ kv.T
        out.append((j, float(sim.max(axis=1).mean())))
    out.sort(key=lambda x: x[1], reverse=True)
    return [o[0] for o in out[:TOP_K]]

def hybrid_retrieve_v5(qi: int, query: str,
                       hard: bool = False, top_n: int = 50) -> list:
    """
    v5.0 Hybrid Retrieval:
      Primary:   mE5-large Dense (FAISS ANN)
      Secondary: BGE-M3 ColBERT  (MaxSim)
      Tertiary:  BM25 sparse (skipped when hard=True)
    Fusion:    Reciprocal Rank Fusion (k=60)
    """
    # mE5-large dense
    _, I_me5 = index_me5.search(q_me5[[qi]], top_n)
    cands_me5 = [int(j) for j in I_me5[0]]

    # BGE-M3 ColBERT (re-score top-50 from BGE dense)
    _, I_bge = index_bge.search(q_dense_bge[[qi]], top_n)
    cands_col = colbert_maxsim(q_colbert_bge[qi], kb_colbert_bge,
                               [int(j) for j in I_bge[0]])

    # BM25 (skip for hard queries)
    if not hard:
        bm_sc  = np.array(bm25.get_scores(query.lower().split()))
        bm_top = list(np.argsort(bm_sc)[::-1][:20])
    else:
        bm_top = []

    # RRF fusion
    dr_me5 = {j: r for r, j in enumerate(cands_me5)}
    dr_col = {j: r for r, j in enumerate(cands_col)}
    dr_bm  = {j: r for r, j in enumerate(bm_top)}
    pool   = list(dict.fromkeys(cands_me5 + cands_col + bm_top))
    pool.sort(
        key=lambda j: (
            1/(RRF_K + dr_me5.get(j, 999)) +
            1/(RRF_K + dr_col.get(j, 999)) +
            1/(RRF_K + dr_bm.get(j, 999))
        ),
        reverse=True,
    )
    return pool[:top_n]


#@@ CELL 15C @@ original lines 2617-2649
def hybrid_retrieve_v4(qi: int, query: str,
                       hard: bool = False, top_n: int = 50) -> list:
    """
    v4.0 BGE-M3 hybrid retrieval — kept unchanged for baseline comparison.
    ColBERT + Dense + BM25 with RRF.
    """
    _, I50     = index_bge.search(q_dense_bge[[qi]], top_n)
    cands_col  = colbert_maxsim(q_colbert_bge[qi], kb_colbert_bge,
                                [int(j) for j in I50[0]])
    _, I_d     = index_bge.search(q_dense_bge[[qi]], top_n)
    cands_den  = [int(j) for j in I_d[0]]
    if not hard:
        bm_sc  = np.array(bm25.get_scores(query.lower().split()))
        bm_top = list(np.argsort(bm_sc)[::-1][:20])
    else:
        bm_top = []
    dr_col = {j: r for r, j in enumerate(cands_col)}
    dr_den = {j: r for r, j in enumerate(cands_den)}
    dr_bm  = {j: r for r, j in enumerate(bm_top)}
    pool   = list(dict.fromkeys(cands_col + cands_den + bm_top))
    pool.sort(
        key=lambda j: (
            1/(RRF_K + dr_col.get(j, 999)) +
            1/(RRF_K + dr_den.get(j, 999)) +
            1/(RRF_K + dr_bm.get(j, 999))
        ),
        reverse=True,
    )
    return pool[:top_n]

print("Cell 15 OK — retrieval helpers ready")



#@@ CELL 8R @@ original lines 3335-3494
# =========================================================================
# CELL 8R — Restore Checkpoints from Drive  (run after kernel restart)
# =========================================================================
# RESTART SEQUENCE after a crash / kernel restart:
#
#     Cell 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8R → continue from Cell 9
#
# Cells 4–6 are cheap CPU cells and MUST be rerun (they rebuild df_kb,
# df_test, KB_NAMES, MON_TO_KBID, GNER — none of which are checkpointed;
# they are deterministic under SEED, so they reproduce exactly).
# Cell 7 MUST be rerun (reloads mE5 / BGE-M3 / reranker models).
# ONLY the expensive encoding Cells 8 + 8B are replaced by this cell.
#
# Self-bootstrapping: mounts Drive and imports numpy / faiss itself, so a
# skipped prerequisite produces a clear message instead of a NameError.
#
# RAM-aware restore:
#   · kb_me5 / kb_dense_bge are NEVER used after index construction →
#     opened memory-mapped (≈0 RAM) instead of loaded.
#   · index_labse is restored from Drive if present, otherwise rebuilt
#     in-place from kb_labse (then kb_labse is freed) — the original
#     checkpoint cell did not save it, which broke the LaBSE baseline
#     and Cell 32 latency after restore.
#   · ColBERT vectors are accepted in both formats (.pkl — new, .npy —
#     legacy) so existing Drive checkpoints keep working.
# =========================================================================

# import os as _os, gc as _gc, pickle as _pickle
# import numpy as np
# import scipy.sparse as _sp
# try:
#     import faiss
# except ImportError:
#     raise ImportError(
#         "faiss is not installed on this kernel — run Cell 1 (installs) "
#         "before Cell 8R.")

# def _ram_gb():
#     try:
#         import psutil
#         return psutil.virtual_memory().used / 1e9
#     except Exception:
#         return float('nan')

# ── Mount Google Drive if on Colab and not mounted ────────────────────────
# CKPT_DIR = '/content/drive/MyDrive/GeoRAG_v5_checkpoints'
# if not _os.path.isdir('/content/drive/MyDrive'):
#     try:
#         from google.colab import drive as _gdrive
#         _gdrive.mount('/content/drive')
#     except Exception:
#         pass

# _required = ['q_me5.npy', 'q_dense_bge.npy', 'kb_labse.npy', 'q_labse.npy',
#              'index_me5.faiss', 'index_bge.faiss',
#              'bm25.pkl', 'tfidf_vec.pkl', 'kb_sparse.pkl', 'q_sparse.pkl',
#              'tfidf_mat.npz']
# _missing_ckpts = [f for f in _required
#                   if not _os.path.exists(f'{CKPT_DIR}/{f}')]
# _has_colbert = any(
#     _os.path.exists(f'{CKPT_DIR}/{f}')
#     for f in ('kb_colbert_bge_flat.npy', 'kb_colbert_bge.pkl',
#               'kb_colbert_bge.npy'))
# if not _has_colbert:
#     _missing_ckpts.append('kb_colbert_bge.(pkl|npy)')
# if _missing_ckpts:
#     print(f"  [Cell 8R] no checkpoints at {CKPT_DIR}; skipping restore "
#           "(fresh encodings already in memory).")
#     _SKIP_8R = True

# print(f"Restoring checkpoints from Drive …  [RAM: {_ram_gb():.1f} GB]")

# ── Query-side vectors (needed by every baseline) ─────────────────────────
# q_me5       = np.load(f'{CKPT_DIR}/q_me5.npy')
# q_dense_bge = np.load(f'{CKPT_DIR}/q_dense_bge.npy')
# q_labse     = np.load(f'{CKPT_DIR}/q_labse.npy')

# ── KB-side dense vectors: memory-mapped (unused after index build) ──────
# kb_me5       = np.load(f'{CKPT_DIR}/kb_me5.npy',       mmap_mode='r') \
#     if _os.path.exists(f'{CKPT_DIR}/kb_me5.npy') else None
# kb_dense_bge = np.load(f'{CKPT_DIR}/kb_dense_bge.npy', mmap_mode='r') \
#     if _os.path.exists(f'{CKPT_DIR}/kb_dense_bge.npy') else None

# ── FAISS indices ─────────────────────────────────────────────────────────
# index_me5 = faiss.read_index(f'{CKPT_DIR}/index_me5.faiss')
# index_bge = faiss.read_index(f'{CKPT_DIR}/index_bge.faiss')

# if _os.path.exists(f'{CKPT_DIR}/index_labse.faiss'):
#     index_labse = faiss.read_index(f'{CKPT_DIR}/index_labse.faiss')
# else:
    # Legacy checkpoints (saved before index_labse was added to Cell 8C):
    # rebuild deterministically from kb_labse, then free it.
#     kb_labse = np.ascontiguousarray(
#         np.load(f'{CKPT_DIR}/kb_labse.npy'), dtype='float32')
#     index_labse = faiss.IndexFlatIP(kb_labse.shape[1])
#     index_labse.add(kb_labse)
#     del kb_labse
#     _gc.collect()
#     print("  index_labse rebuilt from kb_labse.npy (legacy checkpoint)")

# ── ColBERT token vectors ─────────────────────────────────────────────────
# Queries (small) are loaded fully. KB vectors (large) are loaded via a
# memory-mapped flat store if present (free-tier RAM saver), exposing a
# list-like view so colbert_maxsim's kb_vecs_list[j] indexing is unchanged.
# class _MMapColBERT:
#     """List-like, read-only view over a memory-mapped flat ColBERT store.
#     kb[j] returns the j-th entity's (n_tokens x dim) vector block, copied
#     out of the mmap on access. Near-zero resident RAM."""
#     def __init__(self, flat_path, off_path):
#         self._flat = np.load(flat_path, mmap_mode='r')
#         self._off  = np.load(off_path)
#     def __len__(self):
#         return len(self._off) - 1
#     def __getitem__(self, j):
#         a, b = int(self._off[j]), int(self._off[j + 1])
#         return np.asarray(self._flat[a:b], dtype='float32')

# if _os.path.exists(f'{CKPT_DIR}/kb_colbert_bge_flat.npy'):
#     kb_colbert_bge = _MMapColBERT(f'{CKPT_DIR}/kb_colbert_bge_flat.npy',
#                                   f'{CKPT_DIR}/kb_colbert_bge_offsets.npy')
#     print(f"  ColBERT KB: memory-mapped ({len(kb_colbert_bge)} entities, "
#           f"~0 RAM)")
# elif _os.path.exists(f'{CKPT_DIR}/kb_colbert_bge.pkl'):
#     with open(f'{CKPT_DIR}/kb_colbert_bge.pkl', 'rb') as f:
#         kb_colbert_bge = _pickle.load(f)
#     print("  ColBERT KB: loaded from .pkl (no mmap store found — rerun "
#           "Cell 8C once to enable the low-RAM mmap path)")
# else:
#     _arr = np.load(f'{CKPT_DIR}/kb_colbert_bge.npy', allow_pickle=True)
#     kb_colbert_bge = list(_arr); del _arr; _gc.collect()

# if _os.path.exists(f'{CKPT_DIR}/q_colbert_bge.pkl'):
#     with open(f'{CKPT_DIR}/q_colbert_bge.pkl', 'rb') as f:
#         q_colbert_bge = _pickle.load(f)
# else:
#     _arr = np.load(f'{CKPT_DIR}/q_colbert_bge.npy', allow_pickle=True)
#     q_colbert_bge = list(_arr); del _arr; _gc.collect()

# ── BM25 + TF-IDF + sparse weights ────────────────────────────────────────
# with open(f'{CKPT_DIR}/bm25.pkl',      'rb') as f: bm25      = _pickle.load(f)
# with open(f'{CKPT_DIR}/tfidf_vec.pkl', 'rb') as f: tfidf_vec = _pickle.load(f)
# with open(f'{CKPT_DIR}/kb_sparse.pkl', 'rb') as f: kb_sparse = _pickle.load(f)
# with open(f'{CKPT_DIR}/q_sparse.pkl',  'rb') as f: q_sparse  = _pickle.load(f)
# tfidf_mat = _sp.load_npz(f'{CKPT_DIR}/tfidf_mat.npz')

# def sparse_score(q_w, kb_w):
#     return sum(w * kb_w.get(t, 0.0) for t, w in q_w.items())

# _gc.collect()
# print(f"✓ q_me5:        {q_me5.shape}")
# print(f"✓ q_dense_bge:  {q_dense_bge.shape}")
# print(f"✓ q_labse:      {q_labse.shape}")
# print(f"✓ index_me5:    {index_me5.ntotal} vectors")
# print(f"✓ index_bge:    {index_bge.ntotal} vectors")
# print(f"✓ index_labse:  {index_labse.ntotal} vectors")
# print(f"✓ ColBERT:      {len(kb_colbert_bge)} KB / {len(q_colbert_bge)} Q")
# print(f"✓ bm25, tfidf, sparse weights restored  [RAM: {_ram_gb():.1f} GB]")
# print("Cell 8R OK — continue from Cell 9 "
#       "(only Cells 8 + 8B are skipped; 4–7 must already have run)")

