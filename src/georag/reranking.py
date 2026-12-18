"""Cross-encoder reranking: BGE-Reranker-v2-M3 (GeoRAG) and multilingual MiniLM CE (GeoRAG+CE baseline).

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 7R @@ original lines 908-920
# ── BGE-Reranker-v2-M3 ────────────────────────────────────────────────────
# Loaded separately from BGE-M3 to keep VRAM manageable.
# Stays in memory through evaluation (used in Stage 2 and Stage 6c trigger T2).
print(f"[VRAM after BGE-M3: {_vram_used_gb():.2f} GB]")
print("Loading BGE-Reranker-v2-M3 …")
reranker = FlagReranker(
    'BAAI/bge-reranker-v2-m3',
    use_fp16=(DEVICE == 'cuda'),
)
print(f"[VRAM after Reranker: {_vram_used_gb():.2f} GB]")
print("Cell 7 OK — all retrieval models loaded")



#@@ CELL 9 @@ original lines 1135-1158
# =========================================================================
# CELL 9 — Multilingual CE (mCE) — kept for GeoRAG+CE baseline
# =========================================================================

from sentence_transformers import CrossEncoder
print("Loading multilingual CE …")
try:
    mce_model = CrossEncoder(
        'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device=DEVICE)
    print("  mCE loaded: mmarco-mMiniLMv2-L12-H384-v1")
except Exception as e:
    mce_model = CrossEncoder(
        'cross-encoder/ms-marco-MiniLM-L-6-v2', device=DEVICE)
    print(f"  mCE fallback: ms-marco-MiniLM-L-6-v2  ({e})")

def mce_rerank(query, cands, kb_texts, k=50):
    if not cands: return cands
    pairs  = [[query, kb_texts[j]] for j in cands[:k]]
    scores = mce_model.predict(pairs, show_progress_bar=False)
    return [cands[i] for i in np.argsort(scores)[::-1]]

print("Cell 9 OK")



#@@ CELL 15B @@ original lines 2606-2616
def bge_rerank(query: str, cands: list, kb_passages: list,
               k: int = 50) -> list:
    """
    BGE-Reranker-v2-M3 cross-encoder reranking.
    Pairs: (query, KB_Passage[j]) for top-k candidates.
    """
    if not cands: return cands
    pairs  = [[query, kb_passages[j]] for j in cands[:k]]
    scores = reranker.compute_score(pairs, normalize=True)
    return [cands[i] for i in np.argsort(scores)[::-1]]

