"""ZIP exports and reproducibility statement.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 31 @@ original lines 4999-5037
# =========================================================================
# CELL 31 — Final ZIP Export
# =========================================================================

ALL_FIGS = [_out(f) for f in [
    'fig1_main_results_v5.png',
    'fig2_v5_ablation.png',
    'fig3_recall_curves_v5.png',
    'fig4_difficulty_v5.png',
    'fig5_crosslingual_v5.png',
    'fig6_region_heatmap_v5.png',
    'fig7_kb_field_ablation_v5.png',
    'fig8_significance_v5.png',
]]

ALL_CSVS = (
    [_out(f'results_{m}.csv') for m in BASELINE_MODES] +
    [_out('results_georag_rag_kb.csv'),
     _out('results_georag_rag_wiki.csv'),
     _out('results_georag_v4.csv'),
     _out('results_georag_v5_kb.csv'),
     _out('results_georag_v5_norerank.csv'),
     _out('results_georag_v5.csv'),
     _out('results_significance.csv'),
     _out('results_main_table.csv')] +
    [_out(f'results_ablation_{v}.csv')
     for v in FIELD_ABLATION_VARIANTS]
)

print(f"\n{'='*60}")
print(" PACKING — GeoRAG_v5_Complete_Results.zip")
print(f"{'='*60}")
_savezip('GeoRAG_v5_Complete_Results.zip', ALL_FIGS + ALL_CSVS)

print(f"\n{'='*65}")
print(f" GeoRAG v5.0 PIPELINE COMPLETE")
print(f"{'='*65}")



#@@ CELL 36B @@ original lines 6806-6914
# =========================================================================
# CELL 36B — Reproducibility Statement (Q1 requirement)
# =========================================================================
# Documents exact package versions, random seeds, and hardware specs.
# Output is saved as reproducibility_statement.txt for the appendix.
# =========================================================================

import platform, datetime

# ── Set all random seeds for reproducibility ────────────────────────────
RANDOM_SEED = 42
import random
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
try:
    import torch
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
except Exception:
    pass

# ── Collect environment info ─────────────────────────────────────────────
import pkg_resources as _pkg

KEY_PACKAGES = [
    'torch', 'transformers', 'sentence-transformers', 'faiss-gpu-cu12',
    'faiss-cpu', 'FlagEmbedding', 'rank-bm25', 'scikit-learn',
    'numpy', 'pandas', 'scipy', 'huggingface-hub', 'accelerate',
    'bitsandbytes', 'tqdm', 'requests', 'langdetect',
]

pkg_versions = {}
for pkg in KEY_PACKAGES:
    try:
        pkg_versions[pkg] = _pkg.get_distribution(pkg).version
    except Exception:
        pkg_versions[pkg] = 'not installed'

gpu_info = 'N/A'
try:
    import torch
    if torch.cuda.is_available():
        gpu_info = (f"{torch.cuda.get_device_name(0)} | "
                    f"VRAM {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB | "
                    f"CUDA {torch.version.cuda}")
except Exception:
    pass

repro_lines = [
    "=" * 70,
    " GeoRAG v5.0 — Reproducibility Statement",
    "=" * 70,
    f"  Date/Time     : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}",
    f"  Python        : {platform.python_version()}",
    f"  OS            : {platform.system()} {platform.release()}",
    f"  GPU           : {gpu_info}",
    f"  Random Seed   : {RANDOM_SEED}  (numpy, torch, random, cudnn.deterministic=True)",
    "",
    "  Models:",
    f"    Retriever 1 : intfloat/multilingual-e5-large",
    f"    Retriever 2 : BAAI/bge-m3  (dense + sparse + ColBERT)",
    f"    Retriever 3 : sentence-transformers/LaBSE",
    f"    Reranker    : BAAI/bge-reranker-v2-m3",
    f"    LLM         : {LLM_MODEL}  (4-bit quantised, bitsandbytes)",
    "",
    "  Dataset:",
    f"    Name        : GeoQueryCA",
    f"    Queries     : {len(df_test)} (test split)",
    f"    KB entries  : {len(df_kb)} monuments",
    f"    Languages   : {df_test['Query_Language'].nunique()}",
    f"    Countries   : {df['Country'].nunique()}",
    "",
    "  Hyperparameters:",
    f"    TOP_K (retrieval pool) : 50",
    f"    RAG_TOP_K (LLM context): 5",
    f"    RRF_K                  : 60",
    f"    Bootstrap CI iterations: 1000",
    f"    max_new_tokens (LLM)   : 64",
    f"    BGE-M3 max_length      : 512",
    f"    LaBSE device           : CPU (memory constraint)",
    "",
    "  Package Versions:",
]
for pkg, ver in pkg_versions.items():
    repro_lines.append(f"    {pkg:<30} {ver}")

repro_lines += [
    "",
    "  Evaluation Protocol:",
    "    - All metrics computed per-query, aggregated with bootstrap CI (n=1000)",
    "    - Significance: paired Wilcoxon signed-rank + paired t-test",
    "    - Multiple comparison correction: Bonferroni",
    "    - Effect size: Cohen's d",
    "    - All figure outputs: 600 dpi PNG + PDF",
    "=" * 70,
]

repro_text = "\n".join(repro_lines)
print(repro_text)

repro_path = _out('reproducibility_statement.txt')
with open(repro_path, 'w') as f:
    f.write(repro_text)
auto_download(repro_path)
print("\nCell 36B OK — reproducibility_statement.txt saved")


#@@ CELL 37 @@ original lines 6915-7065
# =========================================================================
# CELL 37 — Final Updated ZIP Export (all figures + CSVs)
# =========================================================================

ALL_FIGS_FINAL = [_out(f) for f in [
    'fig1_main_results_v5.png',
    'fig2_v5_ablation.png',
    'fig3_recall_curves_v5.png',
    'fig4_difficulty_v5.png',
    'fig5_crosslingual_v5.png',
    'fig6_region_heatmap_v5.png',
    'fig7_kb_field_ablation_v5.png',
    'fig8_significance_v5.png',
    'fig9_latency_v5.png',
    'fig10_topk_sensitivity_v5.png',
    'fig11_coverage_analysis_v5.png',
    'fig11b_coord_check_v5.png',
    'fig11c_disambiguation_v5.png',
    'fig12_dataset_statistics_v5.png',
    'fig13_geocoding_accuracy_v5.png',
    'fig14_geotag_quality_v5.png',
    'fig15_coord_validation_v5.png',   # only if Cell 35F ran (key-gated)
    'fig16_disambig_analysis_v5.png',
]]

ALL_CSVS_FINAL = (
    [_out(f'results_{m}.csv') for m in BASELINE_MODES] +
    [_out('results_georag_rag_kb.csv'),
     _out('results_georag_rag_wiki.csv'),
     _out('results_georag_v4.csv'),
     _out('results_georag_v5_kb.csv'),
     _out('results_georag_v5_norerank.csv'),
     _out('results_georag_v5_nocoord.csv'),
     _out('results_georag_v5_nodisambig.csv'),
     _out('results_georag_v5.csv'),
     _out('results_significance.csv'),
     _out('results_main_table.csv'),
     _out('results_latency.csv'),
     _out('results_topk_sensitivity.csv'),
     _out('results_qualitative_examples.csv'),
     _out('results_coord_check.csv'),
     _out('results_disambiguation.csv'),
     _out('results_geocoding.csv'),
     _out('results_geocoding_summary.csv'),
     _out('results_reverse_geocoding.csv'),
     _out('results_geotags.csv'),
     _out('geotags_sample.json'),
     _out('results_coord_validation.csv'),  # only if Cell 35F ran
     _out('results_gazetteer.csv'),
     _out('results_llm_zeroshot.csv'),
     _out('results_significance.csv'),
     _out('results_disambig_errors.csv'),
     _out('reproducibility_statement.txt')] +
    [_out(f'results_ablation_{v}.csv')
     for v in FIELD_ABLATION_VARIANTS]
)

print(f"\n{'='*60}")
print(" PACKING — GeoRAG_v5_Complete_Results.zip")
print(f"{'='*60}")
_savezip('GeoRAG_v5_Complete_Results.zip',
         ALL_FIGS_FINAL + ALL_CSVS_FINAL)

# ── Final summary ─────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(" GeoRAG v5.0 — FULL PIPELINE COMPLETE")
print(f"{'='*70}")

if 'georag_v5' in all_results:
    v5_r  = all_results['georag_v5']
    m5, lo5, hi5 = bootstrap_ci(v5_r['R@1'].values)
    me5_r1 = (all_results['me5_large']['R@1'].mean()
              if 'me5_large' in all_results else 0.0)
    v4_r1  = (all_results['georag_v4']['R@1'].mean()
              if 'georag_v4' in all_results else 0.0)
    print(f"""
  ┌──────────────────────────────────────────────────────┐
  │  GeoRAG v5.0 Final Performance                       │
  ├──────────────────────────────────────────────────────┤
  │  R@1  = {m5:.4f}  [95% CI: {lo5:.4f}–{hi5:.4f}]         │
  │  R@5  = {v5_r['R@5'].mean():.4f}                                │
  │  R@10 = {v5_r['R@10'].mean():.4f}                                │
  │  MRR  = {v5_r['MRR@10'].mean():.4f}                                │
  │  nDCG = {v5_r['nDCG@10'].mean():.4f}                                │
  ├──────────────────────────────────────────────────────┤
  │  vs mE5-large:   {(m5 - me5_r1)*100:+.2f}pp R@1                    │
  │  vs GeoRAG v4.0: {(m5 - v4_r1)*100:+.2f}pp R@1                    │
  │  LLM: {LLM_MODEL:<40}   │
  │  N_test={len(df_test)} | KB={len(df_kb)} monuments                    │
  │  {df_test['Query_Language'].nunique()} languages | {df['Country'].nunique()} countries                    │
  ├──────────────────────────────────────────────────────┤
  │  Figures : 12 PNG files                              │
  │  Tables  : {len(ALL_CSVS_FINAL)} CSV files                              │
  │  ZIP     : GeoRAG_v5_Complete_Results.zip            │
  └──────────────────────────────────────────────────────┘
""")

print("  Cells completed:")
cells = [
    " 0  Output dir & auto-download",
    " 1  Install dependencies",
    " 2  Imports, config, colour palette",
    " 3  Load dataset & coordinate parsing",
    " 4  Build KB + field variants",
    " 5  Train/test split + difficulty labels",
    " 6  GNER + language detection",
    " 7  Load mE5-large, BGE-M3, BGE-Reranker",
    " 8  Encode KB + queries → FAISS indices",
    " 8B Carry-over: LaBSE, BM25, TF-IDF, BGE-Sparse",
    " 9  Multilingual CE (v4.0 baseline)",
    "10  Wikipedia + Wikidata + GeoNames + Nominatim",
    "11  LLM loading (Llama-3-8B / Mistral fallback)",
    "12  Prompt templates (v5.0 Llama-3 + v4.0 carry-over)",
    "13  Entity extraction + fuzzy KB matching",
    "13C RAG-based disambiguation engine",
    "13D GeoTag engine (Google-Maps-style geocoder)",
    "14  Metric suite (R@K, MRR, nDCG, MAP, CI)",
    "15  Retrieval helpers (hybrid_v5, bge_rerank, hybrid_v4)",
    "15R Drive result checkpointing (crash resume)",
    "16  Non-RAG baselines (9 modes)",
    "17  GeoRAG v4.0 RAG variants (kb / wiki / full)",
    "17M Memory reclaim (free mCE + mE5 before v5.0)",
    "18  GeoRAG v5.0 RAG variants (kb / norerank / full)",
    "19  KB field ablation (5 variants, full pipeline)",
    "20  Statistical tests (Wilcoxon, t-test, Cohen d)",
    "21  Main results table + save CSV",
    "22  Fig 1: Main results (4 metrics × all methods)",
    "23  Fig 2: v5.0 component ablation",
    "24  Fig 3: Recall@K curves",
    "25  Fig 4: Difficulty regime breakdown",
    "26  Fig 5: Cross-lingual resource tier",
    "27  Fig 6: Region heatmap",
    "28  Fig 7: KB field ablation",
    "29  Fig 8: Statistical significance bars",
    "30  LaTeX tables + abstract claim numbers",
    "31  ZIP export (round 1)",
    "32  Fig 9: Inference latency",
    "33  Qualitative examples table",
    "34  Fig 10: RAG TOP_K sensitivity",
    "35  Fig 11: External source coverage",
    "35B Fig 11B: Coordinate check analysis",
    "35C Fig 11C: Disambiguation analysis",
    "35D Fig 13: Geocoding accuracy (4 precision tiers)",
    "35E Fig 14: Reverse geocoding + geotag export",
    "35F Fig 15: Dual-source coord validation (Google+OSM)",
    "36  Fig 12: Dataset statistics",
    "37  Final ZIP export (all 14 figs + all CSVs)",
]
for c in cells:
    print(f"    Cell {c}")
print(f"\n{'='*70}")
