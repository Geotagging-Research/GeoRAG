"""Main results table, LaTeX tables and abstract numbers, qualitative examples.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 21 @@ original lines 4465-4514
# =========================================================================
# CELL 21 — Main Results Table
# =========================================================================

DISPLAY_ORDER = [
    'tfidf', 'bm25', 'bge_sparse', 'bge_dense', 'bge_colbert',
    'labse', 'me5_large', 'translate_ret', 'georag_ce',
    'georag_rag_kb', 'georag_rag_wiki', 'georag_v4',
    'georag_v5_kb', 'georag_v5_norerank', 'georag_v5_nocoord',
    'georag_v5_nodisambig', 'georag_v5',
]

rows = []
for mode in DISPLAY_ORDER:
    if mode not in all_results: continue
    r   = all_results[mode]
    m, lo, hi = bootstrap_ci(r['R@1'].values)
    rows.append({
        'Method'    : METHOD_LABEL.get(mode, mode),
        '_mode'     : mode,
        'R@1'       : round(m, 4),
        'R@1_lo'    : round(lo, 4),
        'R@1_hi'    : round(hi, 4),
        'R@5'       : round(r['R@5'].mean(), 4),
        'R@10'      : round(r['R@10'].mean(), 4),
        'MRR@10'    : round(r['MRR@10'].mean(), 4),
        'Hit@1'     : round(r['Hit@1'].mean(), 4),
        'MAP@10'    : round(r['MAP@10'].mean(), 4),
        'nDCG@10'   : round(r['nDCG@10'].mean(), 4),
    })

main_table = pd.DataFrame(rows)
_savecsv(main_table, 'results_main_table.csv', index=False)

print(f"\n{'='*100}")
print(" MAIN RESULTS TABLE")
print(f"{'='*100}")
print(main_table.drop(columns='_mode').set_index('Method')
      [['R@1','R@1_lo','R@1_hi','R@5','R@10','MRR@10','nDCG@10','MAP@10']]
      .to_string())

# Gain over v4.0
v5_r1 = main_table.loc[main_table['_mode'] == 'georag_v5', 'R@1'].values
v4_r1 = main_table.loc[main_table['_mode'] == 'georag_v4', 'R@1'].values
if len(v5_r1) and len(v4_r1):
    print(f"\n  GeoRAG v5.0 gain over v4.0: "
          f"{(v5_r1[0] - v4_r1[0])*100:+.2f}pp R@1")
print("Cell 21 OK")



#@@ CELL 30 @@ original lines 4904-4998
# =========================================================================
# CELL 30 — LaTeX Tables + Abstract Numbers
# =========================================================================

print(f"\n{'='*100}")
print(" LaTeX TABLE 1 — Complete Results (camera-ready)")
print(f"{'='*100}")
print(r"""\begin{table*}[t]
\centering
\caption{Retrieval performance on GeoQueryCA.
95\% bootstrap CI on R@1. $\dagger$ retrieval-only baselines.
$\ddagger$ GeoRAG RAG variants. $\star$ best overall.}
\label{tab:main}
\begin{tabular}{llccccccc}
\toprule
\textbf{Type} & \textbf{Method} & \textbf{R@1 [95\%CI]}
 & \textbf{R@5} & \textbf{R@10} & \textbf{MRR@10}
 & \textbf{Hit@1} & \textbf{MAP@10} & \textbf{nDCG@10} \\
\midrule""")

for _, row_t in main_table.iterrows():
    best = (row_t['_mode'] == 'georag_v5')
    fmt  = lambda v: (f"\\textbf{{{v:.4f}}}" if best else f"{v:.4f}")
    ci   = f" [{row_t['R@1_lo']:.3f}--{row_t['R@1_hi']:.3f}]"
    note = ('$^{\\star}$' if row_t['_mode'] == 'georag_v5' else
            '$^{\\ddagger}$' if 'rag' in row_t['_mode'] or 'v5' in row_t['_mode']
            else '$^{\\dagger}$')
    print(f" & {row_t['Method']}{note} & "
          f"{fmt(row_t['R@1'])}{ci} & "
          f"{fmt(row_t['R@5'])} & {fmt(row_t['R@10'])} & "
          f"{fmt(row_t['MRR@10'])} & {fmt(row_t['Hit@1'])} & "
          f"{fmt(row_t['MAP@10'])} & {fmt(row_t['nDCG@10'])} \\\\")
    if row_t['_mode'] in ('georag_ce', 'georag_v4'):
        print("\\midrule")

print(r"""\bottomrule
\end{tabular}
\end{table*}""")

# ── Abstract claim numbers ────────────────────────────────────────────────
print(f"\n{'='*70}")
print(" ABSTRACT CLAIM NUMBERS")
print(f"{'='*70}")

v5_r  = all_results.get('georag_v5')
v4_r  = all_results.get('georag_v4')
bm_r  = all_results.get('bm25')
col_r = all_results.get('bge_colbert')
me5_r = all_results.get('me5_large')

if v5_r is not None:
    m5, lo5, hi5 = bootstrap_ci(v5_r['R@1'].values)
    print(f"  GeoRAG v5.0 R@1   = {m5:.4f} [{lo5:.4f}–{hi5:.4f}]")

    if bm_r is not None:
        t, p = stats.ttest_rel(v5_r['R@1'].values, bm_r['R@1'].values)
        print(f"  vs BM25            : "
              f"+{(m5 - bm_r['R@1'].mean())*100:.1f}pp  p={p:.3e}")

    if col_r is not None:
        t, p = stats.ttest_rel(v5_r['R@1'].values, col_r['R@1'].values)
        d    = cohens_d(v5_r['R@1'].values, col_r['R@1'].values)
        print(f"  vs BGE-M3 ColBERT  : "
              f"{(m5 - col_r['R@1'].mean())*100:+.1f}pp  "
              f"p={p:.3e}  d={d:.3f}")

    if me5_r is not None:
        t, p = stats.ttest_rel(v5_r['R@1'].values, me5_r['R@1'].values)
        d    = cohens_d(v5_r['R@1'].values, me5_r['R@1'].values)
        print(f"  vs mE5-large       : "
              f"{(m5 - me5_r['R@1'].mean())*100:+.1f}pp  "
              f"p={p:.3e}  d={d:.3f}")

    if v4_r is not None:
        m4, lo4, hi4 = bootstrap_ci(v4_r['R@1'].values)
        t, p = stats.ttest_rel(v5_r['R@1'].values, v4_r['R@1'].values)
        print(f"  vs GeoRAG v4.0     : "
              f"{(m5 - m4)*100:+.1f}pp  p={p:.3e}")

    hard5 = v5_r[v5_r['Difficulty'] == 'Hard (Zero Overlap)']['R@1'].mean()
    print(f"  Hard regime R@1   = {hard5:.4f}")

    lr5 = v5_r[v5_r['Tier'] == 'Low-resource']['R@1'].mean()
    print(f"  Low-resource R@1  = {lr5:.4f}")

    ext_cov = v5_r['Ext_Hit'].mean() if 'Ext_Hit' in v5_r.columns else 0.0
    print(f"  Ext. coverage     = {ext_cov*100:.1f}%")

print(f"  LLM: {LLM_MODEL}")
print(f"  N_test={len(df_test)} | KB={len(df_kb)} | "
      f"{df_test['Query_Language'].nunique()} langs | "
      f"{df['Country'].nunique()} countries")
print("Cell 30 OK")



#@@ CELL 33 @@ original lines 5206-5294
# =========================================================================
# CELL 33 — Qualitative Examples
# =========================================================================
# Show concrete cases where GeoRAG v5.0 succeeds but mE5-large / v4.0 fail.
# Each example shows query → what mE5 retrieves → what v5.0 retrieves
# and which KB field + external source resolved the ambiguity.

def get_qualitative_examples(n_examples: int = 6) -> list:
    """
    Find illustrative examples where GeoRAG v5.0 correct
    but mE5-large wrong (v5_wins_me5) and cases where v5.0
    correct but v4.0 wrong (v5_wins_v4).
    """
    examples = []
    if 'georag_v5' not in all_results: return examples
    if 'me5_large'  not in all_results: return examples

    v5_res  = all_results['georag_v5'].reset_index(drop=True)
    me5_res = all_results['me5_large'].reset_index(drop=True)
    v4_res  = all_results.get('georag_v4',
                               pd.DataFrame()).reset_index(drop=True)

    # Cases where v5.0 correct AND mE5-large wrong
    me5_wrong = (me5_res['R@1'] == 0)
    v5_right  = (v5_res['R@1']  == 1)
    win_idx   = v5_res[v5_right & me5_wrong].index.tolist()

    for idx in win_idx[:n_examples]:
        gt     = v5_res.at[idx, 'GT']
        lang   = v5_res.at[idx, 'Language']
        diff   = v5_res.at[idx, 'Difficulty']
        region = v5_res.at[idx, 'Region']

        # Retrieve original query text
        orig = df_test[df_test['Monument'] == gt]['Query_Norm']
        query_text = orig.iloc[0] if len(orig) else '—'

        # Which KB field has the most discriminative tokens
        kb_row = df_kb[df_kb['Monument'] == gt]
        if len(kb_row):
            kb_row = kb_row.iloc[0]
            q_toks = set(query_text.lower().split())
            phys_toks = set(str(kb_row['Disambiguation_Cues']).lower().split())
            cult_toks = set(str(kb_row['Cultural_Significance']).lower().split())
            near_toks = set(str(kb_row['Nearby_Attractions']).lower().split())
            match_type = ('Physical Description'
                          if len(q_toks & phys_toks) >= 1
                          else 'Cultural Significance'
                          if len(q_toks & cult_toks) >= 1
                          else 'Nearby Landmarks'
                          if len(q_toks & near_toks) >= 1
                          else 'Semantic / Ext. Source')
        else:
            match_type = 'Unknown'

        me5_pred  = me5_res.at[idx, 'Pred'] if idx < len(me5_res) else '—'
        v5_pred   = v5_res.at[idx, 'Pred']
        v4_pred   = (v4_res.at[idx, 'Pred']
                     if len(v4_res) > idx else '—')

        examples.append({
            'Query'       : query_text[:120],
            'Language'    : lang,
            'Difficulty'  : diff.split(' (')[0],
            'Region'      : region,
            'Ground Truth': gt,
            'mE5-large'   : me5_pred,
            'GeoRAG v4.0' : v4_pred,
            'GeoRAG v5.0' : v5_pred,
            'Resolution'  : match_type,
        })

    return examples

examples = get_qualitative_examples(6)
if examples:
    qual_df = pd.DataFrame(examples)
    _savecsv(qual_df, 'results_qualitative_examples.csv', index=False)
    print(f"\n TABLE 4 — Qualitative Examples  "
          f"(v5.0 correct, mE5-large wrong)")
    print(qual_df[['Query','Language','Difficulty',
                   'Ground Truth','mE5-large',
                   'GeoRAG v5.0','Resolution']].to_string(index=False))
else:
    print("  No qualitative examples found "
          "(all results dicts may be empty).")
print("Cell 33 OK")


