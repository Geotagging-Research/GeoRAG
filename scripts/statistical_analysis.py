"""Statistical significance tests (McNemar, Wilcoxon, Holm, Cohen's d).

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 20 @@ original lines 4399-4464
# =========================================================================
# CELL 20 — Statistical Significance Tests
# =========================================================================

print(f"\n{'='*70}")
print(" STATISTICAL SIGNIFICANCE — GeoRAG v5.0 vs all systems")
print(f"{'='*70}")

# R@1 is a BINARY (hit/miss) paired outcome, so the correct test is
# McNemar's, not Wilcoxon (which assumes continuous/ordinal data). We use
# McNemar on R@1, Wilcoxon on the continuous MRR, and Holm correction for
# the family of comparisons (uniformly more powerful than Bonferroni).
ref_v5     = all_results['georag_v5']['R@1'].values
ref_mrr    = all_results['georag_v5']['MRR@10'].values

def _mcnemar_p(a_hits, b_hits):
    a = np.asarray(a_hits).astype(bool); b = np.asarray(b_hits).astype(bool)
    b01 = int(np.sum(~a & b)); b10 = int(np.sum(a & ~b))
    nd  = b01 + b10
    if nd == 0: return 1.0, b01, b10
    return float(stats.binomtest(min(b01, b10), nd, 0.5).pvalue), b01, b10

def _holm(pvals):
    pv = np.asarray(pvals, float); m = len(pv); order = np.argsort(pv)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min((m - rank) * pv[i], 1.0)); adj[i] = run
    return adj

_modes, _praw_r1, _praw_mrr, _rows = [], [], [], []
for mode, df_r in all_results.items():
    if mode == 'georag_v5': continue
    comp = df_r['R@1'].values
    n    = min(len(ref_v5), len(comp))
    a, b = ref_v5[:n], comp[:n]
    p_mc, b01, b10 = _mcnemar_p(a, b)
    try:
        _, p_w = wilcoxon(ref_mrr[:n], df_r['MRR@10'].values[:n])
    except Exception:
        p_w = 1.0
    d      = cohens_d(a, b)
    delta  = (a.mean() - b.mean()) * 100
    _modes.append(mode); _praw_r1.append(p_mc); _praw_mrr.append(p_w)
    _rows.append({'Method': METHOD_LABEL.get(mode, mode),
                  'Δ R@1 (pp)': round(delta, 2),
                  'b10 (v5 wins)': b10, 'b01 (v5 loses)': b01,
                  'McNemar p': round(p_mc, 4),
                  'Wilcoxon MRR p': round(p_w, 4),
                  "Cohen's d": round(d, 3)})

_holm_r1  = _holm(_praw_r1)
_holm_mrr = _holm(_praw_mrr)
for i, r in enumerate(_rows):
    r['McNemar p (Holm)'] = round(float(_holm_r1[i]), 4)
    r['Stars'] = sig_label(float(_holm_r1[i]), 1)   # already corrected
    r['Significant'] = '✓' if _holm_r1[i] < 0.05 else '✗'
    _d_val = r["Cohen's d"]
    print(f"  vs {r['Method']:<35} Δ={r['Δ R@1 (pp)']:+.2f}pp  "
          f"McNemar p(Holm)={r['McNemar p (Holm)']:.4f}  "
          f"d={_d_val:.3f}  {r['Stars']}")

sig_df = pd.DataFrame(_rows).sort_values('Δ R@1 (pp)', ascending=False)
_savecsv(sig_df, 'results_significance.csv', index=False)
print("Cell 20 OK — McNemar on R@1, Wilcoxon on MRR, Holm-corrected")


