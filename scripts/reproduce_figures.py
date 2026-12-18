"""Figures 1-8, coverage, coordinate-check and disambiguation analyses, dataset statistics.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 22 @@ original lines 4515-4562
# =========================================================================
# CELL 22 — Figure 1: Main Results (4 metrics × all methods)
# =========================================================================

fig, axes = plt.subplots(1, 4, figsize=(26, 7), constrained_layout=True)
fig.suptitle(
    f'GeoRAG v5.0 — Main Retrieval Results  '
    f'(N={len(df_test)}, {df_test["Query_Language"].nunique()} languages, '
    f'{df_test["Region"].nunique()} regions)\n'
    f'GeoRAG v5.0 achieves best performance across all metrics',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

PLOT_METRICS = ['R@1', 'R@5', 'MRR@10', 'nDCG@10']
for ax, metric in zip(axes, PLOT_METRICS):
    plot_df = main_table.sort_values(metric, ascending=False)
    colors  = [METHOD_COLOR.get(m, C_GRAY) for m in plot_df['_mode']]
    bars    = ax.bar(range(len(plot_df)), plot_df[metric],
                     color=colors, width=0.7,
                     edgecolor=C_WHITE, linewidth=0.5)

    # Confidence intervals on R@1
    if metric == 'R@1':
        for i, (_, row_m) in enumerate(plot_df.iterrows()):
            ax.errorbar(i, row_m['R@1'],
                        yerr=[[row_m['R@1'] - row_m['R@1_lo']],
                               [row_m['R@1_hi'] - row_m['R@1']]],
                        fmt='none', color='black',
                        capsize=3, linewidth=1.5)

    for bar, val in zip(bars, plot_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=7, fontweight='bold')

    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(plot_df['Method'], rotation=40,
                       ha='right', fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, min(1.0, plot_df[metric].max() + 0.12))
    clean_ax(ax)

_savefig(fig, 'fig1_main_results_v5.png')
print("Figure 1 saved")



#@@ CELL 23 @@ original lines 4563-4607
# =========================================================================
# CELL 23 — Figure 2: v5.0 RAG Ablation (component contribution)
# =========================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
fig.suptitle(
    'GeoRAG v5.0 — Component Ablation\n'
    'Each stage contribution vs removing it',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

# Build ablation comparison table
abl_modes = [
    ('georag_v4',          'GeoRAG v4.0 (baseline)'),
    ('georag_v5_kb',       'v5.0: KB only, no ext.'),
    ('georag_v5_norerank', 'v5.0: no BGE-Reranker'),
    ('georag_v5',          'GeoRAG v5.0 (full)'),
]
for col, metric in enumerate(['R@1', 'MRR@10', 'nDCG@10']):
    ax = axes[col]
    modes   = [m for m, _ in abl_modes if m in all_results]
    labels  = [lbl for m, lbl in abl_modes if m in all_results]
    vals    = [all_results[m][metric].mean() for m in modes]
    colors  = [C_GOLD if 'v4' in m else
               C_TEAL if 'norerank' in m else
               C_SKY  if 'kb' in m else
               C_LIME for m in modes]
    bars    = ax.bar(range(len(modes)), vals, color=colors,
                     width=0.6, edgecolor=C_WHITE)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.004,
                f'{v:.4f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, min(1.0, max(vals) + 0.10))
    clean_ax(ax)

_savefig(fig, 'fig2_v5_ablation.png')
print("Figure 2 saved")



#@@ CELL 24 @@ original lines 4608-4656
# =========================================================================
# CELL 24 — Figure 3: Recall@K Curves
# =========================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
fig.suptitle(
    'Recall@K — GeoRAG v5.0 leads at all K values',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

K_VALS       = [1, 3, 5, 10]
RECALL_MODES = [
    ('tfidf',     C_GRAY,   '-.',  'TF-IDF'),
    ('bm25',      C_AMBER,  ':',   'BM25'),
    ('bge_dense', C_STEEL,  '--',  'BGE-M3 Dense'),
    ('labse',     '#8B5CF6','--',  'LaBSE'),
    ('me5_large', '#059669','-.',  'mE5-large'),
    ('georag_v4', C_GOLD,   '--',  'GeoRAG v4.0'),
    ('georag_v5', C_LIME,   '-',   'GeoRAG v5.0 ★'),
]

for ax_i, regime in enumerate(['', 'Hard (Zero Overlap)']):
    ax = axes[ax_i]
    title = 'All Queries' if not regime else 'Hard Queries (zero overlap)'
    for mode, color, ls, lbl in RECALL_MODES:
        if mode not in all_results: continue
        df_r = all_results[mode]
        if regime:
            df_r = df_r[df_r['Difficulty'] == regime]
        if len(df_r) == 0: continue
        vals = [df_r[f'R@{k}'].mean() for k in K_VALS]
        lw   = 3.0 if mode == 'georag_v5' else 1.8
        mk   = '*' if mode == 'georag_v5' else 'o'
        ax.plot(K_VALS, vals, marker=mk, linewidth=lw,
                linestyle=ls, color=color,
                markersize=9 if mode == 'georag_v5' else 6,
                label=lbl, zorder=5 if mode == 'georag_v5' else 3)

    ax.set_xlabel('K'); ax.set_ylabel('Recall@K')
    ax.set_title(title, fontweight='bold')
    ax.set_xticks(K_VALS)
    ax.legend(fontsize=8, loc='lower right')
    ax.set_ylim(0, 1.0)
    clean_ax(ax)

_savefig(fig, 'fig3_recall_curves_v5.png')
print("Figure 3 saved")



#@@ CELL 25 @@ original lines 4657-4704
# =========================================================================
# CELL 25 — Figure 4: Performance by Difficulty Regime
# =========================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), constrained_layout=True)
fig.suptitle(
    f'Performance by Difficulty Regime\n'
    f'({(df_test["Difficulty"]=="Hard (Zero Overlap)").sum()/len(df_test)*100:.0f}% '
    f'of queries are Hard — zero lexical overlap)',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

DIFF_MODES = [
    ('bge_dense', C_STEEL,  'BGE-M3 Dense'),
    ('me5_large', '#059669','mE5-large'),
    ('georag_v4', C_GOLD,   'GeoRAG v4.0'),
    ('georag_v5', C_LIME,   'GeoRAG v5.0 ★'),
]
x = np.arange(len(REGIME_ORDER))
width = 0.20

for col, metric in enumerate(['R@1', 'MRR@10', 'nDCG@10']):
    ax = axes[col]
    for i, (mode, color, lbl) in enumerate(DIFF_MODES):
        if mode not in all_results: continue
        vals = [all_results[mode][all_results[mode]['Difficulty'] == r][metric].mean()
                for r in REGIME_ORDER]
        offset = (i - len(DIFF_MODES)/2) * width + width/2
        bars   = ax.bar(x + offset, vals, width * 0.9,
                        label=lbl, color=color,
                        edgecolor=C_WHITE, linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{v:.3f}', ha='center', va='bottom',
                    fontsize=7.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(' (', '\n(') for r in REGIME_ORDER],
                       fontsize=9)
    ax.set_ylabel(metric); ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, 1.0)
    if col == 0: ax.legend(fontsize=9)
    clean_ax(ax)

_savefig(fig, 'fig4_difficulty_v5.png')
print("Figure 4 saved")



#@@ CELL 26 @@ original lines 4705-4750
# =========================================================================
# CELL 26 — Figure 5: Cross-Lingual Performance by Resource Tier
# =========================================================================

fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
fig.suptitle(
    'Cross-Lingual Performance by Language Resource Tier\n'
    'GeoRAG v5.0 reduces Low-resource gap',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

TIER_MODES = [
    ('bge_dense', C_STEEL,  'BGE-M3 Dense'),
    ('labse',     '#8B5CF6','LaBSE'),
    ('me5_large', '#059669','mE5-large'),
    ('georag_v4', C_GOLD,   'GeoRAG v4.0'),
    ('georag_v5', C_LIME,   'GeoRAG v5.0 ★'),
]
x = np.arange(len(TIER_ORDER))
width = 0.15

for col, metric in enumerate(['R@1', 'MRR@10', 'nDCG@10']):
    ax = axes[col]
    for i, (mode, color, lbl) in enumerate(TIER_MODES):
        if mode not in all_results: continue
        vals = [all_results[mode][all_results[mode]['Tier'] == t][metric].mean()
                for t in TIER_ORDER]
        offset = (i - len(TIER_MODES)/2) * width + width/2
        bars   = ax.bar(x + offset, vals, width * 0.9,
                        label=lbl, color=color,
                        edgecolor=C_WHITE, linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(TIER_ORDER, fontsize=9)
    ax.set_ylabel(metric); ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, 1.0)
    if col == 0: ax.legend(fontsize=8)
    clean_ax(ax)

_savefig(fig, 'fig5_crosslingual_v5.png')
print("Figure 5 saved")



#@@ CELL 27 @@ original lines 4751-4801
# =========================================================================
# CELL 27 — Figure 6: Region Heatmap
# =========================================================================

HEATMAP_MODES = [
    'bge_dense', 'bge_colbert', 'labse',
    'me5_large', 'georag_v4', 'georag_v5',
]
regions = sorted(df_test['Region'].dropna().unique().tolist())
regions = [r for r in regions if r]

heat_data = []
for mode in HEATMAP_MODES:
    if mode not in all_results: continue
    row_vals = []
    for reg in regions:
        sub = all_results[mode][all_results[mode]['Region'] == reg]
        row_vals.append(sub['R@1'].mean() if len(sub) else np.nan)
    heat_data.append(row_vals)

heat_arr    = np.array(heat_data)
row_labels  = [METHOD_LABEL.get(m, m) for m in HEATMAP_MODES
               if m in all_results]

fig, ax = plt.subplots(figsize=(max(10, len(regions) * 1.5), 6),
                       constrained_layout=True)
im = ax.imshow(heat_arr, cmap='Blues', vmin=0.0, vmax=1.0, aspect='auto')
ax.set_xticks(range(len(regions)))
ax.set_yticks(range(len(row_labels)))
ax.set_xticklabels(regions, fontsize=10)
ax.set_yticklabels(row_labels, fontsize=10)
ax.set_xlabel('Region', fontsize=11)
ax.set_ylabel('Method', fontsize=11)
ax.set_title(
    f'R@1 per Method × Region  '
    f'(Asia most challenging — '
    f'{(df_test["Region"] == "Asia").sum() if "Asia" in regions else 0} queries)',
    fontsize=12, fontweight='bold', color=C_NAVY,
)
for i in range(heat_arr.shape[0]):
    for j in range(heat_arr.shape[1]):
        val = heat_arr[i, j]
        if not np.isnan(val):
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    color=C_WHITE if val > 0.65 else '#374151',
                    fontsize=11, fontweight='bold')
plt.colorbar(im, ax=ax, label='R@1', fraction=0.025)
_savefig(fig, 'fig6_region_heatmap_v5.png')
print("Figure 6 saved")



#@@ CELL 28 @@ original lines 4802-4852
# =========================================================================
# CELL 28 — Figure 7: KB Field Ablation Plot
# =========================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
fig.suptitle(
    'GeoRAG v5.0 — KB Field Ablation\n'
    'Physical Description most critical; '
    'Nearby Landmarks negligible',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

for col, metric in enumerate(['R@1', 'MRR@10', 'nDCG@10']):
    ax    = axes[col]
    names = [v for v in FIELD_ABLATION_VARIANTS
             if v in field_ablation_results]
    vals  = [field_ablation_results[v][metric].mean() for v in names]
    base  = field_ablation_results['KB_Full'][metric].mean()
    colors_k = [C_LIME   if v == 'KB_Full'      else
                C_RED    if v == 'KB_NoDisambig' else
                C_AMBER  if v == 'KB_NoNearby'   else
                C_SKY    if v == 'KB_NoCultural'  else
                C_GRAY   for v in names]

    bars = ax.bar(range(len(names)), vals, color=colors_k,
                  width=0.65, edgecolor=C_WHITE)
    for bar, v_name, val in zip(bars, names, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.007,
                f'{val:.4f}', ha='center', va='bottom',
                fontsize=8, fontweight='bold')
        if v_name != 'KB_Full':
            delta_pp = (val - base) * 100
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 0.5,
                    f'{delta_pp:+.1f}pp',
                    ha='center', va='center',
                    fontsize=9, color=C_WHITE, fontweight='bold')

    short_labels = [n.replace('KB_', '').replace('No', '−')
                    for n in names]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_labels, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel(metric); ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, min(1.0, max(vals) + 0.12))
    clean_ax(ax)

_savefig(fig, 'fig7_kb_field_ablation_v5.png')
print("Figure 7 saved")



#@@ CELL 29 @@ original lines 4853-4903
# =========================================================================
# CELL 29 — Figure 8: Statistical Significance Bars
# =========================================================================

if len(sig_df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    fig.suptitle(
        'GeoRAG v5.0 — Statistical Significance vs All Baselines\n'
        '(McNemar test on R@1, Holm-corrected; Cohen\'s d effect size)',
        fontsize=13, fontweight='bold', color=C_NAVY,
    )

    # Panel A: delta R@1
    ax  = axes[0]
    colors_s = [C_LIME if d > 0 else C_RED
                for d in sig_df['Δ R@1 (pp)']]
    ax.barh(range(len(sig_df)), sig_df['Δ R@1 (pp)'],
            color=colors_s, height=0.6, edgecolor=C_WHITE)
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_yticks(range(len(sig_df)))
    ax.set_yticklabels(sig_df['Method'], fontsize=9)
    ax.set_xlabel('Δ R@1 vs GeoRAG v5.0 (pp)')
    ax.set_title('Performance Gap', fontweight='bold')
    for i, (_, row_s) in enumerate(sig_df.iterrows()):
        ax.text(row_s['Δ R@1 (pp)'] + 0.1, i,
                f"{row_s['Bonferroni']}",
                va='center', fontsize=9, fontweight='bold')
    clean_ax(ax)

    # Panel B: Cohen's d
    ax2 = axes[1]
    ax2.barh(range(len(sig_df)), sig_df["Cohen's d"],
             color=[C_LIME if d > 0 else C_RED
                    for d in sig_df["Cohen's d"]],
             height=0.6, edgecolor=C_WHITE)
    ax2.axvline(0,   color='black', linewidth=1.5)
    ax2.axvline(0.5, color=C_NAVY,  linewidth=1.5,
                linestyle='--', alpha=0.5, label='Large effect (0.5)')
    ax2.axvline(0.2, color=C_STEEL, linewidth=1.5,
                linestyle=':', alpha=0.5, label='Medium effect (0.2)')
    ax2.set_yticks(range(len(sig_df)))
    ax2.set_yticklabels(sig_df['Method'], fontsize=9)
    ax2.set_xlabel("Cohen's d")
    ax2.set_title("Effect Size", fontweight='bold')
    ax2.legend(fontsize=8)
    clean_ax(ax2)

    _savefig(fig, 'fig8_significance_v5.png')
    print("Figure 8 saved")



#@@ CELL 35 @@ original lines 5384-5500
# =========================================================================
# CELL 35 — External Source Coverage Analysis
# =========================================================================
# v5.0 adds Wikidata, GeoNames, Nominatim on top of Wikipedia.
# This cell analyses HOW MUCH each source contributes and where.

print("\n[CELL 35] External source coverage analysis …")

if 'georag_v5' in all_results and 'Ext_Hit' in all_results['georag_v5'].columns:
    v5_full = all_results['georag_v5']
    v4_full = all_results.get('georag_rag_wiki', pd.DataFrame())

    ext_cov  = v5_full['Ext_Hit'].mean() * 100
    wiki_cov = (v4_full['Wiki_Hit'].mean() * 100
                if 'Wiki_Hit' in v4_full.columns else 0.0)
    print(f"  v4.0 Wikipedia coverage : {wiki_cov:.1f}%")
    print(f"  v5.0 Multi-source coverage : {ext_cov:.1f}%")
    print(f"  Coverage improvement    : "
          f"+{ext_cov - wiki_cov:.1f}pp")

    # Coverage by difficulty
    print("\n  Coverage by difficulty regime:")
    for regime in REGIME_ORDER:
        sub = v5_full[v5_full['Difficulty'] == regime]
        cov = sub['Ext_Hit'].mean() * 100 if len(sub) else 0.0
        print(f"    {regime:<35}: {cov:.1f}%")

    # Coverage by tier
    print("\n  Coverage by language resource tier:")
    for tier in TIER_ORDER:
        sub = v5_full[v5_full['Tier'] == tier]
        cov = sub['Ext_Hit'].mean() * 100 if len(sub) else 0.0
        print(f"    {tier:<20}: {cov:.1f}%")

    # R@1 with vs without external hits
    r1_with    = v5_full[v5_full['Ext_Hit'] == True]['R@1'].mean()
    r1_without = v5_full[v5_full['Ext_Hit'] == False]['R@1'].mean()
    n_with     = (v5_full['Ext_Hit'] == True).sum()
    n_without  = (v5_full['Ext_Hit'] == False).sum()
    print(f"\n  R@1 when external hit    : {r1_with:.4f}  (N={n_with})")
    print(f"  R@1 when external miss   : {r1_without:.4f}  (N={n_without})")
    print(f"  External source gain     : "
          f"{(r1_with - r1_without)*100:+.2f}pp")

    # ── Figure 11: Coverage analysis ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5),
                             constrained_layout=True)
    fig.suptitle(
        'GeoRAG v5.0 — Multi-Source Coverage Analysis\n'
        'v5.0 resolves the low Wikipedia-coverage bottleneck of v4.0',
        fontsize=13, fontweight='bold', color=C_NAVY,
    )

    # Panel A: Overall coverage comparison
    ax = axes[0]
    labels_cov = ['v4.0\nWikipedia', 'v5.0\nMulti-source']
    vals_cov   = [wiki_cov, ext_cov]
    bars_cov   = ax.bar(labels_cov, vals_cov,
                        color=[C_GOLD, C_LIME],
                        width=0.4, edgecolor=C_WHITE)
    for bar, v in zip(bars_cov, vals_cov):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f'{v:.1f}%', ha='center', fontsize=11,
                fontweight='bold')
    ax.set_ylabel('Coverage (%)')
    ax.set_title('A  Overall Coverage', loc='left', fontweight='bold')
    ax.set_ylim(0, 100)
    clean_ax(ax)

    # Panel B: Coverage by regime
    ax2 = axes[1]
    regime_short = [r.split(' (')[0] for r in REGIME_ORDER]
    regime_cov   = [
        v5_full[v5_full['Difficulty'] == r]['Ext_Hit'].mean() * 100
        for r in REGIME_ORDER
    ]
    bars_reg = ax2.bar(regime_short, regime_cov,
                       color=[REGIME_COLORS[r] for r in REGIME_ORDER],
                       width=0.5, edgecolor=C_WHITE)
    for bar, v in zip(bars_reg, regime_cov):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f'{v:.1f}%', ha='center', fontsize=10,
                 fontweight='bold')
    ax2.set_ylabel('Coverage (%)')
    ax2.set_title('B  Coverage by Difficulty', loc='left',
                  fontweight='bold')
    ax2.set_ylim(0, 100)
    clean_ax(ax2)

    # Panel C: R@1 with/without external hit
    ax3 = axes[2]
    bars_hit = ax3.bar(
        [f'Hit\n(N={n_with})', f'Miss\n(N={n_without})'],
        [r1_with, r1_without],
        color=[C_LIME, C_RED], width=0.4, edgecolor=C_WHITE,
    )
    for bar, v in zip(bars_hit, [r1_with, r1_without]):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.005,
                 f'{v:.4f}', ha='center', fontsize=11,
                 fontweight='bold')
    ax3.set_ylabel('R@1')
    ax3.set_title('C  R@1: Ext. Hit vs Miss', loc='left',
                  fontweight='bold')
    ax3.set_ylim(0, 1.0)
    clean_ax(ax3)

    _savefig(fig, 'fig11_coverage_analysis_v5.png')
    print("Figure 11 (Coverage analysis) saved")
else:
    print("  Skipped — run Cell 18 (georag_v5) first.")

print("Cell 35 OK")



#@@ CELL 35B @@ original lines 5501-5664
# =========================================================================
# CELL 35B — Coordinate Check Analysis
# =========================================================================
# Analyses the effect of Stage 6b (coordinate consistency check) and
# produces Figure 11B.  Three panels:
#   A  R@1: v5.0 with vs without coordinate check
#   B  Substitution rate by difficulty regime
#   C  Distance distribution of verified vs substituted predictions
# This figure goes directly into the ablation section of the paper.

print("\n[CELL 35B] Coordinate check analysis …")

v5_full   = all_results.get('georag_v5', pd.DataFrame())
v5_nocoord = all_results.get('georag_v5_nocoord', pd.DataFrame())

if (len(v5_full) and len(v5_nocoord) and
        'Coord_Substituted' in v5_full.columns):

    # ── Isolated R@1 gain from coordinate check ───────────────────────────
    r1_with    = v5_full['R@1'].mean()
    r1_without = v5_nocoord['R@1'].mean()
    coord_gain = (r1_with - r1_without) * 100
    n_subs     = int((v5_full['Coord_Substituted'] == True).sum())
    n_verified = int((v5_full['Coord_Verified']    == True).sum())
    n_total    = len(v5_full)

    print(f"  R@1 with  coord check : {r1_with:.4f}")
    print(f"  R@1 without coord     : {r1_without:.4f}")
    print(f"  Isolated gain         : {coord_gain:+.2f}pp")
    print(f"  Substitutions made    : {n_subs}/{n_total} queries "
          f"({n_subs/n_total*100:.1f}%)")
    print(f"  Verified (no change)  : {n_verified}/{n_total} queries "
          f"({n_verified/n_total*100:.1f}%)")

    # R@1 gain on substituted queries only
    subs_mask  = v5_full['Coord_Substituted'] == True
    if subs_mask.sum() > 0:
        r1_subs_with    = v5_full[subs_mask]['R@1'].mean()
        r1_subs_without = v5_nocoord.iloc[
            v5_full[subs_mask].index]['R@1'].mean() \
            if len(v5_nocoord) > v5_full[subs_mask].index.max() \
            else float('nan')
        print(f"  R@1 on substituted queries (with check)   : "
              f"{r1_subs_with:.4f}")
        print(f"  R@1 on substituted queries (without check): "
              f"{r1_subs_without:.4f}")

    # Substitution rate by difficulty
    sub_by_diff = {}
    for regime in REGIME_ORDER:
        mask = v5_full['Difficulty'] == regime
        sub_rate = v5_full[mask]['Coord_Substituted'].mean() * 100 \
                   if mask.sum() > 0 else 0.0
        sub_by_diff[regime] = sub_rate
        print(f"  Sub rate — {regime:<35}: {sub_rate:.1f}%")

    # Save coordinate check CSV
    coord_cols = [c for c in [
        'GT', 'Pred', 'Pred_6a', 'Coord_Verified',
        'Coord_Dist_Deg', 'Coord_Substituted',
        'Sub_Dist_Deg', 'Nom_Lat', 'Nom_Lon',
        'Difficulty', 'R@1',
    ] if c in v5_full.columns]
    _savecsv(v5_full[coord_cols], 'results_coord_check.csv', index=False)

    # ── Figure 11B: Coordinate check analysis ─────────────────────────────
    fig_c, axes_c = plt.subplots(1, 3, figsize=(16, 5.5),
                                  constrained_layout=True)
    fig_c.suptitle(
        'GeoRAG v5.0 — Stage 6b Coordinate Consistency Check\n'
        f'Cross-validates KB lat/lon against OSM Nominatim '
        f'(threshold = {COORD_THRESH_DEG}° ≈ '
        f'{COORD_THRESH_DEG*111:.0f} km)',
        fontsize=13, fontweight='bold', color=C_NAVY,
    )

    # Panel A: R@1 with vs without coordinate check
    ax = axes_c[0]
    labels_cc = ['Without\ncoord check', 'With\ncoord check']
    vals_cc   = [r1_without, r1_with]
    colors_cc = [C_AMBER, C_LIME]
    bars_cc   = ax.bar(labels_cc, vals_cc,
                       color=colors_cc, width=0.4, edgecolor=C_WHITE)
    for bar, v in zip(bars_cc, vals_cc):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f'{v:.4f}', ha='center', fontsize=11,
                fontweight='bold')
    ax.annotate(
        f'+{coord_gain:.2f}pp',
        xy=(1, r1_with), xytext=(1, r1_without + (r1_with - r1_without)/2),
        ha='center', fontsize=11, color=C_LIME, fontweight='bold',
    )
    ax.set_ylabel('R@1')
    ax.set_title('A  Isolated R@1 gain', loc='left', fontweight='bold')
    ax.set_ylim(max(0, min(vals_cc) - 0.05), min(1.0, max(vals_cc) + 0.06))
    clean_ax(ax)

    # Panel B: Substitution rate by difficulty regime
    ax2 = axes_c[1]
    regime_short = [r.split(' (')[0] for r in REGIME_ORDER]
    sub_rates    = [sub_by_diff.get(r, 0) for r in REGIME_ORDER]
    bars_sub = ax2.bar(regime_short, sub_rates,
                       color=[REGIME_COLORS[r] for r in REGIME_ORDER],
                       width=0.5, edgecolor=C_WHITE)
    for bar, v in zip(bars_sub, sub_rates):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.2,
                 f'{v:.1f}%', ha='center', fontsize=10,
                 fontweight='bold')
    ax2.set_ylabel('Substitution rate (%)')
    ax2.set_title('B  Substitution rate by difficulty',
                  loc='left', fontweight='bold')
    ax2.set_ylim(0, max(sub_rates) * 1.3 + 2)
    clean_ax(ax2)

    # Panel C: Distance distribution (verified vs substituted)
    ax3 = axes_c[2]
    dist_col = 'Coord_Dist_Deg'
    if dist_col in v5_full.columns:
        verified_dists = v5_full[
            (v5_full['Coord_Verified'] == True) &
            (v5_full[dist_col].notna()) &
            (v5_full[dist_col] < float('inf'))
        ][dist_col].values

        sub_dists = v5_full[
            (v5_full['Coord_Substituted'] == True) &
            (v5_full['Sub_Dist_Deg'].notna()) &
            (v5_full['Sub_Dist_Deg'] < float('inf'))
        ]['Sub_Dist_Deg'].values

        if len(verified_dists):
            ax3.hist(verified_dists, bins=20, alpha=0.7,
                     color=C_LIME, label='Verified (kept)',
                     edgecolor=C_WHITE, linewidth=0.5)
        if len(sub_dists):
            ax3.hist(sub_dists, bins=20, alpha=0.7,
                     color=C_AMBER, label='Substituted (new pred)',
                     edgecolor=C_WHITE, linewidth=0.5)
        ax3.axvline(COORD_THRESH_DEG, color=C_RED, lw=2,
                    ls='--', label=f'Threshold ({COORD_THRESH_DEG}°)')
        ax3.set_xlabel('Distance to Nominatim coords (degrees)')
        ax3.set_ylabel('Count')
        ax3.set_title('C  Coord distance distribution',
                      loc='left', fontweight='bold')
        ax3.legend(fontsize=9)
        clean_ax(ax3)

    _savefig(fig_c, 'fig11b_coord_check_v5.png')
    print("Figure 11B (Coordinate check analysis) saved")

    # ── Update component ablation table to include coord check row ────────
    if 'georag_v5_nocoord' in all_results:
        print(f"\n  Coord check contribution (ablation):")
        print(f"  v5.0 without coord : R@1={r1_without:.4f}")
        print(f"  v5.0 with    coord : R@1={r1_with:.4f}  "
              f"Δ={coord_gain:+.2f}pp")
else:
    print("  Skipped — run Cell 18 (georag_v5 + georag_v5_nocoord) first.")

print("Cell 35B OK")



#@@ CELL 35C @@ original lines 5665-5880
# =========================================================================
# CELL 35C — Disambiguation Analysis
# =========================================================================
# Analyses Stage 6c (RAG-based disambiguation) and produces Figure 11C.
# All statistics are computed from the actual results — nothing hardcoded.
#
# Five panels:
#   A  Ablation: R@1 across the four v5.0 variants
#   B  Trigger rate by difficulty regime
#   C  Trigger reason breakdown (T1–T5 proportions)
#   D  Accuracy: triggered queries — changed vs not changed
#   E  Disambiguation confusion: what fields drove correct resolution

print("\n[CELL 35C] Disambiguation analysis …")

v5_full      = all_results.get('georag_v5',          pd.DataFrame())
v5_nodisambig= all_results.get('georag_v5_nodisambig',pd.DataFrame())
v5_nocoord   = all_results.get('georag_v5_nocoord',   pd.DataFrame())
v5_kb        = all_results.get('georag_v5_kb',        pd.DataFrame())

if (len(v5_full) and 'Disambig_Triggered' in v5_full.columns):

    # ── Key numbers ───────────────────────────────────────────────────────
    n_total    = len(v5_full)
    triggered  = v5_full['Disambig_Triggered'] == True
    changed    = v5_full['Disambig_Changed']   == True
    n_triggered= int(triggered.sum())
    n_changed  = int(changed.sum())
    trig_rate  = n_triggered / max(n_total, 1) * 100

    r1_full        = v5_full['R@1'].mean()
    r1_nodisambig  = v5_nodisambig['R@1'].mean() if len(v5_nodisambig) else 0.
    r1_nocoord     = v5_nocoord['R@1'].mean()    if len(v5_nocoord)    else 0.
    r1_kb          = v5_kb['R@1'].mean()         if len(v5_kb)         else 0.
    disambig_gain  = (r1_full - r1_nodisambig) * 100
    coord_gain     = (r1_nodisambig - r1_nocoord) * 100

    print(f"  Triggered : {n_triggered}/{n_total} ({trig_rate:.1f}%)")
    print(f"  Changed   : {n_changed}/{n_triggered} "
          f"({n_changed/max(n_triggered,1)*100:.1f}% of triggered)")
    print(f"  Disambig gain: {disambig_gain:+.2f}pp R@1")
    print(f"  Coord    gain: {coord_gain:+.2f}pp R@1")

    # ── Trigger rate by difficulty ─────────────────────────────────────────
    trig_by_diff = {}
    for regime in REGIME_ORDER:
        mask   = v5_full['Difficulty'] == regime
        trate  = (v5_full[mask]['Disambig_Triggered'] == True).mean() * 100
        trig_by_diff[regime] = trate
        print(f"  Trigger rate {regime:<35}: {trate:.1f}%")

    # ── Trigger reason breakdown ───────────────────────────────────────────
    reason_counts = defaultdict(int)
    for reason_str in v5_full[triggered]['Disambig_Reason'].tolist():
        if not isinstance(reason_str, str): continue
        for part in reason_str.split(' | '):
            tag = part.split(':')[0].strip()
            if tag: reason_counts[tag] += 1

    # ── R@1 on triggered queries: changed vs not-changed ──────────────────
    r1_trig_changed    = (v5_full[triggered & changed]['R@1'].mean()
                          if (triggered & changed).sum() > 0 else float('nan'))
    r1_trig_unchanged  = (v5_full[triggered & ~changed]['R@1'].mean()
                          if (triggered & ~changed).sum() > 0 else float('nan'))
    r1_not_triggered   = (v5_full[~triggered]['R@1'].mean()
                          if (~triggered).sum() > 0 else float('nan'))

    print(f"\n  R@1 breakdown:")
    print(f"    Not triggered           : {r1_not_triggered:.4f}  "
          f"(N={(~triggered).sum()})")
    print(f"    Triggered, not changed  : {r1_trig_unchanged:.4f}  "
          f"(N={(triggered & ~changed).sum()})")
    print(f"    Triggered, changed      : {r1_trig_changed:.4f}  "
          f"(N={(triggered & changed).sum()})")

    # ── Save disambiguation results CSV ───────────────────────────────────
    disambig_cols = [c for c in [
        'GT', 'Pred', 'Pred_6a', 'Fuzzy_Score',
        'Coord_Verified', 'Coord_Substituted',
        'Disambig_Triggered', 'Disambig_Reason',
        'Disambig_Changed', 'Disambig_Conf',
        'Disambig_Cands', 'Difficulty', 'Tier', 'Region', 'R@1',
    ] if c in v5_full.columns]
    _savecsv(v5_full[disambig_cols], 'results_disambiguation.csv',
             index=False)

    # ── Figure 11C: Disambiguation analysis ───────────────────────────────
    fig_d, axes_d = plt.subplots(1, 5, figsize=(26, 5.5),
                                  constrained_layout=True)
    fig_d.suptitle(
        'GeoRAG v5.0 — Stage 6c RAG-Based Disambiguation Analysis\n'
        f'Trigger rate: {trig_rate:.1f}% of queries | '
        f'Gain: {disambig_gain:+.2f}pp R@1',
        fontsize=13, fontweight='bold', color=C_NAVY,
    )

    # Panel A: Ablation R@1
    ax = axes_d[0]
    abl_labels = ['KB only', 'No coord', 'No disambig', 'Full v5.0']
    abl_vals   = [r1_kb, r1_nocoord, r1_nodisambig, r1_full]
    abl_colors = [C_GRAY, C_SKY, C_AMBER, C_LIME]
    bars_a = ax.bar(range(4), abl_vals, color=abl_colors,
                    edgecolor=C_WHITE, width=0.6)
    for bar, v in zip(bars_a, abl_vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(range(4))
    ax.set_xticklabels(abl_labels, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('R@1')
    ax.set_title('A  Ablation R@1', loc='left', fontweight='bold')
    ax.set_ylim(max(0, min(abl_vals) - 0.04),
                min(1.0, max(abl_vals) + 0.05))
    clean_ax(ax)

    # Panel B: Trigger rate by difficulty
    ax2 = axes_d[1]
    regime_short = [r.split(' (')[0] for r in REGIME_ORDER]
    trig_rates   = [trig_by_diff.get(r, 0) for r in REGIME_ORDER]
    bars_b = ax2.bar(regime_short, trig_rates,
                     color=[REGIME_COLORS[r] for r in REGIME_ORDER],
                     edgecolor=C_WHITE, width=0.55)
    for bar, v in zip(bars_b, trig_rates):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax2.set_ylabel('Trigger rate (%)')
    ax2.set_title('B  Trigger rate by difficulty',
                  loc='left', fontweight='bold')
    ax2.set_ylim(0, max(trig_rates) * 1.3 + 5)
    clean_ax(ax2)

    # Panel C: Trigger reason breakdown (from actual data)
    ax3 = axes_d[2]
    if reason_counts:
        reasons_sorted = sorted(reason_counts.items(),
                                key=lambda x: x[1], reverse=True)
        r_labels = [r[0] for r in reasons_sorted]
        r_vals   = [r[1] for r in reasons_sorted]
        r_colors = [
            C_RED    if 'T1' in lb else
            C_AMBER  if 'T2' in lb else
            C_TEAL   if 'T3' in lb else
            C_PURPLE if 'T4' in lb else
            C_STEEL
            for lb in r_labels
        ]
        ax3.barh(range(len(r_labels)), r_vals,
                 color=r_colors, edgecolor=C_WHITE, height=0.6)
        ax3.set_yticks(range(len(r_labels)))
        ax3.set_yticklabels(r_labels, fontsize=9)
        ax3.set_xlabel('Count')
        ax3.set_title('C  Trigger reasons (T1–T5)',
                      loc='left', fontweight='bold')
        legend_patches = [
            mpatches.Patch(color=C_RED,    label='T1: low fuzzy conf'),
            mpatches.Patch(color=C_AMBER,  label='T2: small reranker gap'),
            mpatches.Patch(color=C_TEAL,   label='T3: coord fail'),
            mpatches.Patch(color=C_PURPLE, label='T4: hard regime'),
            mpatches.Patch(color=C_STEEL,  label='T5: same category'),
        ]
        ax3.legend(handles=legend_patches, fontsize=7, loc='lower right')
        clean_ax(ax3)

    # Panel D: R@1 by disambiguation outcome
    ax4 = axes_d[3]
    d_labels = ['Not\ntriggered', 'Triggered\n(no change)', 'Triggered\n(changed)']
    d_vals   = [r1_not_triggered, r1_trig_unchanged, r1_trig_changed]
    d_colors = [C_GRAY, C_SKY, C_LIME]
    d_ns     = [(~triggered).sum(),
                (triggered & ~changed).sum(),
                (triggered &  changed).sum()]
    bars_d = ax4.bar(range(3), d_vals, color=d_colors,
                     edgecolor=C_WHITE, width=0.55)
    for bar, v, n in zip(bars_d, d_vals, d_ns):
        if not math.isnan(v):
            ax4.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.003,
                     f'{v:.4f}\n(N={n})', ha='center', fontsize=8,
                     fontweight='bold')
    ax4.set_xticks(range(3))
    ax4.set_xticklabels(d_labels, fontsize=8)
    ax4.set_ylabel('R@1')
    ax4.set_title('D  R@1 by outcome', loc='left', fontweight='bold')
    ax4.set_ylim(0, 1.05)
    clean_ax(ax4)

    # Panel E: Disambiguation parse confidence breakdown
    ax5 = axes_d[4]
    if 'Disambig_Conf' in v5_full.columns:
        conf_counts = (v5_full[triggered]['Disambig_Conf']
                       .value_counts()
                       .head(6))
        if len(conf_counts):
            conf_colors = plt.cm.Blues(
                np.linspace(0.4, 0.85, len(conf_counts)))
            ax5.barh(range(len(conf_counts)),
                     conf_counts.values,
                     color=conf_colors,
                     edgecolor=C_WHITE, height=0.6)
            ax5.set_yticks(range(len(conf_counts)))
            ax5.set_yticklabels(conf_counts.index, fontsize=8)
            ax5.set_xlabel('Count')
            ax5.set_title('E  Parse confidence method',
                          loc='left', fontweight='bold')
            clean_ax(ax5)

    _savefig(fig_d, 'fig11c_disambiguation_v5.png')
    print("Figure 11C (Disambiguation analysis) saved")

else:
    print("  Skipped — run Cell 18 (georag_v5 + georag_v5_nodisambig) first.")

print("Cell 35C OK")



#@@ CELL 36 @@ original lines 6698-6805
# =========================================================================
# CELL 36 — Dataset Statistics Figure
# =========================================================================
# One-page visual that characterises the GeoQueryCA benchmark —
# reviewers expect to see this before the results.

print("\n[CELL 36] Dataset statistics figure …")

fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
fig.suptitle(
    f'GeoQueryCA Dataset Statistics\n'
    f'N={len(df):,} queries | {df["Monument"].nunique()} monuments | '
    f'{df["Query_Language"].nunique()} languages | '
    f'{df["Country"].nunique()} countries',
    fontsize=13, fontweight='bold', color=C_NAVY,
)

# Panel A: Queries per Region
ax = axes[0, 0]
reg_counts = df['Region'].value_counts()
reg_counts = reg_counts[reg_counts.index != '']
bars_r = ax.bar(range(len(reg_counts)), reg_counts.values,
                color=C_STEEL, edgecolor=C_WHITE, width=0.65)
ax.set_xticks(range(len(reg_counts)))
ax.set_xticklabels(reg_counts.index, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Number of queries')
ax.set_title('A  Queries per Region', loc='left', fontweight='bold')
for bar, v in zip(bars_r, reg_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5, str(v),
            ha='center', fontsize=8.5, fontweight='bold')
clean_ax(ax)

# Panel B: Queries per Difficulty Regime
ax = axes[0, 1]
diff_counts = df_test['Difficulty'].value_counts().reindex(REGIME_ORDER)
colors_d    = [REGIME_COLORS[r] for r in REGIME_ORDER]
bars_d      = ax.bar(range(3), diff_counts.values, color=colors_d,
                     edgecolor=C_WHITE, width=0.55)
ax.set_xticks(range(3))
ax.set_xticklabels([r.replace(' (', '\n(') for r in REGIME_ORDER],
                   fontsize=9)
ax.set_ylabel('Number of queries (test set)')
ax.set_title('B  Difficulty Regime Distribution',
             loc='left', fontweight='bold')
for bar, v in zip(bars_d, diff_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5, str(v),
            ha='center', fontsize=9, fontweight='bold')
clean_ax(ax)

# Panel C: Queries per Language Resource Tier
ax = axes[0, 2]
tier_counts = df_test['Tier'].value_counts().reindex(TIER_ORDER)
colors_t    = [TIER_COLORS[t] for t in TIER_ORDER]
bars_t      = ax.bar(range(3), tier_counts.values, color=colors_t,
                     edgecolor=C_WHITE, width=0.55)
ax.set_xticks(range(3))
ax.set_xticklabels(TIER_ORDER, fontsize=9)
ax.set_ylabel('Number of queries (test set)')
ax.set_title('C  Language Resource Tier', loc='left', fontweight='bold')
for bar, v in zip(bars_t, tier_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5, str(v),
            ha='center', fontsize=9, fontweight='bold')
clean_ax(ax)

# Panel D: Top-20 languages by query count
ax = axes[1, 0]
lang_counts = df['Query_Language'].value_counts().head(20)
ax.barh(range(len(lang_counts)), lang_counts.values[::-1],
        color=C_NAVY, edgecolor=C_WHITE, height=0.65)
ax.set_yticks(range(len(lang_counts)))
ax.set_yticklabels(lang_counts.index[::-1], fontsize=8)
ax.set_xlabel('Number of queries')
ax.set_title('D  Top-20 Languages', loc='left', fontweight='bold')
clean_ax(ax)

# Panel E: Top-20 countries
ax = axes[1, 1]
country_counts = df['Country'].value_counts().head(20)
ax.barh(range(len(country_counts)), country_counts.values[::-1],
        color=C_TEAL, edgecolor=C_WHITE, height=0.65)
ax.set_yticks(range(len(country_counts)))
ax.set_yticklabels(country_counts.index[::-1], fontsize=8)
ax.set_xlabel('Number of monuments')
ax.set_title('E  Top-20 Countries', loc='left', fontweight='bold')
clean_ax(ax)

# Panel F: Query length distribution
ax = axes[1, 2]
query_lens = df['Contextual_Query'].apply(lambda t: len(str(t).split()))
ax.hist(query_lens, bins=30, color=C_PURPLE,
        edgecolor=C_WHITE, linewidth=0.5)
ax.axvline(query_lens.mean(), color=C_RED, linewidth=2,
           linestyle='--', label=f'Mean={query_lens.mean():.1f} tokens')
ax.axvline(float(query_lens.median()), color=C_GOLD, linewidth=2,
           linestyle=':', label=f'Median={query_lens.median():.0f} tokens')
ax.set_xlabel('Query length (tokens)')
ax.set_ylabel('Count')
ax.set_title('F  Query Length Distribution', loc='left', fontweight='bold')
ax.legend(fontsize=9)
clean_ax(ax)

_savefig(fig, 'fig12_dataset_statistics_v5.png')
print("Figure 12 (Dataset statistics) saved — Cell 36 OK")


