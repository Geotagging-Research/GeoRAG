"""Metric suite (R@K, MRR, nDCG, MAP, bootstrap CI) and geotagging evaluation (geocoding accuracy, reverse geocoding, dual-source validation).

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 14 @@ original lines 2502-2550
# =========================================================================
# CELL 14 — Metric Suite (identical to v4.0 for consistent comparison)
# =========================================================================

def compute_metrics(ranked_ids: list, gt_monument: str,
                    ks=(1, 3, 5, 10)) -> dict:
    gt_id = MON_TO_KBID.get(gt_monument, -1)
    out   = {}
    for k in ks:
        out[f'R@{k}'] = float(gt_id in ranked_ids[:k])
    mrr = 0.0
    for r, rid in enumerate(ranked_ids[:10], 1):
        if rid == gt_id: mrr = 1.0/r; break
    out['MRR@10'] = mrr
    out['Hit@1']  = float(bool(ranked_ids) and ranked_ids[0] == gt_id)
    out['P@1']    = out['Hit@1']
    hits, ap = 0, 0.0
    for r, rid in enumerate(ranked_ids[:10], 1):
        if rid == gt_id: hits += 1; ap += hits/r
    out['MAP@10'] = ap if hits > 0 else 0.0
    rel    = [float(rid == gt_id) for rid in ranked_ids[:10]]
    if len(rel) < 2: rel += [0.0] * (2 - len(rel))
    rel_arr = np.array([rel])
    out['nDCG@10'] = (float(ndcg_score(np.sort(rel_arr)[:, ::-1], rel_arr))
                      if rel_arr.sum() > 0 else 0.0)
    return out

def bootstrap_ci(vals, n=2000, seed=42):
    arr = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    m   = [rng.choice(arr, len(arr), replace=True).mean()
           for _ in range(n)]
    return (float(arr.mean()), float(np.percentile(m, 2.5)),
            float(np.percentile(m, 97.5)))

def cohens_d(a, b):
    diff = np.asarray(a, float) - np.asarray(b, float)
    return float(diff.mean() / (diff.std(ddof=1) + 1e-12))

def sig_label(p, n_tests=1):
    p_adj = min(p * n_tests, 1.0)
    if p_adj < 0.001: return '***'
    if p_adj < 0.01:  return '**'
    if p_adj < 0.05:  return '*'
    return 'n.s.'

print("Cell 14 OK — metrics, bootstrap CI, significance tests")



#@@ CELL 35D @@ original lines 5881-6121
# =========================================================================
# CELL 35D — Geocoding Accuracy Evaluation  (Figure 13)
# =========================================================================
# Coordinate-level evaluation — what reviewers will ask for in a
# geospatial-RAG paper. Entirely post-hoc (no model calls):
#
#   · Acc@tier   — fraction of queries whose PREDICTED coordinates fall
#                  within {100 m, 1 km, 10 km, 50 km} of the query's
#                  ground-truth coordinates (street/district/city/region)
#   · GeoErr     — geodesic (haversine) error in km, median + mean
#   · Ungrounded — geotag hallucination rate: prediction that cannot be
#                  grounded to any coordinate (KB or external)
#   · Plausible-wrong — wrong entity whose coordinates are nonetheless
#                  within 1 km of GT (near-duplicate confusions)
#
# Predicted coordinates per system = KB coordinates of the final predicted
# entity; for v5.0 the Nominatim coordinate is used as fallback when the
# KB entry lacks coordinates (APPROXIMATE tier in the GeoTag engine).
# =========================================================================

print("\n[CELL 35D] Geocoding accuracy evaluation …")

GEO_EVAL_SYSTEMS = [m for m in [
    'me5_large', 'bge_colbert', 'georag_ce',
    'georag_v4', 'georag_v5',
] if m in all_results and len(all_results[m])]

def geocoding_eval(res_df: pd.DataFrame) -> pd.DataFrame:
    """Per-query geodesic error + tier hits for one system's results."""
    rows = []
    n = min(len(res_df), len(df_test))
    for i in range(n):
        r  = res_df.iloc[i]
        tq = df_test.iloc[i]
        gt_la, gt_lo = tq.get('Lat_Dec'), tq.get('Lon_Dec')
        if not (_valid_coord(gt_la) and _valid_coord(gt_lo)):
            continue                              # no GT geometry → skip

        pred  = str(r.get('Pred', '') or '')
        kb_id = MON_TO_KBID.get(pred)
        p_la, p_lo = _KB_COORD_CACHE.get(kb_id, (None, None)) \
            if kb_id is not None else (None, None)
        # v5.0 fallback: Nominatim coordinate (APPROXIMATE geotag)
        if not (_valid_coord(p_la) and _valid_coord(p_lo)):
            p_la, p_lo = r.get('Nom_Lat'), r.get('Nom_Lon')

        grounded = _valid_coord(p_la) and _valid_coord(p_lo)
        err = haversine_km(gt_la, gt_lo, p_la, p_lo) if grounded \
              else float('inf')
        row = {
            'GT'        : r.get('GT', tq['Monument']),
            'Pred'      : pred,
            'Correct'   : float(r.get('R@1', 0.0)),
            'Grounded'  : grounded,
            'GeoErr_km' : err,
            'Region'    : r.get('Region', tq.get('Region', '')),
            'Language'  : r.get('Language', tq.get('Query_Language', '')),
            'Tier'      : r.get('Tier', ''),
            'Difficulty': r.get('Difficulty', tq.get('Difficulty', '')),
        }
        for tname, tkm in GEO_TIERS:
            row[f'Acc@{tname}'] = float(err <= tkm)
        # plausible-but-wrong: wrong entity, coordinates within 1 km
        row['Plausible_Wrong'] = float(
            (row['Correct'] < 0.5) and (err <= 1.0))
        rows.append(row)
    return pd.DataFrame(rows)

geo_evals, geo_summary_rows = {}, []
for sysname in GEO_EVAL_SYSTEMS:
    g = geocoding_eval(all_results[sysname])
    if not len(g):
        continue
    geo_evals[sysname] = g
    fin   = g['GeoErr_km'].replace(float('inf'), np.nan)
    # AUC of the log-error curve (Gritta et al. 2018 convention):
    # geodesic errors sorted ascending, ln(1+err) integrated
    # (trapezoid) and normalised by the maximum possible area.
    # Ungrounded predictions receive the antipodal maximum, so
    # hallucination is penalised. Range [0, 1]; LOWER is better.
    _e_sorted = np.sort(np.log1p(
        g['GeoErr_km'].replace(float('inf'), GEO_MAX_ERR_KM)
         .clip(0, GEO_MAX_ERR_KM).values))
    _trapz = getattr(np, 'trapezoid', None) or np.trapz  # NumPy 1.x/2.x
    auc_log = float(_trapz(_e_sorted) /
                    (max(len(_e_sorted) - 1, 1)
                     * np.log1p(GEO_MAX_ERR_KM)))
    # Bootstrap CI on the headline district-level (1 km) accuracy,
    # matching the statistical treatment of R@1 in Cells 16-18.
    _a1m, _a1lo, _a1hi = bootstrap_ci(
        g['Acc@' + GEO_TIERS[1][0]].values)
    summ  = {
        'System'        : METHOD_LABEL.get(sysname, sysname),
        'key'           : sysname,
        'N'             : len(g),
        'Ungrounded_%'  : (1 - g['Grounded'].mean()) * 100,
        'Median_err_km' : fin.median(),
        'Mean_err_km'   : fin.mean(),
        'PlausWrong_%'  : g['Plausible_Wrong'].mean() * 100,
        'AUC_logerr'    : auc_log,
        'Acc@1km_CI_lo' : _a1lo,
        'Acc@1km_CI_hi' : _a1hi,
    }
    for tname, _ in GEO_TIERS:
        summ[f'Acc@{tname}'] = g[f'Acc@{tname}'].mean()
    geo_summary_rows.append(summ)
    print(f"  {summ['System']:<28} "
          f"Acc@1km={summ['Acc@District (<1 km)']:.4f} "
          f"[{summ['Acc@1km_CI_lo']:.4f}-{summ['Acc@1km_CI_hi']:.4f}]  "
          f"Acc@161km={summ['Acc@Geoparsing (<161 km)']:.4f}  "
          f"AUC={summ['AUC_logerr']:.4f}  "
          f"med-err={summ['Median_err_km']:.2f} km  "
          f"ungrounded={summ['Ungrounded_%']:.1f}%")

if geo_evals:
    geo_summary = pd.DataFrame(geo_summary_rows)
    _savecsv(geo_summary.drop(columns='key'),
             'results_geocoding_summary.csv', index=False)
    if 'georag_v5' in geo_evals:
        _savecsv(geo_evals['georag_v5'],
                 'results_geocoding.csv', index=False)

    # ── Figure 13: Geocoding accuracy ─────────────────────────────────────
    fig_g, axes_g = plt.subplots(2, 2, figsize=(15, 11),
                                 constrained_layout=True)
    fig_g.suptitle(
        'Geocoding Accuracy — Coordinate-Level Evaluation\n'
        'Geodesic error between predicted and ground-truth coordinates '
        '(street / district / city / region tiers)',
        fontsize=13, fontweight='bold', color=C_NAVY)

    # Panel A: tier accuracy, grouped bars per system
    ax = axes_g[0, 0]
    tier_names = [t for t, _ in GEO_TIERS]
    width = 0.8 / max(1, len(geo_summary))
    xs = np.arange(len(tier_names))
    for si, (_, srow) in enumerate(geo_summary.iterrows()):
        vals = [srow[f'Acc@{t}'] for t in tier_names]
        ax.bar(xs + si * width, vals, width,
               color=METHOD_COLOR.get(srow['key'], C_GRAY),
               label=srow['System'], edgecolor=C_WHITE, linewidth=0.4)
    ax.set_xticks(xs + width * (len(geo_summary) - 1) / 2)
    ax.set_xticklabels([t.replace(' (', '\n(') for t in tier_names],
                       fontsize=9)
    ax.set_ylabel('Coordinate accuracy')
    ax.set_ylim(0, 1.0)
    ax.set_title('A  Accuracy by precision tier', loc='left',
                 fontweight='bold')
    ax.legend(fontsize=8, ncol=1)
    clean_ax(ax)

    # Panel B: error CDF (log-x)
    ax2 = axes_g[0, 1]
    for sysname, g in geo_evals.items():
        e = g.loc[g['Grounded'], 'GeoErr_km'].clip(lower=1e-3)\
             .sort_values().values
        if not len(e):
            continue
        y = np.arange(1, len(e) + 1) / len(g)   # CDF over ALL queries —
        _auc_lbl = geo_summary.loc[
            geo_summary['key'] == sysname, 'AUC_logerr']
        _auc_txt = (' (AUC={:.3f})'.format(float(_auc_lbl.iloc[0]))
                    if len(_auc_lbl) else '')
        ax2.plot(e, y, lw=2,                    # ungrounded never converge
                 color=METHOD_COLOR.get(sysname, C_GRAY),
                 label=METHOD_LABEL.get(sysname, sysname) + _auc_txt)
    for _, tkm in GEO_TIERS:
        ax2.axvline(tkm, color=C_LGRAY, lw=1, ls=':')
    ax2.set_xscale('log')
    ax2.set_xlabel('Geodesic error (km, log scale)')
    ax2.set_ylabel('Cumulative fraction of queries')
    ax2.set_ylim(0, 1.0)
    ax2.set_title('B  Error CDF + AUC of log-error (lower = better)', loc='left',
                  fontweight='bold')
    ax2.legend(fontsize=8)
    clean_ax(ax2)

    # Panel C: per-region Acc@1km for the flagship system
    ax3 = axes_g[1, 0]
    flagship = 'georag_v5' if 'georag_v5' in geo_evals \
               else list(geo_evals)[-1]
    gv = geo_evals[flagship]
    reg_counts = gv['Region'].replace('', 'Other').value_counts()
    top_regs   = reg_counts.head(10).index.tolist()
    reg_acc    = [gv[gv['Region'].replace('', 'Other') == rg]
                  [f'Acc@{tier_names[1]}'].mean() for rg in top_regs]
    order      = np.argsort(reg_acc)
    bars3 = ax3.barh([top_regs[i] for i in order],
                     [reg_acc[i] for i in order],
                     color=C_LIME, edgecolor=C_WHITE)
    for bar, v in zip(bars3, [reg_acc[i] for i in order]):
        ax3.text(bar.get_width() + 0.01,
                 bar.get_y() + bar.get_height() / 2,
                 f'{v:.3f}', va='center', fontsize=9)
    ax3.set_xlabel('Acc@1 km (district level)')
    ax3.set_xlim(0, 1.05)
    ax3.set_title(f'C  Per-region coordinate accuracy — '
                  f'{METHOD_LABEL.get(flagship, flagship)}',
                  loc='left', fontweight='bold')
    clean_ax(ax3)

    # Panel D: error by difficulty regime + hallucination annotation
    ax4 = axes_g[1, 1]
    box_data, box_labels, box_colors = [], [], []
    for regime in REGIME_ORDER:
        e = gv[(gv['Difficulty'] == regime) & gv['Grounded']]\
            ['GeoErr_km'].clip(lower=1e-3).values
        if len(e):
            box_data.append(e)
            box_labels.append(regime.split(' (')[0])
            box_colors.append(REGIME_COLORS[regime])
    if box_data:
        bp = ax4.boxplot(box_data, patch_artist=True,
                         showfliers=False, widths=0.5)
        ax4.set_xticks(range(1, len(box_labels) + 1))
        ax4.set_xticklabels(box_labels)
        for patch, c in zip(bp['boxes'], box_colors):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        for med in bp['medians']:
            med.set_color(C_NAVY); med.set_linewidth(2)
    ax4.set_yscale('log')
    ax4.set_ylabel('Geodesic error (km, log scale)')
    ungr = (1 - gv['Grounded'].mean()) * 100
    plw  = gv['Plausible_Wrong'].mean() * 100
    ax4.set_title('D  Error by difficulty regime', loc='left',
                  fontweight='bold')
    ax4.text(0.02, 0.97,
             f'Ungrounded (hallucinated geotag): {ungr:.1f}%\n'
             f'Plausible-but-wrong (<1 km, wrong entity): {plw:.1f}%',
             transform=ax4.transAxes, va='top', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.35', fc=C_ICE, ec=C_STEEL))
    clean_ax(ax4)

    _savefig(fig_g, 'fig13_geocoding_accuracy_v5.png')
    print("Figure 13 (Geocoding accuracy) saved")
else:
    print("  Skipped — run Cells 16/18 first (no results in memory).")

print("Cell 35D OK")



#@@ CELL 35E @@ original lines 6122-6381
# =========================================================================
# CELL 35E — Reverse Geocoding Validation + GeoTag Export  (Figure 14)
# =========================================================================
# Two halves:
#
#   (1) REVERSE GEOCODING — given a coordinate, identify the entity.
#       · KB self-consistency : GT coordinate → nearest KB entity == GT?
#         (validates coordinate uniqueness/quality of the benchmark)
#       · Round-trip          : v5.0 predicted coordinate → reverse
#         geocode → does it recover (a) the predicted entity and
#         (b) the ground-truth entity? Forward∘reverse consistency.
#
#   (2) GEOTAG EXPORT — every test query rendered as a Google-Maps-style
#       geocoding record (Cell 13D engine): status, formatted_address,
#       geometry {location, location_type, viewport}, plus_code,
#       partial_match, ambiguous, disambiguation candidates.
#       → results_geotags.csv  +  geotags_sample.json (25 pretty records)
# =========================================================================

print("\n[CELL 35E] Reverse geocoding validation + geotag export …")

# ── Vectorised reverse geocoder over the KB ────────────────────────────────
_RG_IDS  = [k for k, (la, lo) in _KB_COORD_CACHE.items()
            if _valid_coord(la) and _valid_coord(lo)]
_RG_LAT  = np.radians(np.array([_KB_COORD_CACHE[k][0] for k in _RG_IDS]))
_RG_LON  = np.radians(np.array([_KB_COORD_CACHE[k][1] for k in _RG_IDS]))
_RG_SLAT = np.sin(_RG_LAT)
_RG_CLAT = np.cos(_RG_LAT)

def reverse_geocode(lat, lon, k: int = 5):
    """Return [(KB_ID, distance_km)] of the k nearest KB entities."""
    if not (_valid_coord(lat) and _valid_coord(lon)) or not len(_RG_IDS):
        return []
    p  = math.radians(float(lat))
    lm = math.radians(float(lon))
    a  = (np.sin((_RG_LAT - p) / 2) ** 2 +
          math.cos(p) * _RG_CLAT * np.sin((_RG_LON - lm) / 2) ** 2)
    d  = 2 * _EARTH_R_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    idx = np.argsort(d)[:k]
    return [(_RG_IDS[i], float(d[i])) for i in idx]

v5_res = all_results.get('georag_v5', pd.DataFrame())

if len(_RG_IDS) >= 2:

    # ── (1a) KB self-consistency: GT coord → nearest == GT? ───────────────
    rg_rows = []
    for i in range(len(df_test)):
        tq = df_test.iloc[i]
        gla, glo = tq.get('Lat_Dec'), tq.get('Lon_Dec')
        if not (_valid_coord(gla) and _valid_coord(glo)):
            continue
        gt_id = MON_TO_KBID.get(tq['Monument'])
        nn    = reverse_geocode(gla, glo, k=5)
        if not nn or gt_id is None:
            continue
        ids   = [j for j, _ in nn]
        rg_rows.append({
            'GT'         : tq['Monument'],
            'RG_Top1'    : KB_NAMES[ids[0]],
            'RG_Acc@1'   : float(ids[0] == gt_id),
            'RG_Acc@5'   : float(gt_id in ids),
            'NN_dist_km' : nn[0][1],
            'NN2_dist_km': nn[1][1] if len(nn) > 1 else float('nan'),
            'Region'     : tq.get('Region', ''),
        })
    rg = pd.DataFrame(rg_rows)
    rg_acc1 = rg['RG_Acc@1'].mean() if len(rg) else float('nan')
    rg_acc5 = rg['RG_Acc@5'].mean() if len(rg) else float('nan')
    sep_med = rg['NN2_dist_km'].median() if len(rg) else float('nan')
    print(f"  Reverse geocoding (GT coords) : "
          f"Acc@1={rg_acc1:.4f}  Acc@5={rg_acc5:.4f}  "
          f"(N={len(rg)}, median 2nd-NN separation={sep_med:.1f} km)")
    if len(rg):
        _savecsv(rg, 'results_reverse_geocoding.csv', index=False)

    # ── (1b) Round-trip consistency on v5.0 predictions ───────────────────
    rt_pred_match = rt_gt_match = rt_n = 0
    if len(v5_res):
        n = min(len(v5_res), len(df_test))
        for i in range(n):
            r     = v5_res.iloc[i]
            pred  = str(r.get('Pred', '') or '')
            kb_id = MON_TO_KBID.get(pred)
            pla, plo = _KB_COORD_CACHE.get(kb_id, (None, None)) \
                if kb_id is not None else (None, None)
            if not (_valid_coord(pla) and _valid_coord(plo)):
                pla, plo = r.get('Nom_Lat'), r.get('Nom_Lon')
            if not (_valid_coord(pla) and _valid_coord(plo)):
                continue
            nn = reverse_geocode(pla, plo, k=1)
            if not nn:
                continue
            rt_n += 1
            gt_id = MON_TO_KBID.get(str(r.get('GT', '')))
            if kb_id is not None and nn[0][0] == kb_id:
                rt_pred_match += 1
            if gt_id is not None and nn[0][0] == gt_id:
                rt_gt_match += 1
        if rt_n:
            print(f"  Round-trip (pred coord → entity): "
                  f"recovers prediction {rt_pred_match/rt_n:.4f} | "
                  f"recovers ground truth {rt_gt_match/rt_n:.4f} "
                  f"(N={rt_n})")

    # ── (2) Google-Maps-style geotag export ───────────────────────────────
    geotag_flat, geotag_full = [], []
    loctype_r1 = defaultdict(list)
    loctype_err = defaultdict(list)
    if len(v5_res):
        n = min(len(v5_res), len(df_test))
        for i in range(n):
            r   = v5_res.iloc[i]
            tq  = df_test.iloc[i]
            rec = geotag_record(r)
            geotag_full.append(rec)
            loc = rec['geometry']['location'] or {}
            gla, glo = tq.get('Lat_Dec'), tq.get('Lon_Dec')
            err = haversine_km(gla, glo,
                               loc.get('lat'), loc.get('lng'))
            lt  = rec['geometry']['location_type']
            loctype_r1[lt].append(float(r.get('R@1', 0.0)))
            if np.isfinite(err):
                loctype_err[lt].append(err)
            geotag_flat.append({
                'Query'            : tq['Query_Norm'][:120],
                'Language'         : tq['Query_Language'],
                'GT'               : r.get('GT', ''),
                'status'           : rec['status'],
                'formatted_address': rec['formatted_address'],
                'lat'              : loc.get('lat'),
                'lng'              : loc.get('lng'),
                'location_type'    : lt,
                'plus_code'        : rec['plus_code'],
                'partial_match'    : rec['partial_match'],
                'ambiguous'        : rec['ambiguous'],
                'confidence'       : rec['confidence'],
                'GeoErr_km'        : (round(err, 3)
                                      if np.isfinite(err) else None),
                'R@1'              : r.get('R@1', None),
                'n_candidates'     : len(rec['candidates']),
            })
        gt_df = pd.DataFrame(geotag_flat)
        _savecsv(gt_df, 'results_geotags.csv', index=False)

        sample_path = _out('geotags_sample.json')
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(geotag_full[:25], f, ensure_ascii=False, indent=2)
        auto_download(sample_path)

        lt_counts = gt_df['location_type'].value_counts()
        print("  GeoTag location_type distribution:")
        for lt, c in lt_counts.items():
            print(f"    {lt:<17}: {c:4d} ({c/len(gt_df)*100:.1f}%)")

        # ── Figure 14: GeoTag quality + reverse geocoding ─────────────────
        LT_ORDER  = ['ROOFTOP', 'GEOMETRIC_CENTER',
                     'APPROXIMATE', 'ZERO_RESULTS']
        LT_COLORS = {'ROOFTOP': C_LIME, 'GEOMETRIC_CENTER': C_STEEL,
                     'APPROXIMATE': C_AMBER, 'ZERO_RESULTS': C_RED}
        lts = [lt for lt in LT_ORDER if lt in lt_counts.index]

        fig_t, axes_t = plt.subplots(2, 2, figsize=(15, 11),
                                     constrained_layout=True)
        fig_t.suptitle(
            'GeoTag Layer — Google-Maps-Style Geocoding Quality\n'
            'location_type: ROOFTOP = Nominatim-verified KB coordinate · '
            'GEOMETRIC_CENTER = KB only · APPROXIMATE = external only',
            fontsize=13, fontweight='bold', color=C_NAVY)

        # Panel A: location_type distribution
        ax = axes_t[0, 0]
        vals = [int(lt_counts[lt]) for lt in lts]
        bars = ax.bar([lt.replace('_', '\n') for lt in lts], vals,
                      color=[LT_COLORS[lt] for lt in lts],
                      width=0.55, edgecolor=C_WHITE)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    f'{v}\n({v/len(gt_df)*100:.1f}%)',
                    ha='center', fontsize=9, fontweight='bold')
        ax.set_ylabel('Queries')
        ax.set_title('A  Geotag precision class distribution',
                     loc='left', fontweight='bold')
        clean_ax(ax)

        # Panel B: entity accuracy (R@1) by location_type
        ax2 = axes_t[0, 1]
        r1_vals = [np.mean(loctype_r1[lt]) if loctype_r1[lt] else 0.0
                   for lt in lts]
        bars2 = ax2.bar([lt.replace('_', '\n') for lt in lts], r1_vals,
                        color=[LT_COLORS[lt] for lt in lts],
                        width=0.55, edgecolor=C_WHITE)
        for bar, v in zip(bars2, r1_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.01, f'{v:.3f}',
                     ha='center', fontsize=10, fontweight='bold')
        ax2.set_ylabel('R@1')
        ax2.set_ylim(0, 1.05)
        ax2.set_title('B  Entity accuracy by precision class',
                      loc='left', fontweight='bold')
        clean_ax(ax2)

        # Panel C: reverse geocoding + round-trip accuracy
        ax3 = axes_t[1, 0]
        rc_labels = ['Reverse\nAcc@1\n(GT coords)',
                     'Reverse\nAcc@5\n(GT coords)']
        rc_vals   = [rg_acc1, rg_acc5]
        rc_cols   = [C_NAVY, C_STEEL]
        if rt_n:
            rc_labels += ['Round-trip\n(recovers\nprediction)',
                          'Round-trip\n(recovers\nground truth)']
            rc_vals   += [rt_pred_match / rt_n, rt_gt_match / rt_n]
            rc_cols   += [C_LIME, C_TEAL]
        bars3 = ax3.bar(rc_labels, rc_vals, color=rc_cols,
                        width=0.55, edgecolor=C_WHITE)
        for bar, v in zip(bars3, rc_vals):
            ax3.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.01, f'{v:.3f}',
                     ha='center', fontsize=10, fontweight='bold')
        ax3.set_ylabel('Accuracy')
        ax3.set_ylim(0, 1.08)
        ax3.set_title('C  Reverse geocoding validation',
                      loc='left', fontweight='bold')
        clean_ax(ax3)

        # Panel D: geodesic error by location_type
        ax4 = axes_t[1, 1]
        box_data = [np.clip(loctype_err[lt], 1e-3, None)
                    for lt in lts if loctype_err[lt]]
        box_lbls = [lt.replace('_', '\n')
                    for lt in lts if loctype_err[lt]]
        box_cols = [LT_COLORS[lt] for lt in lts if loctype_err[lt]]
        if box_data:
            bp = ax4.boxplot(box_data,
                             patch_artist=True, showfliers=False,
                             widths=0.5)
            ax4.set_xticks(range(1, len(box_lbls) + 1))
            ax4.set_xticklabels(box_lbls)
            for patch, c in zip(bp['boxes'], box_cols):
                patch.set_facecolor(c); patch.set_alpha(0.75)
            for med in bp['medians']:
                med.set_color(C_NAVY); med.set_linewidth(2)
            ax4.set_yscale('log')
        ax4.set_ylabel('Geodesic error to GT (km, log scale)')
        ax4.set_title('D  Coordinate error by precision class',
                      loc='left', fontweight='bold')
        clean_ax(ax4)

        _savefig(fig_t, 'fig14_geotag_quality_v5.png')
        print("Figure 14 (GeoTag quality + reverse geocoding) saved")
    else:
        print("  Geotag export skipped — run Cell 18 (georag_v5) first.")
else:
    print("  Skipped — KB coordinate cache too small "
          "(run Cells 3, 4, 13 first).")

print("Cell 35E OK")



#@@ CELL 35F @@ original lines 6382-6697
# =========================================================================
# CELL 35F — Dual-Source Coordinate Validation: Google + OSM  (Figure 15)
# =========================================================================
# OPTIONAL — runs only if a Google Maps API key is available; skips
# gracefully otherwise. Validates the KB (GeoQueryCA) coordinates of every
# UNIQUE monument against TWO independent geocoders:
#
#   · Google Geocoding API   (structured "Monument, City, Country" query)
#   · OSM Nominatim          (same structured query — stronger than the
#                             raw-entity queries used in Stage 3)
#
# and reports three-way agreement: KB↔Google, KB↔Nominatim, Google↔OSM.
#
# Paper claim this enables (aggregate numbers only):
#   "GeoQueryCA coordinates agree with two independent geocoding services
#    (Google, OSM) within 1 km for X% of entities (10 km: Y%)."
#
# ── Google Maps Platform ToS compliance ──────────────────────────────────
#   · Google-returned coordinates are held IN MEMORY for this session only
#     and are NEVER written to CSV / JSON / ZIP.
#   · Exported artefacts contain only DERIVED measurements (geodesic
#     distances, agreement flags) + Google's location_type label.
#   · KB and Nominatim (ODbL) coordinates may be exported freely.
#   · Do not hardcode the API key in this script; load it from Colab
#     Secrets ("GOOGLE_MAPS_API_KEY") or an environment variable.
#
# Cost: one request per unique monument (typically a few hundred) — well
# inside the Google Geocoding free monthly quota.
# =========================================================================

print("\n[CELL 35F] Dual-source coordinate validation …")

def _get_gmaps_key() -> str:
    """Colab Secrets → environment variable → globals(). Never hardcode."""
    try:                                   # Colab: key icon → add secret
        from google.colab import userdata
        k = userdata.get('GOOGLE_MAPS_API_KEY')
        if k: return k.strip()
    except Exception:
        pass
    k = os.environ.get('GOOGLE_MAPS_API_KEY', '')
    if k: return k.strip()
    k = globals().get('GOOGLE_MAPS_API_KEY', '')
    return str(k).strip() if k else ''

_GMAPS_KEY = _get_gmaps_key()

GOOGLE_VAL_CACHE: dict = {}     # session-only — never persisted (ToS)
NOM_VAL_CACHE:    dict = {}

def fetch_google_geocode(name, city, country, key) -> dict:
    """One structured Google Geocoding request. Session-cached."""
    q = ', '.join(p for p in [str(name), str(city), str(country)]
                  if str(p).strip())
    ck = q.lower()
    if ck in GOOGLE_VAL_CACHE:
        return GOOGLE_VAL_CACHE[ck]
    out = {'status': 'ERROR', 'lat': None, 'lon': None,
           'loc_type': '', 'partial': None}
    try:
        params = urllib.parse.urlencode({'address': q[:200], 'key': key})
        url = f'https://maps.googleapis.com/maps/api/geocode/json?{params}'
        with urllib.request.urlopen(
                urllib.request.Request(url), timeout=WIKI_TIMEOUT) as resp:
            data = json.loads(resp.read())
        out['status'] = data.get('status', 'ERROR')
        if out['status'] == 'OK' and data.get('results'):
            r0  = data['results'][0]
            loc = r0.get('geometry', {}).get('location', {})
            out.update(
                lat      = loc.get('lat'),
                lon      = loc.get('lng'),
                loc_type = r0.get('geometry', {}).get('location_type', ''),
                partial  = bool(r0.get('partial_match', False)),
            )
    except Exception:
        pass
    GOOGLE_VAL_CACHE[ck] = out
    return out

def fetch_nominatim_structured(name, city, country) -> dict:
    """Structured Nominatim query (1 req/s usage policy respected)."""
    q = ', '.join(p for p in [str(name), str(city), str(country)]
                  if str(p).strip())
    ck = q.lower()
    if ck in NOM_VAL_CACHE:
        return NOM_VAL_CACHE[ck]
    out = {'lat': None, 'lon': None}
    try:
        params = urllib.parse.urlencode(
            {'q': q[:200], 'format': 'json', 'limit': 1})
        url = f'https://nominatim.openstreetmap.org/search?{params}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0 (academic)'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data = json.loads(resp.read())
        if data:
            out['lat'] = float(data[0].get('lat'))
            out['lon'] = float(data[0].get('lon'))
    except Exception:
        pass
    NOM_VAL_CACHE[ck] = out
    time.sleep(1.0)                       # Nominatim usage policy
    return out

if not _GMAPS_KEY:
    print("  Skipped — no GOOGLE_MAPS_API_KEY found.")
    print("  Colab: key icon (Secrets) → name it GOOGLE_MAPS_API_KEY, "
          "enable notebook access, rerun this cell.")
else:
    _val_entities = df_kb[df_kb['KB_ID'].isin(
        [k for k, (la, lo) in _KB_COORD_CACHE.items()
         if _valid_coord(la) and _valid_coord(lo)])]
    print(f"  Validating {len(_val_entities)} unique KB entities "
          f"against Google + Nominatim …")

    val_rows, _abort = [], False
    g_sleep = max(0.05, min(0.2, 20.0 / max(1, len(_val_entities))))
    for r in tqdm(_val_entities.itertuples(), total=len(_val_entities),
                  desc='[coord-validation]', leave=False):
        kb_la, kb_lo = _KB_COORD_CACHE[int(r.KB_ID)]
        g = fetch_google_geocode(r.Monument, r.City, r.Country, _GMAPS_KEY)
        if g['status'] in ('REQUEST_DENIED', 'OVER_QUERY_LIMIT',
                           'OVER_DAILY_LIMIT'):
            print(f"\n  ABORTED — Google returned {g['status']} "
                  f"(check key / quota / billing). "
                  f"Partial results kept: {len(val_rows)}")
            _abort = True
            break
        time.sleep(g_sleep)
        n = fetch_nominatim_structured(r.Monument, r.City, r.Country)

        d_kg = haversine_km(kb_la, kb_lo, g['lat'], g['lon'])
        d_kn = haversine_km(kb_la, kb_lo, n['lat'], n['lon'])
        d_gn = haversine_km(g['lat'], g['lon'], n['lat'], n['lon'])

        # KB coordinate suspect: BOTH validators ≥1 km away from KB
        # while AGREEING with each other within 1 km → KB likely wrong.
        suspect = (np.isfinite(d_kg) and np.isfinite(d_kn) and
                   np.isfinite(d_gn) and
                   d_kg > 1.0 and d_kn > 1.0 and d_gn <= 1.0)

        val_rows.append({                      # NOTE: no Google lat/lon!
            'Monument'        : r.Monument,
            'City'            : r.City,
            'Country'         : r.Country,
            'KB_Lat'          : kb_la,
            'KB_Lon'          : kb_lo,
            'Nom_Lat'         : n['lat'],      # ODbL — exportable
            'Nom_Lon'         : n['lon'],
            'Dist_KB_Google_km'   : (round(d_kg, 3)
                                     if np.isfinite(d_kg) else None),
            'Dist_KB_Nominatim_km': (round(d_kn, 3)
                                     if np.isfinite(d_kn) else None),
            'Dist_Google_OSM_km'  : (round(d_gn, 3)
                                     if np.isfinite(d_gn) else None),
            'Google_LocType'  : g['loc_type'],
            'Google_Partial'  : g['partial'],
            'KB_Suspect'      : suspect,
        })

    val = pd.DataFrame(val_rows)
    if len(val):
        # ── Three-way tier agreement ──────────────────────────────────────
        pairs = [('KB ↔ Google',    'Dist_KB_Google_km'),
                 ('KB ↔ Nominatim', 'Dist_KB_Nominatim_km'),
                 ('Google ↔ OSM',   'Dist_Google_OSM_km')]
        agree = {}
        print(f"\n  Three-way coordinate agreement "
              f"(N={len(val)} entities):")
        for label, col in pairs:
            d = pd.to_numeric(val[col], errors='coerce')
            cov = d.notna().mean()
            agree[label] = {t: (d <= tkm).mean()
                            for t, tkm in GEO_TIERS}
            tier_str = '  '.join(
                f"≤{tkm:g}km:{agree[label][t]:.3f}"
                for t, tkm in GEO_TIERS)
            print(f"    {label:<16} coverage={cov:.3f}  {tier_str}")

        n_suspect = int(val['KB_Suspect'].sum())
        print(f"\n  KB-suspect entities (both validators agree KB is "
              f">1 km off): {n_suspect}/{len(val)} "
              f"({n_suspect/len(val)*100:.1f}%)")
        if n_suspect:
            worst = val[val['KB_Suspect']].nlargest(
                10, 'Dist_KB_Google_km')
            for w in worst.itertuples():
                print(f"    ⚠ {w.Monument[:45]:<45} "
                      f"KB↔G={w.Dist_KB_Google_km:.1f} km  "
                      f"KB↔N={w.Dist_KB_Nominatim_km:.1f} km")
            print("    → review these rows in GEOQUERYCA before "
                  "the final dataset release.")

        # Google's own precision labels for our entity type
        glt = val['Google_LocType'].replace('', 'N/A').value_counts()

        _savecsv(val, 'results_coord_validation.csv', index=False)

        # Paper-ready sentence
        a1g  = agree['KB ↔ Google'][GEO_TIERS[1][0]]
        a1n  = agree['KB ↔ Nominatim'][GEO_TIERS[1][0]]
        a10g = agree['KB ↔ Google'][GEO_TIERS[2][0]]
        a10n = agree['KB ↔ Nominatim'][GEO_TIERS[2][0]]
        print(f"\n  PAPER CLAIM → \"GeoQueryCA coordinates agree with two "
              f"independent geocoding services within 1 km for "
              f"{a1g*100:.1f}% (Google) and {a1n*100:.1f}% (OSM) of "
              f"entities ({a10g*100:.1f}% / {a10n*100:.1f}% within "
              f"10 km).\"")

        # ── Figure 15: dual-source validation ─────────────────────────────
        fig_v, axes_v = plt.subplots(2, 2, figsize=(15, 11),
                                     constrained_layout=True)
        fig_v.suptitle(
            'KB Coordinate Validation — Two Independent Geocoders\n'
            'Google Geocoding API + OSM Nominatim (structured queries, '
            'unique entities)',
            fontsize=13, fontweight='bold', color=C_NAVY)

        # Panel A: tier agreement grouped bars
        ax = axes_v[0, 0]
        tier_names = [t for t, _ in GEO_TIERS]
        xs, width = np.arange(len(tier_names)), 0.26
        pair_cols = [C_BLUE, C_TEAL, C_GRAY]
        for pi, (label, _) in enumerate(pairs):
            vals = [agree[label][t] for t in tier_names]
            ax.bar(xs + pi * width, vals, width, label=label,
                   color=pair_cols[pi], edgecolor=C_WHITE, linewidth=0.4)
        ax.set_xticks(xs + width)
        ax.set_xticklabels([t.replace(' (', '\n(') for t in tier_names],
                           fontsize=9)
        ax.set_ylabel('Agreement rate')
        ax.set_ylim(0, 1.05)
        ax.set_title('A  Agreement by precision tier', loc='left',
                     fontweight='bold')
        ax.legend(fontsize=8)
        clean_ax(ax)

        # Panel B: CDF of KB↔validator distances
        ax2 = axes_v[0, 1]
        for (label, col), c in zip(pairs[:2], pair_cols[:2]):
            d = pd.to_numeric(val[col], errors='coerce')\
                  .dropna().clip(lower=1e-3).sort_values().values
            if len(d):
                ax2.plot(d, np.arange(1, len(d) + 1) / len(val),
                         lw=2, color=c, label=label)
        for _, tkm in GEO_TIERS:
            ax2.axvline(tkm, color=C_LGRAY, lw=1, ls=':')
        ax2.set_xscale('log')
        ax2.set_xlabel('Distance to validator (km, log scale)')
        ax2.set_ylabel('Cumulative fraction of entities')
        ax2.set_ylim(0, 1.0)
        ax2.set_title('B  KB→validator distance CDF', loc='left',
                      fontweight='bold')
        ax2.legend(fontsize=8)
        clean_ax(ax2)

        # Panel C: Google location_type distribution for KB entities
        ax3 = axes_v[1, 0]
        glt_cols = {'ROOFTOP': C_LIME, 'GEOMETRIC_CENTER': C_STEEL,
                    'RANGE_INTERPOLATED': C_SKY, 'APPROXIMATE': C_AMBER,
                    'N/A': C_RED}
        bars3 = ax3.bar([k.replace('_', '\n') for k in glt.index],
                        glt.values,
                        color=[glt_cols.get(k, C_GRAY)
                               for k in glt.index],
                        width=0.55, edgecolor=C_WHITE)
        for bar, v in zip(bars3, glt.values):
            ax3.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(glt.values) * 0.01,
                     f'{int(v)}\n({v/len(val)*100:.1f}%)',
                     ha='center', fontsize=9, fontweight='bold')
        ax3.set_ylabel('Entities')
        ax3.set_title("C  Google's precision label for KB entities",
                      loc='left', fontweight='bold')
        clean_ax(ax3)

        # Panel D: largest KB↔validator disagreements (QA shortlist)
        ax4 = axes_v[1, 1]
        dq = val.assign(_d=pd.to_numeric(val['Dist_KB_Google_km'],
                                         errors='coerce'))\
                .dropna(subset=['_d']).nlargest(12, '_d')
        if len(dq):
            names = [m[:32] for m in dq['Monument'][::-1]]
            dists = dq['_d'][::-1].values
            cols  = [C_RED if s else C_AMBER
                     for s in dq['KB_Suspect'][::-1]]
            bars4 = ax4.barh(names, np.clip(dists, 1e-2, None),
                             color=cols, edgecolor=C_WHITE)
            ax4.set_xscale('log')
            for bar, v in zip(bars4, dists):
                ax4.text(bar.get_width() * 1.08,
                         bar.get_y() + bar.get_height() / 2,
                         f'{v:.1f}', va='center', fontsize=8)
            import matplotlib.patches as _mp
            ax4.legend(handles=[
                _mp.Patch(color=C_RED,
                          label='KB suspect (both validators agree)'),
                _mp.Patch(color=C_AMBER, label='Single-source mismatch'),
            ], fontsize=8, loc='lower right')
        ax4.set_xlabel('KB ↔ Google distance (km, log scale)')
        ax4.set_title('D  Largest disagreements (dataset QA list)',
                      loc='left', fontweight='bold')
        clean_ax(ax4)

        _savefig(fig_v, 'fig15_coord_validation_v5.png')
        print("Figure 15 (Dual-source coordinate validation) saved")
        if _abort:
            print("  NOTE: run was aborted early — figures/CSVs cover "
                  "only the validated subset.")
    else:
        print("  No validation rows produced — check key and network.")

print("Cell 35F OK")


