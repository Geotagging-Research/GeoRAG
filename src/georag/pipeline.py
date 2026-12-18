"""Experiments: result checkpointing, baselines, gazetteer and zero-shot LLM, GeoRAG v4.0 baseline, GeoRAG v5.0 and ablations, disambiguation error analysis, KB-field ablation, latency, RAG_TOP_K sensitivity.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 15R @@ original lines 2650-2754
# =========================================================================
# CELL 15R — Drive-Backed Result Checkpointing  (crash resilience)
# =========================================================================
# PROBLEM this solves: _savecsv writes to the LOCAL /content output dir,
# which is wiped when a Colab session crashes. Every crash therefore lost
# ALL evaluation results from Cells 16–18 (hours of LLM compute), forcing
# a full rerun — which then crashed again at the same point.
#
# This cell mirrors every evaluation result to Drive as soon as it
# finishes, and on rerun RESTORES it instead of recomputing. A crash in
# the middle of Cell 18 now costs only the mode that was in flight.
#
# To force a fresh recompute of one mode, delete its CSV from
#   Drive/GeoRAG_v5_checkpoints/results/
# =========================================================================

import os as _os

def _verified_ckpt_dir():
    """Return a checkpoint dir that is PROVEN writable & persistent.
    On Colab this MUST be on mounted Drive; we verify by writing and
    reading back a probe file. If the probe fails we raise — we never
    silently fall back to local disk (which is wiped on restart and was
    the cause of lost results)."""
    env = _os.environ.get('GEORAG_HOME', '').strip()
    on_colab = _os.path.isdir('/content') and not env
    if env:
        # Explicit local persistent home (lab machine / workstation)
        ckdir = _os.path.join(env, 'checkpoints', 'results')
    elif on_colab:
        if not _os.path.ismount('/content/drive') and \
           not _os.path.isdir('/content/drive/MyDrive'):
            from google.colab import drive as _gdrive
            _gdrive.mount('/content/drive')
        if not _os.path.isdir('/content/drive/MyDrive'):
            raise RuntimeError(
                "Google Drive is not mounted. Run "
                "`from google.colab import drive; "
                "drive.mount('/content/drive')` and rerun this cell.")
        ckdir = '/content/drive/MyDrive/GeoRAG_v5_checkpoints/results'
    else:
        ckdir = _os.path.expanduser('~/georag/checkpoints/results')
    _os.makedirs(ckdir, exist_ok=True)
    # PROVE it persists: write probe, read back, confirm location
    probe = _os.path.join(ckdir, '_writeprobe.txt')
    with open(probe, 'w') as _pf:
        _pf.write('persist-check')
    with open(probe) as _pf:
        assert _pf.read() == 'persist-check'
    if on_colab and not ckdir.startswith('/content/drive/'):
        raise RuntimeError(
            f"Checkpoint dir resolved to non-Drive path {ckdir} — refusing "
            f"(would be lost on restart).")
    return ckdir

try:
    _RESULTS_CKPT_DIR = _verified_ckpt_dir()
    print(f"  ✓ Result checkpointing VERIFIED writable on persistent "
          f"storage:\n    {_RESULTS_CKPT_DIR}")
except Exception as _e:
    print("!" * 70)
    print(f"  CHECKPOINTING DISABLED — {_e}")
    print("  Results will NOT persist across a restart. Mount Drive and "
          "rerun this cell BEFORE running Cells 16-18.")
    print("!" * 70)
    _RESULTS_CKPT_DIR = None

_BOOL_RESULT_COLS = ['Coord_Verified', 'Coord_Substituted',
                     'Disambig_Triggered', 'Disambig_Changed', 'Ext_Hit']

def _load_results_csv(path) -> pd.DataFrame:
    """Reload a results CSV with dtype repair (lists + booleans survive)."""
    d = pd.read_csv(path)
    if 'Top10_IDs' in d.columns:
        d['Top10_IDs'] = d['Top10_IDs'].apply(
            lambda s: [int(t) for t in re.findall(r'\d+', str(s))])
    for c in _BOOL_RESULT_COLS:
        if c in d.columns:
            d[c] = d[c].map(lambda v: True if str(v) == 'True'
                            else (False if str(v) == 'False' else None))
    return d

def _run_or_restore(name, fn, *a, **kw) -> pd.DataFrame:
    """Run an evaluation, mirroring its result to Drive; restore if it
    already exists there (crash-resume)."""
    ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
            if _RESULTS_CKPT_DIR else None)
    if ckpt and _os.path.exists(ckpt):
        d = _load_results_csv(ckpt)
        print(f"  ↻ [{name}] restored from Drive checkpoint "
              f"({len(d)} rows) — recompute skipped "
              f"(delete the CSV in {_RESULTS_CKPT_DIR} to force rerun)")
        return d
    d = fn(*a, **kw)
    if ckpt is not None:
        try:
            d.to_csv(ckpt, index=False)
            print(f"  ✓ [{name}] checkpointed to Drive")
        except Exception as _e:
            print(f"  ⚠ [{name}] Drive checkpoint failed: {_e}")
    return d

print(f"Cell 15R OK — result checkpoints: {_RESULTS_CKPT_DIR}")



#@@ CELL 16 @@ original lines 2755-2945
# =========================================================================
# CELL 16 — Non-RAG Baselines (all modes; identical logic to v4.0)
# =========================================================================

# ── Guard: re-bootstrap Cell 0 utilities if kernel was restarted ─────────
if '_savecsv' not in dir():
    import os, pathlib, zipfile as _zf, mimetypes, base64
    OUTPUT_DIR = pathlib.Path('GeoRAG_v5_outputs')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    def _detect_env():
        try: import google.colab; return 'colab'
        except ImportError: pass
        try:
            from IPython import get_ipython
            if get_ipython() is not None: return 'jupyter'
        except ImportError: pass
        return 'script'
    _ENV = _detect_env()
    def _out(name): return str(OUTPUT_DIR / name)
    def auto_download(path, silent=False):
        p = pathlib.Path(path)
        if not p.exists(): print(f"  [missing] {p}"); return
        kb = p.stat().st_size / 1024
        if _ENV == 'colab':
            from google.colab import files as _cf; _cf.download(str(p))
            if not silent: print(f"  ⬇  {p.name}  ({kb:.0f} KB)")
        elif _ENV == 'jupyter':
            from IPython.display import display as _d, HTML
            mime = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
            b64  = base64.b64encode(p.read_bytes()).decode()
            _d(HTML(f'<a download="{p.name}" href="data:{mime};base64,{b64}" '
                    f'style="font-weight:bold;color:#1C3F6E">'
                    f'⬇ {p.name} ({kb:.0f} KB)</a>'))
        else:
            if not silent: print(f"  ✓  {p.resolve()}")
    def _savecsv(df, name, **kw):
        p = _out(name); df.to_csv(p, **kw); auto_download(p)
    def _savefig(fig, name, dpi=300):
        import matplotlib.pyplot as plt
        p = _out(name)
        fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.show(); auto_download(p)
    print(f"[Cell 16] Cell 0 utilities re-bootstrapped (runtime: {_ENV.upper()})")

# ── Self-bootstrap: resume helpers (in case Cell 15R was skipped) ─────────
if '_run_or_restore' not in globals():
    import os as _os
    _RESULTS_CKPT_DIR = None
    try:
        if '_verified_ckpt_dir' in globals():
            _RESULTS_CKPT_DIR = _verified_ckpt_dir()
        else:
            # Inline persistent-storage check (Cell 15R not yet run)
            if _os.path.isdir('/content'):
                if not _os.path.isdir('/content/drive/MyDrive'):
                    from google.colab import drive as _gdrive
                    _gdrive.mount('/content/drive')
                if not _os.path.isdir('/content/drive/MyDrive'):
                    raise RuntimeError('Drive not mounted')
                _RESULTS_CKPT_DIR = ('/content/drive/MyDrive/'
                                     'GeoRAG_v5_checkpoints/results')
            else:
                _RESULTS_CKPT_DIR = str(OUTPUT_DIR / 'results_ckpt')
            _os.makedirs(_RESULTS_CKPT_DIR, exist_ok=True)
            _pb = _os.path.join(_RESULTS_CKPT_DIR, '_writeprobe.txt')
            open(_pb, 'w').write('ok'); assert open(_pb).read() == 'ok'
    except Exception as _e:
        print(f"  ⚠ checkpointing disabled (not persistent): {_e}")
        _RESULTS_CKPT_DIR = None
    _BOOL_RESULT_COLS = ['Coord_Verified', 'Coord_Substituted',
                         'Disambig_Triggered', 'Disambig_Changed',
                         'Ext_Hit']
    def _load_results_csv(path):
        d = pd.read_csv(path)
        if 'Top10_IDs' in d.columns:
            d['Top10_IDs'] = d['Top10_IDs'].apply(
                lambda s: [int(t) for t in re.findall(r'\d+', str(s))])
        for c in _BOOL_RESULT_COLS:
            if c in d.columns:
                d[c] = d[c].map(
                    lambda v: True if str(v) == 'True'
                    else (False if str(v) == 'False' else None))
        return d
    def _run_or_restore(name, fn, *a, **kw):
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):
            d = _load_results_csv(ckpt)
            print(f"  ↻ [{name}] restored from Drive checkpoint "
                  f"({len(d)} rows) — recompute skipped")
            return d
        d = fn(*a, **kw)
        if ckpt is not None:
            try:
                d.to_csv(ckpt, index=False)
                print(f"  ✓ [{name}] checkpointed to Drive")
            except Exception as _e:
                print(f"  ⚠ [{name}] Drive checkpoint failed: {_e}")
        return d
    print("  (resume helpers bootstrapped inline — Cell 15R was skipped)")
if 'all_results' not in globals():
    all_results = {}


def evaluate_retrieval(mode: str) -> pd.DataFrame:
    """Run all non-RAG retrieval baselines."""
    records = []
    for qi, row in tqdm(df_test.iterrows(), total=len(df_test),
                        desc=f'[{mode}]', leave=False):
        query  = row['Query_Norm']
        gt     = row['Monument']
        hard   = (row['Difficulty'] == 'Hard (Zero Overlap)')

        if mode == 'tfidf':
            qv     = tfidf_vec.transform([query])
            sims   = cos_sim(qv, tfidf_mat)[0]
            ranked = list(np.argsort(sims)[::-1][:TOP_K])

        elif mode == 'bm25':
            sc     = np.array(bm25.get_scores(query.lower().split()))
            ranked = list(np.argsort(sc)[::-1][:TOP_K])

        elif mode == 'bge_sparse':
            qw     = q_sparse[qi]
            sc     = np.array([sparse_score(qw, kb_sparse[j])
                               for j in range(len(KB_NAMES))])
            ranked = list(np.argsort(sc)[::-1][:TOP_K])

        elif mode == 'bge_dense':
            _, I   = index_bge.search(q_dense_bge[[qi]], TOP_K)
            ranked = [int(j) for j in I[0]]

        elif mode == 'bge_colbert':
            _, I50 = index_bge.search(q_dense_bge[[qi]], 50)
            ranked = colbert_maxsim(q_colbert_bge[qi], kb_colbert_bge,
                                    [int(j) for j in I50[0]])

        elif mode == 'labse':
            _, I   = index_labse.search(q_labse[[qi]], TOP_K)
            ranked = [int(j) for j in I[0]]

        elif mode == 'me5_large':
            _, I   = index_me5.search(q_me5[[qi]], TOP_K)
            ranked = [int(j) for j in I[0]]

        elif mode == 'translate_ret':
            lang = row['Query_Language']
            if lang not in HIGH_RES:
                prefix = f'[{lang} geographic query] '
                pqv    = encode_me5([prefix + query], prefix='')
                _, I   = index_me5.search(pqv, TOP_K)
            else:
                _, I   = index_me5.search(q_me5[[qi]], TOP_K)
            ranked = [int(j) for j in I[0]]

        elif mode == 'georag_ce':
            pool   = hybrid_retrieve_v4(qi, query, hard)[:TOP_K * 2]
            ranked = mce_rerank(query, pool, KB_TEXTS)

        else:
            ranked = []

        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': MON_TO_KBID[gt],
            'Pred': KB_NAMES[ranked[0]] if ranked else '',
            'Top10_IDs': ranked[:10],
            'Language': row['Query_Language'], 'Region': row['Region'],
            'Category': row['Category'], 'Tier': row['Tier'],
            'Difficulty': row['Difficulty'], **met,
        })
    return pd.DataFrame(records)

BASELINE_MODES = [
    'tfidf', 'bm25', 'bge_sparse', 'bge_dense',
    'bge_colbert', 'labse', 'me5_large',
    'translate_ret', 'georag_ce',
]
all_results = {}
for mode in BASELINE_MODES:
    print(f"\n── [{mode}] ──")
    all_results[mode] = _run_or_restore(mode, evaluate_retrieval, mode)
    r = all_results[mode]
    m, lo, hi = bootstrap_ci(r['R@1'].values)
    print(f"  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]  "
          f"nDCG={r['nDCG@10'].mean():.4f}")
    _savecsv(r, f'results_{mode}.csv', index=False)

print("\nAll baselines done. Cell 16 OK")



#@@ CELL 16B @@ original lines 2946-3125
# =========================================================================
# CELL 16B — External Baselines: Gazetteer + Frontier LLM  (reviewer-facing)
# =========================================================================
# Two baselines that SIGSPATIAL/CIKM/ECIR reviewers expect, and that
# position GeoQueryCA against the toponym-resolution literature:
#
#   (1) GAZETTEER (GeoNames) — the backbone of classic toponym resolution
#       (RACCOON, GeoNorm, Hu et al.). It searches GeoNames with the query
#       text. On GeoQueryCA's NAME-FREE descriptive queries it should fail
#       badly — and that failure is the POINT: it empirically proves the
#       task is description-based grounding, not toponym lookup. This is
#       the single most useful baseline for distinguishing your task from
#       prior work.
#
#   (2) FRONTIER-LLM ZERO-SHOT — a strong instruction model answers
#       "which monument is described?" directly from the query, no
#       retrieval. Inoculates against "you only beat embedding models."
#       Uses the SAME LLM already loaded (Llama-3 / Mistral) for a fair,
#       free comparison; if an external API key is set (OPENAI_API_KEY /
#       GOOGLE_API_KEY), it can use a true frontier model instead.
#
# Both produce the SAME record schema as Cell 16 so they slot into
# all_results, the significance tests (18S), and every figure.
# Post-hoc and checkpointed; no effect on the v5 pipeline.
# =========================================================================

print("\n[CELL 16B] External baselines (gazetteer + frontier LLM) …")

import urllib.request as _ur, urllib.parse as _up, json as _json, time as _time

# ── (1) GeoNames gazetteer baseline ───────────────────────────────────────
# Free GeoNames API needs a username (geonames.org → register → enable web
# services). Falls back to OSM Nominatim if no GeoNames username is set, so
# the baseline always runs.
_GEONAMES_USER = (os.environ.get('GEONAMES_USERNAME', '').strip()
                  or globals().get('GEONAMES_USERNAME', '').strip())

_GAZ_CACHE = {}

def _gazetteer_lookup(query_text, region_hint=''):
    """Return a ranked list of KB_IDs by matching the gazetteer's top hit
    name back to the KB. Empty list if no hit (the expected common case
    for name-free queries)."""
    q = (query_text or '').strip()
    if not q:
        return []
    ck = q.lower()[:120]
    if ck in _GAZ_CACHE:
        return _GAZ_CACHE[ck]
    hit_name = ''
    try:
        if _GEONAMES_USER:
            params = _up.urlencode({'q': q[:200], 'maxRows': 1,
                                    'username': _GEONAMES_USER})
            url = f'http://api.geonames.org/searchJSON?{params}'
            with _ur.urlopen(_ur.Request(url), timeout=WIKI_TIMEOUT) as r:
                data = _json.loads(r.read())
            geos = data.get('geonames', [])
            hit_name = geos[0].get('name', '') if geos else ''
        else:
            params = _up.urlencode({'q': q[:200], 'format': 'json',
                                    'limit': 1})
            url = f'https://nominatim.openstreetmap.org/search?{params}'
            req = _ur.Request(url, headers={
                'User-Agent': 'GeoRAG-Research/5.0 (academic)'})
            with _ur.urlopen(req, timeout=WIKI_TIMEOUT) as r:
                data = _json.loads(r.read())
            hit_name = (data[0].get('display_name', '').split(',')[0]
                        if data else '')
    except Exception:
        hit_name = ''
    # Match the gazetteer's returned name back to a KB entity (fuzzy)
    ranked = []
    if hit_name:
        try:
            pid, score = match_to_kb_scored(hit_name, list(range(len(KB_NAMES))),
                                            KB_NAMES)
            if pid is not None and score >= 70:
                ranked = [pid]
        except Exception:
            ranked = []
    _GAZ_CACHE[ck] = ranked
    return ranked

def evaluate_gazetteer() -> pd.DataFrame:
    records = []
    for _, row in tqdm(df_test.iterrows(), total=len(df_test),
                       desc='[gazetteer]', leave=False):
        gt = row['Monument']
        ranked = _gazetteer_lookup(row['Query_Norm'],
                                   str(row.get('Country', '')))
        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': MON_TO_KBID[gt],
            'Pred': KB_NAMES[ranked[0]] if ranked else '',
            'Top10_IDs': ranked[:10],
            'Language': row['Query_Language'], 'Region': row['Region'],
            'Category': row['Category'], 'Tier': row['Tier'],
            'Difficulty': row['Difficulty'], **met,
        })
        if not _GEONAMES_USER:
            _time.sleep(1.0)        # Nominatim policy when used as fallback
    return pd.DataFrame(records)

all_results['gazetteer'] = _run_or_restore('gazetteer', evaluate_gazetteer)
_gz = all_results['gazetteer']
_m, _lo, _hi = bootstrap_ci(_gz['R@1'].values)
print(f"  Gazetteer ({'GeoNames' if _GEONAMES_USER else 'Nominatim'}): "
      f"R@1={_m:.4f} [{_lo:.4f}–{_hi:.4f}]  "
      f"(hit rate {(_gz['Pred'] != '').mean()*100:.1f}%)")
print(f"  → Expected LOW: name-free queries defeat gazetteer lookup, "
      f"which is the empirical evidence the task differs from toponym "
      f"resolution.")
_savecsv(_gz, 'results_gazetteer.csv', index=False)

# ── (2) Frontier-LLM zero-shot baseline ────────────────────────────────────
_ZS_PROMPT = (
    "You are an expert in world monuments and landmarks. Read the "
    "description below and name the single specific monument or landmark "
    "it refers to. Reply with ONLY the proper name, nothing else.\n\n"
    "Description: {q}\n\nMonument name:")

def _zeroshot_answer(query_text):
    """Zero-shot name from the already-loaded LLM (no retrieval)."""
    try:
        raw = generate_answer(_ZS_PROMPT.format(q=query_text[:600]))
        return clean_llm_output(raw)
    except Exception:
        return ''

def evaluate_llm_zeroshot() -> pd.DataFrame:
    records = []
    for _, row in tqdm(df_test.iterrows(), total=len(df_test),
                       desc='[llm_zeroshot]', leave=False):
        gt  = row['Monument']
        ans = _zeroshot_answer(row['Query_Norm'])
        # Resolve the free-text answer to a KB entity (same resolver the
        # pipeline uses), so the comparison is apples-to-apples.
        ranked = []
        if ans:
            try:
                pid, score = match_to_kb_scored(
                    ans, list(range(len(KB_NAMES))), KB_NAMES)
                if pid is not None and score >= 60:
                    ranked = [pid]
            except Exception:
                ranked = []
        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': MON_TO_KBID[gt],
            'Pred': KB_NAMES[ranked[0]] if ranked else (ans or ''),
            'Top10_IDs': ranked[:10],
            'Language': row['Query_Language'], 'Region': row['Region'],
            'Category': row['Category'], 'Tier': row['Tier'],
            'Difficulty': row['Difficulty'], **met,
        })
    return pd.DataFrame(records)

all_results['llm_zeroshot'] = _run_or_restore(
    'llm_zeroshot', evaluate_llm_zeroshot)
_zs = all_results['llm_zeroshot']
_m, _lo, _hi = bootstrap_ci(_zs['R@1'].values)
print(f"  LLM zero-shot (no retrieval): "
      f"R@1={_m:.4f} [{_lo:.4f}–{_hi:.4f}]")
print(f"  → If GeoRAG v5.0 >> this, retrieval grounding is shown "
      f"necessary, not just the LLM's parametric knowledge.")
_savecsv(_zs, 'results_llm_zeroshot.csv', index=False)

# Register labels/colors so figures + significance tests pick them up
for _k, _lab, _col in [('gazetteer', 'Gazetteer (GeoNames)', '#9CA3AF'),
                       ('llm_zeroshot', 'LLM zero-shot', '#B45309')]:
    if 'METHOD_LABEL' in globals():
        METHOD_LABEL.setdefault(_k, _lab)
    if 'METHOD_COLOR' in globals():
        METHOD_COLOR.setdefault(_k, _col)

print("Cell 16B OK")




#@@ CELL 17 @@ original lines 3126-3334
# =========================================================================
# CELL 17 — GeoRAG v4.0 RAG Variants (carry-over; logic unchanged)
# =========================================================================

# ── Guard: re-bootstrap Cell 0 utilities if kernel was restarted ─────────
if '_savecsv' not in dir():
    import os, pathlib, zipfile as _zf, mimetypes, base64
    OUTPUT_DIR = pathlib.Path('GeoRAG_v5_outputs')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    def _detect_env():
        try: import google.colab; return 'colab'
        except ImportError: pass
        try:
            from IPython import get_ipython
            if get_ipython() is not None: return 'jupyter'
        except ImportError: pass
        return 'script'
    _ENV = _detect_env()
    def _out(name): return str(OUTPUT_DIR / name)
    def auto_download(path, silent=False):
        p = pathlib.Path(path)
        if not p.exists(): print(f"  [missing] {p}"); return
        kb = p.stat().st_size / 1024
        if _ENV == 'colab':
            from google.colab import files as _cf; _cf.download(str(p))
            if not silent: print(f"  ⬇  {p.name}  ({kb:.0f} KB)")
        elif _ENV == 'jupyter':
            from IPython.display import display as _d, HTML
            mime = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
            b64  = base64.b64encode(p.read_bytes()).decode()
            _d(HTML(f'<a download="{p.name}" href="data:{mime};base64,{b64}" '
                    f'style="font-weight:bold;color:#1C3F6E">'
                    f'⬇ {p.name} ({kb:.0f} KB)</a>'))
        else:
            if not silent: print(f"  ✓  {p.resolve()}")
    def _savecsv(df, name, **kw):
        p = _out(name); df.to_csv(p, **kw); auto_download(p)
    def _savefig(fig, name, dpi=300):
        import matplotlib.pyplot as plt
        p = _out(name)
        fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.show(); auto_download(p)
    print(f"[Cell 17] Cell 0 utilities re-bootstrapped (runtime: {_ENV.upper()})")

# ── Self-bootstrap: resume helpers (in case Cell 15R was skipped) ─────────
if '_run_or_restore' not in globals():
    import os as _os
    _RESULTS_CKPT_DIR = None
    try:
        if '_verified_ckpt_dir' in globals():
            _RESULTS_CKPT_DIR = _verified_ckpt_dir()
        else:
            # Inline persistent-storage check (Cell 15R not yet run)
            if _os.path.isdir('/content'):
                if not _os.path.isdir('/content/drive/MyDrive'):
                    from google.colab import drive as _gdrive
                    _gdrive.mount('/content/drive')
                if not _os.path.isdir('/content/drive/MyDrive'):
                    raise RuntimeError('Drive not mounted')
                _RESULTS_CKPT_DIR = ('/content/drive/MyDrive/'
                                     'GeoRAG_v5_checkpoints/results')
            else:
                _RESULTS_CKPT_DIR = str(OUTPUT_DIR / 'results_ckpt')
            _os.makedirs(_RESULTS_CKPT_DIR, exist_ok=True)
            _pb = _os.path.join(_RESULTS_CKPT_DIR, '_writeprobe.txt')
            open(_pb, 'w').write('ok'); assert open(_pb).read() == 'ok'
    except Exception as _e:
        print(f"  ⚠ checkpointing disabled (not persistent): {_e}")
        _RESULTS_CKPT_DIR = None
    _BOOL_RESULT_COLS = ['Coord_Verified', 'Coord_Substituted',
                         'Disambig_Triggered', 'Disambig_Changed',
                         'Ext_Hit']
    def _load_results_csv(path):
        d = pd.read_csv(path)
        if 'Top10_IDs' in d.columns:
            d['Top10_IDs'] = d['Top10_IDs'].apply(
                lambda s: [int(t) for t in re.findall(r'\d+', str(s))])
        for c in _BOOL_RESULT_COLS:
            if c in d.columns:
                d[c] = d[c].map(
                    lambda v: True if str(v) == 'True'
                    else (False if str(v) == 'False' else None))
        return d
    def _run_or_restore(name, fn, *a, **kw):
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):
            d = _load_results_csv(ckpt)
            print(f"  ↻ [{name}] restored from Drive checkpoint "
                  f"({len(d)} rows) — recompute skipped")
            return d
        d = fn(*a, **kw)
        if ckpt is not None:
            try:
                d.to_csv(ckpt, index=False)
                print(f"  ✓ [{name}] checkpointed to Drive")
            except Exception as _e:
                print(f"  ⚠ [{name}] Drive checkpoint failed: {_e}")
        return d
    print("  (resume helpers bootstrapped inline — Cell 15R was skipped)")
if 'all_results' not in globals():
    all_results = {}


def evaluate_georag_v4(mode: str = 'georag_v4',
                        use_wiki: bool = True,
                        use_ce_rerank: bool = True,
                        wiki_sleep: float = 0.5) -> pd.DataFrame:
    """
    v4.0 RAG evaluation (BGE-M3 hybrid + Wikipedia + mCE + Mistral/Llama).
    Three sub-modes:
      georag_rag_kb   — KB passages only, no Wikipedia
      georag_rag_wiki — KB + Wikipedia
      georag_v4       — KB + Wikipedia + mCE rerank (full v4.0)
    """
    records = []
    wiki_hits, wiki_misses = 0, 0

    for qi, row in tqdm(df_test.iterrows(), total=len(df_test),
                        desc=f'[{mode}]', leave=False):
        query  = row['Query_Norm']
        gt     = row['Monument']
        gt_id  = MON_TO_KBID[gt]
        hard   = (row['Difficulty'] == 'Hard (Zero Overlap)')

        pool = hybrid_retrieve_v4(qi, query, hard, top_n=50)
        if use_ce_rerank:
            pool = mce_rerank(query, pool, KB_TEXTS, k=50)
        top_ids  = pool[:RAG_TOP_K]
        passages = [KB_PASSAGES[j] for j in top_ids]

        wiki_ctx = ''
        if use_wiki:
            ents = row.get('GNER', [])
            if not isinstance(ents, list): ents = []
            wiki_ctx = ''
            for ent in ents[:2]:
                w = fetch_wikipedia(ent)
                if w:
                    wiki_ctx += f'[Wikipedia: {ent}] {w}\n'
            if not wiki_ctx:
                wiki_ctx = fetch_wikipedia_search(query[:60])
            if wiki_ctx:
                wiki_hits += 1
                if ents: time.sleep(wiki_sleep)
            else:
                wiki_misses += 1

        prompt     = build_rag_prompt_v4(query, passages, wiki_ctx)
        raw_answer = generate_answer(prompt)
        pred_id    = match_to_kb(raw_answer, top_ids, KB_NAMES)
        pred_name  = KB_NAMES[pred_id] if pred_id is not None else ''

        ranked = (
            [pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
            if pred_id is not None else pool[:TOP_K]
        )
        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': gt_id,
            'Pred': pred_name, 'Top10_IDs': ranked[:10],
            'LLM_Raw': raw_answer, 'LLM_Clean': clean_llm_output(raw_answer),
            'Wiki_Hit': bool(wiki_ctx),
            'Language': row['Query_Language'], 'Region': row['Region'],
            'Category': row['Category'], 'Tier': row['Tier'],
            'Difficulty': row['Difficulty'], **met,
        })

    if use_wiki:
        total = wiki_hits + wiki_misses
        print(f"  Wikipedia coverage: {wiki_hits}/{total} queries "
              f"({wiki_hits/total*100:.1f}%)")
    return pd.DataFrame(records)

print("\n── [georag_rag_kb] KB only, no Wikipedia ──")
all_results['georag_rag_kb'] = _run_or_restore(
    'georag_rag_kb', evaluate_georag_v4,
    'georag_rag_kb', use_wiki=False, use_ce_rerank=False)
r = all_results['georag_rag_kb']
m, lo, hi = bootstrap_ci(r['R@1'].values)
print(f"  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]  MRR={r['MRR@10'].mean():.4f}  "
      f"nDCG={r['nDCG@10'].mean():.4f}")
_savecsv(r, 'results_georag_rag_kb.csv', index=False)

print("\n── [georag_rag_wiki] KB + Wikipedia ──")
all_results['georag_rag_wiki'] = _run_or_restore(
    'georag_rag_wiki', evaluate_georag_v4,
    'georag_rag_wiki', use_wiki=True, use_ce_rerank=False)
r = all_results['georag_rag_wiki']
m, lo, hi = bootstrap_ci(r['R@1'].values)
print(f"  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]  MRR={r['MRR@10'].mean():.4f}  "
      f"nDCG={r['nDCG@10'].mean():.4f}")
_savecsv(r, 'results_georag_rag_wiki.csv', index=False)

print("\n── [georag_v4] Full: KB + Wikipedia + mCE + LLM ──")
all_results['georag_v4'] = _run_or_restore(
    'georag_v4', evaluate_georag_v4,
    'georag_v4', use_wiki=True, use_ce_rerank=True)
r = all_results['georag_v4']
m, lo, hi = bootstrap_ci(r['R@1'].values)
print(f"\n{'='*65}")
print(f"  GeoRAG v4.0  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]")
print(f"  R@5={r['R@5'].mean():.4f}  R@10={r['R@10'].mean():.4f}")
print(f"  MRR={r['MRR@10'].mean():.4f}  nDCG={r['nDCG@10'].mean():.4f}")
print(f"{'='*65}")
_savecsv(r, 'results_georag_v4.csv', index=False)
print("Cell 17 OK")



#@@ CELL 17M @@ original lines 3495-3575
# =========================================================================
# CELL 17M — Memory Reclaim Before v5.0  (run between Cells 17 and 18)
# =========================================================================
# By the end of Cell 17 the session is at its memory peak: LLM + reranker
# on GPU, mE5 + mCE parked in system RAM, ColBERT vectors + external-source
# caches + result frames in RAM. Cell 18 then adds reranker batches and
# disambiguation LLM passes — the classic "always crashes after Cell 17"
# point.
#
# This cell frees the two models Cell 18 does NOT use:
#   · mCE (Cell 9)  — needed again only in Cell 32 (latency)
#   · mE5 (Cell 7)  — needed again only in Cell 19 (KB-field ablation)
# Both are replaced with LAZY reloaders: Cells 19/32 work unchanged and
# transparently reload the model from the local HF disk cache on first
# use (fast — no re-download).
# =========================================================================

import gc as _gc

for _n in ('mce_model', 'me5_model'):
    if _n in globals() and globals()[_n] is not None:
        globals()[_n] = None
        print(f"  freed: {_n}")
_gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

def mce_rerank(query, cands, kb_texts, k=50):
    """Lazy-reloading mCE rerank (model freed in Cell 17M;
    reloads from local HF cache on first use — Cell 32 only)."""
    global mce_model
    if globals().get('mce_model') is None:
        from sentence_transformers import CrossEncoder
        try:
            mce_model = CrossEncoder(
                'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device=DEVICE)
        except Exception:
            mce_model = CrossEncoder(
                'cross-encoder/ms-marco-MiniLM-L-6-v2', device=DEVICE)
        print('  [lazy] mCE reloaded')
    if not cands:
        return cands
    pairs  = [[query, kb_texts[j]] for j in cands[:k]]
    scores = mce_model.predict(pairs, show_progress_bar=False)
    return [cands[i] for i in np.argsort(scores)[::-1]]

def encode_me5(texts, prefix='passage: ', desc='mE5-large') -> np.ndarray:
    """Lazy-reloading mE5 encoder (model freed in Cell 17M;
    reloads from local HF cache on first use — Cell 19 only)."""
    global me5_model
    if globals().get('me5_model') is None:
        from sentence_transformers import SentenceTransformer
        me5_model = SentenceTransformer(
            'intfloat/multilingual-e5-large', device=DEVICE)
        print('  [lazy] mE5-large reloaded')
    prefixed = [prefix + t for t in texts]
    vecs = me5_model.encode(
        prefixed, batch_size=BATCH_SIZE, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True)
    return vecs.astype('float32')

def _sysram_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.used / 1e9, vm.total / 1e9
    except Exception:
        return float('nan'), float('nan')

_used, _total = _sysram_gb()
print(f"  System RAM: {_used:.1f} / {_total:.1f} GB used")
if torch.cuda.is_available():
    print(f"  VRAM      : {_vram_used_gb():.2f} GB used")
if _total == _total and _total > 0 and _used / _total > 0.75:
    print("  ⚠ RAM still above 75% — if Cell 18 crashes again, switch to "
          "a High-RAM runtime (Runtime → Change runtime type). With "
          "Cell 15R checkpointing, completed modes will restore "
          "instantly after the restart.")
print("Cell 17M OK — run Cell 18 next")



#@@ CELL 18 @@ original lines 3576-4134
# =========================================================================
# CELL 18 — GeoRAG v5.0 Core: Enhanced RAG Pipeline
#
# Three v5.0 sub-modes for ablation:
#   [v5_kb]   mE5 + BGE-Reranker + KB only → LLM (no external sources)
#   [v5_wiki] mE5 + BGE-Reranker + Wikipedia → LLM
#   [v5_full] Full v5.0: mE5 + BGE-Reranker + All sources + Llama-3
# =========================================================================

# ── Guard: core imports if kernel was restarted ───────────────────────────
import sys as _sys
_missing = [m for m in ('numpy', 'pandas', 'tqdm') if m not in _sys.modules]
if _missing or 'np' not in dir() or 'pd' not in dir():
    import numpy as np
    import pandas as pd
    import time, gc
    from tqdm.auto import tqdm

# ── Guard: re-bootstrap Cell 0 utilities if kernel was restarted ─────────
if '_savecsv' not in dir():
    import os, pathlib, zipfile as _zf, mimetypes, base64
    OUTPUT_DIR = pathlib.Path('GeoRAG_v5_outputs')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    def _detect_env():
        try: import google.colab; return 'colab'
        except ImportError: pass
        try:
            from IPython import get_ipython
            if get_ipython() is not None: return 'jupyter'
        except ImportError: pass
        return 'script'
    _ENV = _detect_env()
    def _out(name): return str(OUTPUT_DIR / name)
    def auto_download(path, silent=False):
        p = pathlib.Path(path)
        if not p.exists(): print(f"  [missing] {p}"); return
        kb = p.stat().st_size / 1024
        if _ENV == 'colab':
            from google.colab import files as _cf; _cf.download(str(p))
            if not silent: print(f"  ⬇  {p.name}  ({kb:.0f} KB)")
        elif _ENV == 'jupyter':
            from IPython.display import display as _d, HTML
            mime = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
            b64  = base64.b64encode(p.read_bytes()).decode()
            _d(HTML(f'<a download="{p.name}" href="data:{mime};base64,{b64}" '
                    f'style="font-weight:bold;color:#1C3F6E">'
                    f'⬇ {p.name} ({kb:.0f} KB)</a>'))
        else:
            if not silent: print(f"  ✓  {p.resolve()}")
    def _savecsv(df, name, **kw):
        p = _out(name); df.to_csv(p, **kw); auto_download(p)
    def _savefig(fig, name, dpi=300):
        import matplotlib.pyplot as plt
        p = _out(name)
        fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.show(); auto_download(p)
    print(f"[Cell 18] Cell 0 utilities re-bootstrapped (runtime: {_ENV.upper()})")

# ── Self-bootstrap: resume helpers (in case Cell 15R was skipped) ─────────
if '_run_or_restore' not in globals():
    import os as _os
    _RESULTS_CKPT_DIR = None
    try:
        if '_verified_ckpt_dir' in globals():
            _RESULTS_CKPT_DIR = _verified_ckpt_dir()
        else:
            # Inline persistent-storage check (Cell 15R not yet run)
            if _os.path.isdir('/content'):
                if not _os.path.isdir('/content/drive/MyDrive'):
                    from google.colab import drive as _gdrive
                    _gdrive.mount('/content/drive')
                if not _os.path.isdir('/content/drive/MyDrive'):
                    raise RuntimeError('Drive not mounted')
                _RESULTS_CKPT_DIR = ('/content/drive/MyDrive/'
                                     'GeoRAG_v5_checkpoints/results')
            else:
                _RESULTS_CKPT_DIR = str(OUTPUT_DIR / 'results_ckpt')
            _os.makedirs(_RESULTS_CKPT_DIR, exist_ok=True)
            _pb = _os.path.join(_RESULTS_CKPT_DIR, '_writeprobe.txt')
            open(_pb, 'w').write('ok'); assert open(_pb).read() == 'ok'
    except Exception as _e:
        print(f"  ⚠ checkpointing disabled (not persistent): {_e}")
        _RESULTS_CKPT_DIR = None
    _BOOL_RESULT_COLS = ['Coord_Verified', 'Coord_Substituted',
                         'Disambig_Triggered', 'Disambig_Changed',
                         'Ext_Hit']
    def _load_results_csv(path):
        d = pd.read_csv(path)
        if 'Top10_IDs' in d.columns:
            d['Top10_IDs'] = d['Top10_IDs'].apply(
                lambda s: [int(t) for t in re.findall(r'\d+', str(s))])
        for c in _BOOL_RESULT_COLS:
            if c in d.columns:
                d[c] = d[c].map(
                    lambda v: True if str(v) == 'True'
                    else (False if str(v) == 'False' else None))
        return d
    def _run_or_restore(name, fn, *a, **kw):
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):
            d = _load_results_csv(ckpt)
            print(f"  ↻ [{name}] restored from Drive checkpoint "
                  f"({len(d)} rows) — recompute skipped")
            return d
        d = fn(*a, **kw)
        if ckpt is not None:
            try:
                d.to_csv(ckpt, index=False)
                print(f"  ✓ [{name}] checkpointed to Drive")
            except Exception as _e:
                print(f"  ⚠ [{name}] Drive checkpoint failed: {_e}")
        return d
    print("  (resume helpers bootstrapped inline — Cell 15R was skipped)")
if 'all_results' not in globals():
    all_results = {}

# ── Pre-flight: verify required state exists before running Cell 18 ──────
# Cell 18 depends on globals built across Cells 4-13D (KB, dataframes,
# encodings, FAISS indices, BM25/TF-IDF, ColBERT vectors, LLM). These are
# expensive to rebuild and are NOT part of the lightweight Cell-0/15R
# bootstrap above — if any are missing, the kernel was restarted without
# completing the restart sequence. Fail HERE with a clear message rather
# than 300 lines into evaluate_georag_v5 with a bare NameError.
# Cell 18 uses PRECOMPUTED query encodings (q_me5, q_dense_bge,
# q_colbert_bge) and the FAISS indices — NOT the live encoder objects
# (me5_model / bgem3 / mce_model), which Cells 11 and 17M intentionally
# free for memory. So the pre-flight checks only what evaluate_georag_v5
# and hybrid_retrieve_v5 actually reference at runtime.
_PREFLIGHT_GROUPS = [
    ("Cells 4-6  (KB / test split / GNER)",
     ['df_kb', 'df_test', 'KB_NAMES', 'MON_TO_KBID', 'KB_TEXTS']),
    ("Cell 7/8/8R (query encodings + FAISS indices)",
     ['q_me5', 'q_dense_bge', 'q_colbert_bge',
      'index_me5', 'index_bge']),
    ("Cell 8/8B/8R (KB ColBERT + sparse retrieval)",
     ['kb_colbert_bge', 'bm25', 'tfidf_vec', 'tfidf_mat',
      'kb_sparse', 'q_sparse']),
    ("Cell 7     (cross-encoder reranker)",
     ['reranker']),
    ("Cell 11    (LLM generation)",
     ['llm_pipe', 'generate_answer']),
    ("Cells 13-13D (resolution + GeoTag engine)",
     ['_KB_COORD_CACHE', 'geotag_record', 'hybrid_retrieve_v5']),
]
_missing_groups = []
for _label, _names in _PREFLIGHT_GROUPS:
    _miss = [n for n in _names if n not in globals()
             or globals()[n] is None]
    if _miss:
        _missing_groups.append((_label, _miss))

if _missing_groups:
    print("=" * 74)
    print("CELL 18 PRE-FLIGHT FAILED — required state is missing.")
    print("This means the restart sequence was not completed before "
          "reaching Cell 18.")
    print()
    print("Missing, by cell:")
    for _label, _miss in _missing_groups:
        print(f"  {_label}")
        print(f"    missing: {', '.join(_miss)}")
    print()
    print("FULL RESTART SEQUENCE (run in order, do not skip):")
    print("  Cell 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8R -> 9 -> 10 ->")
    print("  11 -> 12 -> 13 -> 13C -> 13D -> 14 -> 15 -> 15R -> 16 -> 17 ->")
    print("  17M -> 18")
    print()
    print("(8R replaces 8/8B/8C. Cells 16/17 will restore their results")
    print(" instantly from Drive if they completed before — only the")
    print(" cells listed above as missing need to actually recompute.)")
    print("=" * 74)
    raise RuntimeError(
        "Cell 18 pre-flight failed — see message above for the exact "
        "restart sequence and which cells to run.")

print(f"[Cell 18 pre-flight OK] all required state present "
      f"[RAM: {_ram_gb() if '_ram_gb' in globals() else float('nan'):.1f} GB]")


_NOM_NAME_CACHE = {}

def _geocode_name_nominatim(name, region_hint=''):
    """Geocode a place NAME (LLM's predicted entity) via Nominatim.
    Returns {'lat','lon'} or {} on miss. Session-cached."""
    if not name or not str(name).strip():
        return {}
    q = str(name).strip()
    if region_hint:
        q = f"{q}, {region_hint}"
    ck = q.lower()[:120]
    if ck in _NOM_NAME_CACHE:
        return _NOM_NAME_CACHE[ck]
    out = {}
    try:
        params = urllib.parse.urlencode({
            'q': q[:120], 'format': 'json', 'limit': 1, 'addressdetails': 0})
        url = f'https://nominatim.openstreetmap.org/search?{params}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0 (academic)'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data = json.loads(resp.read())
        if data:
            out = {'lat': data[0].get('lat'), 'lon': data[0].get('lon')}
    except Exception:
        out = {}
    _NOM_NAME_CACHE[ck] = out
    return out


def evaluate_georag_v5(mode: str = 'georag_v5',
                        use_external:    bool = True,
                        use_reranker:    bool = True,
                        use_coord_check: bool = True,
                        use_disambig:    bool = True,
                        ext_sleep:       float = 0.5) -> pd.DataFrame:
    """
    v5.0 RAG evaluation pipeline — full 7-stage execution.

    Stage 0: Query analysis (difficulty, language)
    Stage 1: Hybrid Retrieval — mE5 + BGE-M3 ColBERT + BM25 via RRF
    Stage 2: BGE-Reranker-v2-M3 cross-encoder reranking
    Stage 3: Multi-source augmentation (Wikipedia/Wikidata/GeoNames/Nominatim)
    Stage 4: Evidence fusion (context ordering by source reliability)
    Stage 5: Llama-3-8B-Instruct generation (difficulty-aware prompt)
    Stage 6a: Fuzzy KB-ID entity resolution with retrieval fallback
    Stage 6b: Coordinate consistency check (Nominatim cross-validation)
    Stage 6c: RAG-based disambiguation (forced-choice comparative LLM pass)
              Triggered adaptively by: T1 low fuzzy confidence |
              T2 small reranker gap | T3 coord failure |
              T4 hard regime | T5 same-category candidates

    Ablation flags
    ──────────────
    use_coord_check=False  →  georag_v5_nocoord
    use_disambig=False     →  georag_v5_nodisambig
    both True              →  georag_v5 (full)
    """
    records = []
    ext_hits,  ext_misses    = 0, 0
    coord_verified_n         = 0
    coord_substituted_n      = 0
    coord_skipped_n          = 0
    coord_failed_n           = 0
    disambig_triggered_n     = 0
    disambig_changed_n       = 0

    for qi, row in tqdm(df_test.iterrows(), total=len(df_test),
                        desc=f'[{mode}]', leave=False):
        query      = row['Query_Norm']
        gt         = row['Monument']
        gt_id      = MON_TO_KBID[gt]
        hard       = (row['Difficulty'] == 'Hard (Zero Overlap)')
        difficulty = row['Difficulty']
        language   = row['Query_Language']

        # ── Stage 1: Hybrid Retrieval ──────────────────────────────────────
        pool = hybrid_retrieve_v5(qi, query, hard, top_n=50)

        # ── Stage 2: BGE-Reranker-v2-M3 ───────────────────────────────────
        # Keep scored pairs for Stage 6c trigger T2
        reranker_scores = []   # list of (kb_id, score)
        if use_reranker:
            pairs  = [[query, KB_PASSAGES[j]] for j in pool[:50]]
            scores = reranker.compute_score(pairs, normalize=True)
            ranked_with_scores = sorted(
                zip(pool[:50], scores),
                key=lambda x: x[1], reverse=True
            )
            pool            = [j for j, _ in ranked_with_scores]
            reranker_scores = [(j, float(s))
                               for j, s in ranked_with_scores[:10]]

        top_ids  = pool[:RAG_TOP_K]
        passages = [KB_PASSAGES[j] for j in top_ids]

        # ── Stage 3: Multi-source Knowledge Augmentation ──────────────────
        ext_ctx    = ''
        nom_result = {}
        if use_external:
            ext_ctx = build_v5_context(row, max_entities=2)
            ents    = row.get('GNER', [])
            if not isinstance(ents, list): ents = []
            # Nominatim geocoding moved to Stage 6b: queries are name-free
            # descriptions Nominatim cannot resolve; we instead geocode the
            # PREDICTED ENTITY NAME (a real toponym) to verify it.
            if ext_ctx:
                ext_hits += 1
                time.sleep(ext_sleep)
            else:
                ext_misses += 1

        # ── Stage 4: Evidence Fusion ───────────────────────────────────────
        fused_context = ext_ctx

        # ── Stage 5: LLM Generation (difficulty-aware prompt) ─────────────
        prompt       = build_prompt(query, passages, fused_context,
                                    difficulty)
        raw_answer   = generate_answer(prompt)
        clean_answer = clean_llm_output(raw_answer)

        # ── Stage 6a: Fuzzy KB-ID Entity Resolution ────────────────────────
        pred_id_6a, fuzzy_score = match_to_kb_scored(
            raw_answer, top_ids, KB_NAMES)

        # ── Stage 6b: Coordinate Consistency Check ─────────────────────────
        # Geocode the PREDICTED ENTITY NAME via Nominatim, then verify the
        # KB coordinates of the resolved entity against it (cross-modal
        # verification: text answer -> name -> independent coordinate).
        coord_info  = {}
        coord_failed = False
        if use_coord_check and pred_id_6a is not None:
            _pred_name = (KB_NAMES[pred_id_6a]
                          if 0 <= pred_id_6a < len(KB_NAMES) else '')
            _region_hint = str(row.get('Country', '') or
                                row.get('Region', '') or '')
            nom_result = _geocode_name_nominatim(_pred_name, _region_hint)
            if ext_sleep:
                time.sleep(ext_sleep)
            coord_info = coordinate_check(
                pred_id          = pred_id_6a,
                candidates       = pool[:TOP_K],
                nominatim_result = nom_result,
                thresh_deg       = COORD_THRESH_DEG,
            )
            pred_id_6b = coord_info['final_id']
            coord_failed = (
                not coord_info.get('coord_verified', True) and
                not coord_info.get('substituted', False)
            )
            pred_id_6b = coord_info.get('final_id', pred_id_6a)
            if coord_info.get('no_evidence'):
                coord_skipped_n += 1
            elif coord_info.get('coord_verified'):
                coord_verified_n += 1
            elif coord_info.get('substituted'):
                coord_substituted_n += 1
            else:
                coord_failed_n += 1
        else:
            pred_id_6b = pred_id_6a
            coord_skipped_n += 1

        # ── Stage 6c: RAG-Based Disambiguation ────────────────────────────
        disambig_info = {
            'final_id'        : pred_id_6b,
            'triggered'       : False,
            'trigger_reason'  : 'not_run',
            'disambig_changed': False,
            'disambig_conf'   : 'not_run',
            'disambig_raw'    : '',
            'candidates_shown': [],
        }

        if use_disambig:
            disambig_info = disambig_engine.disambiguate(
                query           = query,
                difficulty      = difficulty,
                language        = language,
                pred_id_6b      = pred_id_6b,
                reranker_pool   = pool[:TOP_K],
                reranker_scores = reranker_scores,
                fuzzy_score     = fuzzy_score,
                coord_failed    = coord_failed,
                ext_context     = fused_context,
            )
            if disambig_info['triggered']:
                disambig_triggered_n += 1
            if disambig_info['disambig_changed']:
                disambig_changed_n += 1

        pred_id   = disambig_info['final_id']
        pred_name = KB_NAMES[pred_id] if pred_id is not None else ''

        # Build final ranked list: resolved prediction at rank 1
        ranked = (
            [pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
            if pred_id is not None else pool[:TOP_K]
        )
        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': gt_id,
            'Pred': pred_name, 'Top10_IDs': ranked[:10],
            'LLM_Raw': raw_answer, 'LLM_Clean': clean_answer,
            # Stage 6a
            'Pred_6a'           : (KB_NAMES[pred_id_6a]
                                   if pred_id_6a is not None else ''),
            'Fuzzy_Score'       : fuzzy_score,
            # Stage 6b
            'Coord_Verified'    : coord_info.get('coord_verified',   None),
            'Coord_Dist_Deg'    : coord_info.get('coord_dist_deg',   None),
            'Coord_Substituted' : coord_info.get('substituted',      False),
            'Sub_Dist_Deg'      : coord_info.get('sub_dist_deg',     None),
            'Nom_Lat'           : coord_info.get('nom_lat',          None),
            'Nom_Lon'           : coord_info.get('nom_lon',          None),
            # Stage 6c
            'Disambig_Triggered': disambig_info['triggered'],
            'Disambig_Reason'   : disambig_info['trigger_reason'],
            'Disambig_Changed'  : disambig_info['disambig_changed'],
            'Disambig_Conf'     : disambig_info['disambig_conf'],
            'Disambig_Cands'    : str(disambig_info['candidates_shown']),
            # Provenance
            'Ext_Hit'   : bool(ext_ctx),
            'Language'  : row['Query_Language'],
            'Region'    : row['Region'],
            'Category'  : row['Category'],
            'Tier'      : row['Tier'],
            'Difficulty': row['Difficulty'],
            **met,
        })

    # ── Summary statistics ────────────────────────────────────────────────
    if use_external:
        total = ext_hits + ext_misses
        print(f"  External coverage : {ext_hits}/{total} "
              f"({ext_hits/max(total,1)*100:.1f}%)")
    if use_coord_check:
        total_c = (coord_verified_n + coord_substituted_n +
                   coord_failed_n + coord_skipped_n)
        print(f"  Coord verified    : {coord_verified_n}/{total_c} "
              f"({coord_verified_n/max(total_c,1)*100:.1f}%)")
        print(f"  Coord substituted : {coord_substituted_n}")
        print(f"  Coord failed (no sub): {coord_failed_n}")
        print(f"  Coord skipped (no geocode hit): {coord_skipped_n}")
    if use_disambig:
        n_total = len(records)
        print(f"  Disambig triggered: {disambig_triggered_n}/{n_total} "
              f"({disambig_triggered_n/max(n_total,1)*100:.1f}%)")
        print(f"  Disambig changed  : {disambig_changed_n} predictions")
    return pd.DataFrame(records)

# ── FREE-TIER PER-MODE SPLIT ──────────────────────────────────────────────
# On a ~13 GB Colab session the five v5 modes may not all fit in one run.
# Set RUN_ONLY_MODE to run ONE mode per session (checkpointed to Drive via
# _run_or_restore), then restart the runtime and run the next. Already-
# completed modes restore instantly from Drive; the active mode computes.
#
#   RUN_ONLY_MODE = None   → run all five (default; fine on High-RAM)
#   RUN_ONLY_MODE = 'georag_v5_kb'        ← session 1
#   RUN_ONLY_MODE = 'georag_v5_norerank'  ← session 2
#   RUN_ONLY_MODE = 'georag_v5_nocoord'   ← session 3
#   RUN_ONLY_MODE = 'georag_v5_nodisambig'← session 4
#   RUN_ONLY_MODE = 'georag_v5'           ← session 5 (full pipeline)
#
# Tip: if Cell 18 keeps crashing on free tier, flip this to one mode at a
# time. The summary block at the end of Cell 18 needs all five present, so
# run it (without RUN_ONLY_MODE) only after every mode is checkpointed.
RUN_ONLY_MODE = globals().get('RUN_ONLY_MODE', None)

_V5_MODES = {
    'georag_v5_kb'        : dict(use_external=False, use_reranker=True,
                                 use_coord_check=False, use_disambig=False),
    'georag_v5_norerank'  : dict(use_external=True,  use_reranker=False,
                                 use_coord_check=False, use_disambig=False),
    'georag_v5_nocoord'   : dict(use_external=True,  use_reranker=True,
                                 use_coord_check=False, use_disambig=False),
    'georag_v5_nodisambig': dict(use_external=True,  use_reranker=True,
                                 use_coord_check=True,  use_disambig=False),
    'georag_v5'           : dict(use_external=True,  use_reranker=True,
                                 use_coord_check=True,  use_disambig=True),
}
_V5_LABELS = {
    'georag_v5_kb'        : 'KB only, no external',
    'georag_v5_norerank'  : 'No reranker',
    'georag_v5_nocoord'   : 'No coordinate check',
    'georag_v5_nodisambig': 'No disambiguation',
    'georag_v5'           : 'Full pipeline',
}

def _run_v5_mode(name):
    """Run (or restore) one v5 mode, report metrics, checkpoint, and —
    on free tier — keep only its metrics in all_results to cap RAM. The
    full frame is always safe on Drive via _run_or_restore."""
    if RUN_ONLY_MODE is not None and name != RUN_ONLY_MODE:
        # Try to restore a prior checkpoint so summary/downstream cells
        # still see it; if absent, leave a placeholder.
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):
            all_results[name] = _load_results_csv(ckpt)
            print(f"── [GeoRAG v5.0] {_V5_LABELS[name]} "
                  f"(restored, not this session)")
        else:
            print(f"── [GeoRAG v5.0] {_V5_LABELS[name]} "
                  f"(SKIPPED — set RUN_ONLY_MODE='{name}' in a later "
                  f"session)")
        return
    print(f"\n── [GeoRAG v5.0] {_V5_LABELS[name]} ──")
    if 'mem_report' in globals():
        mem_report(f'before {name}')
    res = _run_or_restore(name, evaluate_georag_v5, name, **_V5_MODES[name])
    all_results[name] = res
    m, lo, hi = bootstrap_ci(res['R@1'].values)
    print(f"  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]  "
          f"MRR={res['MRR@10'].mean():.4f}  "
          f"nDCG={res['nDCG@10'].mean():.4f}")
    _savecsv(res, f'results_{name}.csv', index=False)
    import gc as _gc18
    _gc18.collect()
    if 'mem_report' in globals():
        mem_report(f'after {name}')

for _mode_name in ['georag_v5_kb', 'georag_v5_norerank',
                   'georag_v5_nocoord', 'georag_v5_nodisambig',
                   'georag_v5']:
    _run_v5_mode(_mode_name)

# ── If running a single mode this session, stop before the summary, which
#    requires all five modes to be present.
if RUN_ONLY_MODE is not None and not all(
        m in all_results for m in _V5_MODES):
    _have = [m for m in _V5_MODES if m in all_results]
    _need = [m for m in _V5_MODES if m not in all_results]
    print("\n" + "=" * 60)
    print(f"  PER-MODE SPLIT: completed '{RUN_ONLY_MODE}' this session.")
    print(f"  Checkpointed modes: {len(_have)}/5 -> {_have}")
    print(f"  Still needed      : {_need}")
    print(f"  Next: Restart runtime, set RUN_ONLY_MODE='{_need[0]}', "
          f"rerun 0->8R->...->18.")
    print(f"  When all 5 are checkpointed, set RUN_ONLY_MODE=None and run")
    print(f"  Cell 18 once more for the summary + stage-gain analysis.")
    print("=" * 60)
    raise SystemExit(0)  # clean stop; does not kill the kernel

_SKIP_LEGACY_V5_BLOCK = True  # guard for the original inline block below


# (The five modes above were executed by the _run_v5_mode loop, with
#  per-mode RAM reclaim and optional single-mode splitting. The summary
#  below consumes all_results, which now holds all five modes.)
r  = all_results['georag_v5']
m, lo, hi = bootstrap_ci(r['R@1'].values)

# Compute isolated gain of each final stage
nocoord_r1   = all_results['georag_v5_nocoord']['R@1'].mean()
nodisambig_r1= all_results['georag_v5_nodisambig']['R@1'].mean()
coord_gain   = (nodisambig_r1 - nocoord_r1)   * 100
disambig_gain= (m - nodisambig_r1)             * 100
n_subs       = int((r['Coord_Substituted'] == True).sum()
                   if 'Coord_Substituted' in r.columns else 0)
n_disambig   = int((r['Disambig_Triggered'] == True).sum()
                   if 'Disambig_Triggered' in r.columns else 0)
n_changed    = int((r['Disambig_Changed'] == True).sum()
                   if 'Disambig_Changed'   in r.columns else 0)

print(f"\n{'='*70}")
print(f"  GeoRAG v5.0  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]")
print(f"  R@5={r['R@5'].mean():.4f}  R@10={r['R@10'].mean():.4f}")
print(f"  MRR={r['MRR@10'].mean():.4f}  nDCG={r['nDCG@10'].mean():.4f}")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  Stage 6b coord check gain   : {coord_gain:+.2f}pp  "
      f"({n_subs} substitutions)")
print(f"  Stage 6c disambiguation gain: {disambig_gain:+.2f}pp  "
      f"({n_disambig} triggered, {n_changed} changed)")
print(f"{'='*70}")
_savecsv(r, 'results_georag_v5.csv', index=False)
print("Cell 18 OK")



#@@ CELL 18E @@ original lines 4135-4286
# =========================================================================
# CELL 18E — Disambiguation Error Analysis  (Figure 16)
# =========================================================================
# The full pipeline triggers Stage 6c disambiguation on most queries but
# CHANGES the prediction on relatively few. The research question — and
# the reviewer's question — is whether those changes are NET POSITIVE, and
# whether the high trigger rate is justified. This cell answers both by
# comparing the full pipeline against georag_v5_nodisambig (identical
# except disambiguation is off), query by query.
#
# Outcome categories for each query where disambiguation CHANGED the answer:
#   · RESCUE        : nodisambig wrong  → full right   (the win)
#   · REGRESSION    : nodisambig right  → full wrong   (the cost)
#   · LATERAL_WRONG : both wrong, but different wrong   (churn)
# Plus, across ALL triggered queries:
#   · trigger precision: of triggers, how many changed; of changes, net gain
#   · the efficiency angle: triggers that did nothing (fired, no change)
#
# Produces results_disambig_errors.csv (every changed query, inspectable)
# and Figure 16. Post-hoc; reads all_results.
# =========================================================================

print("\n[CELL 18E] Disambiguation error analysis …")

_FULL, _NODIS = 'georag_v5', 'georag_v5_nodisambig'
if _FULL not in all_results or _NODIS not in all_results:
    print("  Skipped — need both georag_v5 and georag_v5_nodisambig.")
else:
    full  = all_results[_FULL].reset_index(drop=True)
    nodis = all_results[_NODIS].reset_index(drop=True)
    n = min(len(full), len(nodis))

    cat = []
    for i in range(n):
        f, d = full.iloc[i], nodis.iloc[i]
        changed = (str(f['Pred']) != str(d['Pred']))
        f_ok, d_ok = f['R@1'] >= 0.5, d['R@1'] >= 0.5
        if not changed:
            cat.append('unchanged')
        elif d_ok and not f_ok:
            cat.append('regression')
        elif f_ok and not d_ok:
            cat.append('rescue')
        elif f_ok and d_ok:
            cat.append('lateral_ok')      # both right, different surface
        else:
            cat.append('lateral_wrong')
    full = full.copy()
    full['_disambig_cat'] = cat

    trig = (full['Disambig_Triggered'] == True).sum() \
        if 'Disambig_Triggered' in full.columns else int(
            (full['Pred'].astype(str) !=
             nodis['Pred'].iloc[:n].astype(str)).sum())
    changed_mask = full['_disambig_cat'].isin(
        ['rescue', 'regression', 'lateral_ok', 'lateral_wrong'])
    n_changed = int(changed_mask.sum())
    n_rescue  = int((full['_disambig_cat'] == 'rescue').sum())
    n_regress = int((full['_disambig_cat'] == 'regression').sum())
    n_latok   = int((full['_disambig_cat'] == 'lateral_ok').sum())
    n_latwr   = int((full['_disambig_cat'] == 'lateral_wrong').sum())
    net = n_rescue - n_regress

    print(f"  Triggered (approx): {trig}/{n}")
    print(f"  Changed prediction: {n_changed}")
    print(f"    RESCUE     (wrong→right): {n_rescue}")
    print(f"    REGRESSION (right→wrong): {n_regress}")
    print(f"    lateral, both right     : {n_latok}")
    print(f"    lateral, both wrong     : {n_latwr}")
    print(f"  NET R@1 contribution: {net:+d} queries "
          f"({net/n*100:+.2f} pp)")
    if n_changed:
        print(f"  Change precision (rescue / all changes): "
              f"{n_rescue/n_changed*100:.1f}%")
    if trig:
        print(f"  Trigger efficiency (changes / triggers): "
              f"{n_changed/max(trig,1)*100:.1f}%  "
              f"→ {trig - n_changed} triggers fired without changing "
              f"the answer (the efficiency cost)")

    # Per-difficulty + per-tier breakdown of rescues vs regressions
    changed = full[changed_mask]
    if len(changed) and 'Difficulty' in changed.columns:
        print("\n  Net contribution by difficulty regime:")
        for reg in changed['Difficulty'].unique():
            sub = changed[changed['Difficulty'] == reg]
            r = (sub['_disambig_cat'] == 'rescue').sum()
            g = (sub['_disambig_cat'] == 'regression').sum()
            print(f"    {str(reg)[:30]:<30} rescue={r} regress={g} "
                  f"net={r-g:+d}")

    # Export every changed query for manual inspection / paper examples
    cols = [c for c in ['GT', 'Pred', 'R@1', 'Language', 'Region',
                        'Category', 'Difficulty', '_disambig_cat']
            if c in full.columns]
    changed_out = full[changed_mask][cols].copy()
    changed_out['Pred_nodisambig'] = nodis.iloc[:n].loc[
        changed_mask, 'Pred'].values
    _savecsv(changed_out, 'results_disambig_errors.csv', index=False)
    print(f"\n  {len(changed_out)} changed queries exported "
          f"(results_disambig_errors.csv) for paper examples.")

    # ── Figure 16 ─────────────────────────────────────────────────────────
    try:
        fig_d, axd = plt.subplots(1, 2, figsize=(13, 5),
                                  constrained_layout=True)
        fig_d.suptitle('Disambiguation Error Analysis — Stage 6c',
                       fontsize=13, fontweight='bold',
                       color=globals().get('C_NAVY', '#1C3F6E'))
        # Panel A: outcome counts
        labels = ['Rescue\n(wrong→right)', 'Regression\n(right→wrong)',
                  'Lateral\n(both right)', 'Lateral\n(both wrong)']
        vals = [n_rescue, n_regress, n_latok, n_latwr]
        cols_ = [globals().get('C_LIME', '#16A34A'),
                 globals().get('C_RED', '#C0392B'),
                 globals().get('C_STEEL', '#5A82BF'),
                 globals().get('C_GRAY', '#6B7280')]
        b = axd[0].bar(labels, vals, color=cols_,
                       edgecolor='white')
        for bar, v in zip(b, vals):
            axd[0].text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+0.3, str(v),
                        ha='center', fontweight='bold')
        axd[0].set_ylabel('Queries')
        axd[0].set_title(f'A  Outcomes of changed predictions '
                         f'(net {net:+d})', loc='left', fontweight='bold')
        for s in ('top', 'right'):
            axd[0].spines[s].set_visible(False)
        # Panel B: trigger funnel
        funnel = [n, trig, n_changed, n_rescue]
        flab = ['All\nqueries', 'Triggered', 'Changed', 'Rescued']
        b2 = axd[1].bar(flab, funnel,
                        color=globals().get('C_BLUE', '#2E5FA3'),
                        edgecolor='white')
        for bar, v in zip(b2, funnel):
            axd[1].text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+max(funnel)*0.01, str(v),
                        ha='center', fontweight='bold')
        axd[1].set_ylabel('Queries')
        axd[1].set_title('B  Trigger → change → rescue funnel',
                         loc='left', fontweight='bold')
        for s in ('top', 'right'):
            axd[1].spines[s].set_visible(False)
        _savefig(fig_d, 'fig16_disambig_analysis_v5.png')
        print("  Figure 16 (disambiguation analysis) saved")
    except Exception as _e:
        print(f"  (figure skipped: {_e})")

print("Cell 18E OK")




#@@ CELL 19 @@ original lines 4287-4398
# =========================================================================
# CELL 19 — KB Field Ablation (same variants as v4.0)
# =========================================================================

FIELD_ABLATION_VARIANTS = [
    'KB_Full',       # baseline — all fields
    'KB_NoDisambig', # remove Physical Description (Disambiguation_Cues)
    'KB_NoNearby',   # remove Nearby Landmarks (Nearby_Attractions)
    'KB_NoCultural', # remove Cultural Significance
    'KB_Minimal',    # name + city + country only
]

def evaluate_v5_kb_variant(kb_variant: str) -> pd.DataFrame:
    """
    Re-encode KB with one field removed, re-index FAISS,
    then run full v5.0 pipeline.
    All other stages (reranker, LLM, external sources) stay constant.
    """
    kb_col    = df_kb[kb_variant].tolist()
    vecs      = encode_me5(kb_col, prefix='passage: ',
                           desc=f'Encoding {kb_variant}')
    idx_var   = faiss.IndexFlatIP(vecs.shape[1])
    idx_var.add(vecs)

    records = []
    for qi, row in tqdm(df_test.iterrows(), total=len(df_test),
                        desc=f'  [{kb_variant}]', leave=False):
        query = row['Query_Norm']
        gt    = row['Monument']
        hard  = (row['Difficulty'] == 'Hard (Zero Overlap)')

        # Retrieval using ablated KB embeddings
        _, I_me5     = idx_var.search(q_me5[[qi]], 50)
        cands_me5    = [int(j) for j in I_me5[0]]
        _, I_bge     = index_bge.search(q_dense_bge[[qi]], 50)
        cands_col    = colbert_maxsim(q_colbert_bge[qi], kb_colbert_bge,
                                     [int(j) for j in I_bge[0]])
        bm_top       = [] if hard else list(
            np.argsort(np.array(bm25.get_scores(
                query.lower().split())))[::-1][:20])

        dr1 = {j: r for r, j in enumerate(cands_me5)}
        dr2 = {j: r for r, j in enumerate(cands_col)}
        dr3 = {j: r for r, j in enumerate(bm_top)}
        pool = list(dict.fromkeys(cands_me5 + cands_col + bm_top))
        pool.sort(
            key=lambda j: (
                1/(RRF_K + dr1.get(j, 999)) +
                1/(RRF_K + dr2.get(j, 999)) +
                1/(RRF_K + dr3.get(j, 999))
            ), reverse=True)

        # Rerank with ablated KB passages
        abl_passages = [kb_col[j] for j in pool[:50]]
        pairs  = [[query, p] for p in abl_passages]
        scores = reranker.compute_score(pairs, normalize=True)
        pool   = [pool[i] for i in np.argsort(scores)[::-1]]
        top_ids  = pool[:RAG_TOP_K]
        passages = [kb_col[j] for j in top_ids]

        ext_ctx = build_v5_context(row, max_entities=2)
        prompt  = build_prompt(query, passages, ext_ctx, row['Difficulty'])
        raw_ans = generate_answer(prompt)
        pred_id = match_to_kb(raw_ans, top_ids, KB_NAMES)
        ranked  = (
            [pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
            if pred_id is not None else pool[:TOP_K]
        )
        met = compute_metrics(ranked, gt)
        records.append({
            'GT': gt, 'GT_ID': MON_TO_KBID[gt],
            'Pred': KB_NAMES[pred_id] if pred_id is not None else '',
            'KB_Variant': kb_variant,
            'Language': row['Query_Language'], 'Region': row['Region'],
            'Tier': row['Tier'], 'Difficulty': row['Difficulty'], **met,
        })
    return pd.DataFrame(records)

field_ablation_results = {}
for variant in FIELD_ABLATION_VARIANTS:
    print(f"\n── KB Ablation: {variant} ──")
    field_ablation_results[variant] = evaluate_v5_kb_variant(variant)
    r  = field_ablation_results[variant]
    m, lo, hi = bootstrap_ci(r['R@1'].values)
    print(f"  R@1={m:.4f} [{lo:.4f}–{hi:.4f}]  "
          f"MRR={r['MRR@10'].mean():.4f}  nDCG={r['nDCG@10'].mean():.4f}")
    _savecsv(r, f'results_ablation_{variant}.csv', index=False)

base_r1 = field_ablation_results['KB_Full']['R@1'].mean()
print(f"\n{'='*65}")
print(f" TABLE 3 — KB Field Ablation Results (v5.0)")
print(f"{'='*65}")
FIELD_LABELS = {
    'KB_NoDisambig': 'Physical Description',
    'KB_NoNearby'  : 'Nearby Landmarks',
    'KB_NoCultural': 'Cultural Significance',
    'KB_Minimal'   : 'All rich fields',
}
for variant in FIELD_ABLATION_VARIANTS:
    r   = field_ablation_results[variant]
    r1  = r['R@1'].mean()
    delta = (r1 - base_r1) * 100
    label = 'None (full KB)' if variant == 'KB_Full' else FIELD_LABELS.get(variant, variant)
    print(f"  {variant:18s}  {label:22s}  "
          f"R@1={r1:.4f}  Δ={delta:+.2f}pp  "
          f"MRR={r['MRR@10'].mean():.4f}  nDCG={r['nDCG@10'].mean():.4f}")
print(f"\n  Most important field: All rich fields "
      f"(dropping costs "
      f"{(base_r1 - field_ablation_results['KB_Minimal']['R@1'].mean())*100:.1f}pp R@1)")
print("Cell 19 OK")



#@@ CELL 32 @@ original lines 5038-5205
# =========================================================================
# CELL 32 — Inference Latency Measurement
# =========================================================================
# Q1 reviewers always ask: "RAG is slower — is the accuracy gain worth it?"
# We measure wall-clock time per query for every method and report as
# Table 5. This is honest and necessary — do not hide the latency cost.

import time as _time

LATENCY_SAMPLE_N = 50
lat_idx     = np.random.RandomState(SEED).choice(
    len(df_test), LATENCY_SAMPLE_N, replace=False)
lat_queries = df_test.iloc[lat_idx].reset_index(drop=True)

def measure_latency(mode: str) -> dict:
    """Wall-clock time per query for each method (ms)."""
    times = []
    for qi_local, row in lat_queries.iterrows():
        qi    = lat_idx[qi_local]
        query = row['Query_Norm']
        hard  = (row['Difficulty'] == 'Hard (Zero Overlap)')
        t0    = _time.perf_counter()

        if mode == 'tfidf':
            qv = tfidf_vec.transform([query])
            _  = list(np.argsort(cos_sim(qv, tfidf_mat)[0])[::-1][:TOP_K])

        elif mode == 'bm25':
            _  = list(np.argsort(
                np.array(bm25.get_scores(query.lower().split())))[::-1][:TOP_K])

        elif mode == 'bge_dense':
            _, I = index_bge.search(q_dense_bge[[qi]], TOP_K)
            _  = [int(j) for j in I[0]]

        elif mode == 'bge_colbert':
            _, I50 = index_bge.search(q_dense_bge[[qi]], 50)
            _  = colbert_maxsim(q_colbert_bge[qi], kb_colbert_bge,
                                [int(j) for j in I50[0]])

        elif mode == 'labse':
            _, I = index_labse.search(q_labse[[qi]], TOP_K)
            _  = [int(j) for j in I[0]]

        elif mode == 'me5_large':
            _, I = index_me5.search(q_me5[[qi]], TOP_K)
            _  = [int(j) for j in I[0]]

        elif mode == 'georag_ce':
            pool = hybrid_retrieve_v4(qi, query, hard)[:TOP_K * 2]
            _    = mce_rerank(query, pool, KB_TEXTS)

        elif mode == 'georag_v4':
            pool     = hybrid_retrieve_v4(qi, query, hard)[:50]
            pool     = mce_rerank(query, pool, KB_TEXTS, k=50)
            ents     = row.get('GNER', [])
            wiki_ctx = ''
            for ent in (ents if isinstance(ents, list) else [])[:2]:
                w = fetch_wikipedia(ent)
                if w: wiki_ctx += f'[Wikipedia: {ent}] {w}\n'; break
            passages = [KB_PASSAGES[j] for j in pool[:RAG_TOP_K]]
            prompt   = build_rag_prompt_v4(query, passages, wiki_ctx)
            raw_ans  = generate_answer(prompt)
            pred_id  = match_to_kb(raw_ans, pool[:RAG_TOP_K], KB_NAMES)
            _  = ([pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
                  if pred_id is not None else pool[:TOP_K])

        elif mode == 'georag_v5':
            pool     = hybrid_retrieve_v5(qi, query, hard)[:50]
            pool     = bge_rerank(query, pool, KB_PASSAGES, k=50)
            ext_ctx  = build_v5_context(row, max_entities=1)
            passages = [KB_PASSAGES[j] for j in pool[:RAG_TOP_K]]
            prompt   = build_prompt(query, passages, ext_ctx,
                                    row['Difficulty'])
            raw_ans  = generate_answer(prompt)
            pred_id  = match_to_kb(raw_ans, pool[:RAG_TOP_K], KB_NAMES)
            _  = ([pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
                  if pred_id is not None else pool[:TOP_K])

        t1 = _time.perf_counter()
        times.append((t1 - t0) * 1000)

    arr = np.array(times)
    return {
        'Method'     : METHOD_LABEL.get(mode, mode),
        'Mean (ms)'  : round(arr.mean(), 1),
        'Std (ms)'   : round(arr.std(), 1),
        'Median (ms)': round(float(np.median(arr)), 1),
        'Min (ms)'   : round(arr.min(), 1),
        'Max (ms)'   : round(arr.max(), 1),
        'Queries/s'  : round(1000 / arr.mean(), 2),
    }

LAT_MODES = [
    'tfidf', 'bm25', 'bge_dense', 'bge_colbert',
    'labse', 'me5_large', 'georag_ce', 'georag_v4', 'georag_v5',
]
latency_rows = []
print(f"\n[CELL 32] Measuring latency  (N={LATENCY_SAMPLE_N} queries each) …")
for mode in LAT_MODES:
    print(f"  Timing {mode} …", end='', flush=True)
    lat_row = measure_latency(mode)
    latency_rows.append(lat_row)
    print(f"  {lat_row['Mean (ms)']:.1f} ms/query  "
          f"({lat_row['Queries/s']:.1f} q/s)")

latency_df = pd.DataFrame(latency_rows)
_savecsv(latency_df, 'results_latency.csv', index=False)
print(f"\n TABLE 5 — Inference Latency\n{latency_df.to_string(index=False)}")

# Compute overhead relative to BGE-M3 Dense
dense_lat = latency_df[latency_df['Method'].str.contains('Dense')
                        ]['Mean (ms)'].values
v5_lat    = latency_df[latency_df['Method'].str.contains('v5.0')
                       ]['Mean (ms)'].values
if len(dense_lat) and len(v5_lat):
    overhead = v5_lat[0] / dense_lat[0]
    print(f"\n  GeoRAG v5.0 is {overhead:.1f}× slower than BGE-M3 Dense")
    print(f"  Acceptable for batch / offline geographic IR")

# ── Figure 9: Latency bar chart ──────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.5),
                                   constrained_layout=True)
fig.suptitle(
    'Inference Latency per Query\n'
    f'(N={LATENCY_SAMPLE_N} sampled queries, {DEVICE.upper()})',
    fontsize=13, fontweight='bold', color=C_NAVY,
)
colors_lat = [
    C_LIME if 'v5.0' in row['Method'] else
    C_GOLD if 'v4.0' in row['Method'] else C_STEEL
    for _, row in latency_df.iterrows()
]
ax_a.bar(range(len(latency_df)), latency_df['Mean (ms)'],
         color=colors_lat, edgecolor=C_WHITE, width=0.6)
ax_a.errorbar(range(len(latency_df)), latency_df['Mean (ms)'],
              yerr=latency_df['Std (ms)'],
              fmt='none', color='black', capsize=4, linewidth=1.5)
for i, v in enumerate(latency_df['Mean (ms)']):
    ax_a.text(i, v + latency_df['Std (ms)'].iloc[i] + 2,
              f'{v:.0f}', ha='center', fontsize=8.5, fontweight='bold')
ax_a.set_xticks(range(len(latency_df)))
ax_a.set_xticklabels(latency_df['Method'], rotation=35, ha='right',
                     fontsize=8)
ax_a.set_ylabel('Mean latency (ms/query)')
ax_a.set_title('A  Mean latency — lower is better', loc='left',
               fontweight='bold')
clean_ax(ax_a)

ax_b.bar(range(len(latency_df)), latency_df['Queries/s'],
         color=colors_lat, edgecolor=C_WHITE, width=0.6)
for i, v in enumerate(latency_df['Queries/s']):
    ax_b.text(i, v + 0.02, f'{v:.1f}', ha='center', fontsize=8.5,
              fontweight='bold')
ax_b.set_xticks(range(len(latency_df)))
ax_b.set_xticklabels(latency_df['Method'], rotation=35, ha='right',
                     fontsize=8)
ax_b.set_ylabel('Throughput (queries/second)')
ax_b.set_title('B  Throughput — higher is better', loc='left',
               fontweight='bold')
ax_b.axvline(len(BASELINE_MODES) - 0.5, color=C_RED, lw=1.5,
             ls='--', alpha=0.6)
clean_ax(ax_b)

_savefig(fig, 'fig9_latency_v5.png')
print("Figure 9 (Latency) saved — Cell 32 OK")



#@@ CELL 34 @@ original lines 5295-5383
# =========================================================================
# CELL 34 — RAG TOP_K Sensitivity Analysis
# =========================================================================
# How many KB passages should we feed to the LLM?
# We sweep RAG_TOP_K ∈ {1, 3, 5, 7, 10} and measure R@1 overall
# and on Hard queries specifically.

print("\n[CELL 34] RAG_TOP_K sensitivity sweep …")
topk_rows = []

for k_val in [1, 3, 5, 7, 10]:
    records_tk = []
    for qi, row in tqdm(df_test.iterrows(), total=len(df_test),
                        desc=f'  TOP_K={k_val}', leave=False):
        query  = row['Query_Norm']
        gt     = row['Monument']
        hard   = (row['Difficulty'] == 'Hard (Zero Overlap)')

        pool     = hybrid_retrieve_v5(qi, query, hard, top_n=50)
        pool     = bge_rerank(query, pool, KB_PASSAGES, k=50)
        top_ids  = pool[:k_val]
        passages = [KB_PASSAGES[j] for j in top_ids]
        ext_ctx  = build_v5_context(row, max_entities=1)
        prompt   = build_prompt(query, passages, ext_ctx,
                                row['Difficulty'])
        raw_ans  = generate_answer(prompt)
        pred_id  = match_to_kb(raw_ans, top_ids, KB_NAMES)
        ranked   = (
            [pred_id] + [j for j in pool[:TOP_K] if j != pred_id]
            if pred_id is not None else pool[:TOP_K]
        )
        met = compute_metrics(ranked, gt)
        records_tk.append({**met,
                           'Difficulty': row['Difficulty']})

    df_tk   = pd.DataFrame(records_tk)
    m, lo, hi = bootstrap_ci(df_tk['R@1'].values)
    hard_r1 = df_tk[df_tk['Difficulty'] == 'Hard (Zero Overlap)']['R@1'].mean()
    topk_rows.append({
        'RAG_TOP_K': k_val,
        'R@1'      : round(m, 4),
        'R@1_lo'   : round(lo, 4),
        'R@1_hi'   : round(hi, 4),
        'Hard R@1' : round(hard_r1, 4),
        'MRR@10'   : round(df_tk['MRR@10'].mean(), 4),
        'nDCG@10'  : round(df_tk['nDCG@10'].mean(), 4),
    })
    print(f"  TOP_K={k_val}  R@1={m:.4f}  Hard R@1={hard_r1:.4f}")

topk_df = pd.DataFrame(topk_rows)
_savecsv(topk_df, 'results_topk_sensitivity.csv', index=False)
best_k = topk_df.loc[topk_df['R@1'].idxmax(), 'RAG_TOP_K']
print(f"  Optimal RAG_TOP_K = {int(best_k)} "
      f"(R@1={topk_df.loc[topk_df['R@1'].idxmax(),'R@1']:.4f})")

# ── Figure 10: RAG TOP_K sensitivity ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
fig.suptitle(
    'RAG_TOP_K Sensitivity — GeoRAG v5.0\n'
    'Optimal number of KB passages fed to LLM',
    fontsize=13, fontweight='bold', color=C_NAVY,
)
for ax_i, metric in enumerate(['R@1', 'Hard R@1']):
    ax   = axes[ax_i]
    vals = topk_df[metric].values
    ax.plot(topk_df['RAG_TOP_K'], vals, 'o-',
            color=C_LIME, lw=2.5, ms=9, zorder=5)
    if metric == 'R@1':
        ax.fill_between(topk_df['RAG_TOP_K'],
                        topk_df['R@1_lo'], topk_df['R@1_hi'],
                        alpha=0.15, color=C_LIME)
    bk = topk_df.loc[topk_df[metric].idxmax(), 'RAG_TOP_K']
    bv = topk_df[metric].max()
    ax.axvline(bk, color=C_GOLD, lw=2, ls='--',
               label=f'Optimal k={int(bk)} ({metric}={bv:.4f})')
    for k, v in zip(topk_df['RAG_TOP_K'], vals):
        ax.text(k, v + 0.003, f'{v:.3f}',
                ha='center', fontsize=8.5, fontweight='bold')
    ax.set_xlabel('RAG_TOP_K (passages fed to LLM)')
    ax.set_ylabel(metric)
    ax.set_title(metric, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xticks(topk_df['RAG_TOP_K'].tolist())
    clean_ax(ax)

_savefig(fig, 'fig10_topk_sensitivity_v5.png')
print("Figure 10 (TOP_K sensitivity) saved — Cell 34 OK")


