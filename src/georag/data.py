"""GeoQueryCA loading, coordinate parsing, knowledge-base construction, evaluation split and lexical-difficulty labels.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 3 @@ original lines 530-606
# =========================================================================
# CELL 3 — Load Dataset & Coordinate Parsing
# =========================================================================

_DMS = re.compile(
    r'(\d+)[°\u00b0]\s*(\d+)[\'′]\s*(\d+(?:\.\d+)?)[\"″]?\s*([NSEWnsew])')

def parse_coord(raw):
    """Convert DMS or decimal string to float degrees, or return None."""
    if not isinstance(raw, str) or not raw.strip(): return None
    try: return float(raw.strip().replace(',', '.'))
    except ValueError: pass
    m = _DMS.search(raw)
    if m:
        d, mn, s, h = (float(m.group(1)), float(m.group(2)),
                       float(m.group(3)), m.group(4).upper())
        v = d + mn/60 + s/3600
        return round(-v if h in ('S', 'W') else v, 6)
    return None

# ── Guard: re-derive _ENV if kernel was restarted and Cell 0 wasn't run ──
if '_ENV' not in dir():
    try:
        import google.colab; _ENV = 'colab'
    except ImportError:
        try:
            from IPython import get_ipython
            _ENV = 'jupyter' if get_ipython() is not None else 'script'
        except ImportError:
            _ENV = 'script'

# ── Auto-locate CSV (Colab upload / working directory) ───────────────────
import glob as _g

_uploaded_csvs = (
    _g.glob('/content/GEOQUERYCA*.csv') +
    _g.glob('/content/GeoQuery*.csv')   +
    _g.glob('/content/*.csv')           +
    _g.glob('GEOQUERYCA*.csv')          +
    _g.glob('GeoQuery*.csv')            +
    _g.glob('*.csv')
)

if _uploaded_csvs:
    _csv = _uploaded_csvs[0]
    print(f"CSV found: {_csv}")
elif _ENV == 'colab':
    from google.colab import files as _cf
    print("Upload GeoQueryCA CSV:")
    _up  = _cf.upload()
    _csv = list(_up.keys())[0]
else:
    raise FileNotFoundError(
        "Place GeoQueryCA CSV in working directory and rerun.")

df_raw = pd.read_csv(_csv, encoding='utf-8-sig')
df_raw.columns = [c.strip() for c in df_raw.columns]
for c in df_raw.select_dtypes(include='object').columns:
    df_raw[c] = df_raw[c].fillna('').astype(str).str.strip()
df_raw['Confidence_Score'] = pd.to_numeric(
    df_raw['Confidence_Score'], errors='coerce').fillna(0.96)
df_raw['Lat_Dec'] = df_raw['Latitude'].apply(parse_coord)
df_raw['Lon_Dec'] = df_raw['Longitude'].apply(parse_coord)

# Deduplicate on Monument + Language + Query combination
df_raw['_key'] = (df_raw['Monument'] + '||' +
                  df_raw['Query_Language'] + '||' +
                  df_raw['Contextual_Query'])
df = df_raw.drop_duplicates('_key').drop(columns='_key').reset_index(drop=True)

print(f"Dataset: N={len(df):,} | "
      f"{df['Monument'].nunique()} monuments | "
      f"{df['Query_Language'].nunique()} languages | "
      f"{df['Country'].nunique()} countries")
print("Cell 3 OK")



#@@ CELL 4 @@ original lines 607-685
# =========================================================================
# CELL 4 — Build KB with All Field Variants
# =========================================================================

def pick_best_row(grp):
    """Prefer English row per monument; fall back to first."""
    en = grp[grp['Query_Language'] == 'English']
    return en.iloc[0] if len(en) else grp.iloc[0]

# Version-robust: select the index of the chosen row per Monument, then
# take those rows from df directly. Avoids the pandas>=2.x groupby.apply
# behavior that drops the grouping column into the index.
_chosen_idx = []
for _mon, _grp in df.groupby('Monument', sort=False):
    _en = _grp[_grp['Query_Language'] == 'English']
    _chosen_idx.append((_en.index[0] if len(_en) else _grp.index[0]))
df_kb = df.loc[_chosen_idx].reset_index(drop=True).copy()
df_kb['KB_ID'] = df_kb.index.astype(int)

MON_TO_KBID = dict(zip(df_kb['Monument'], df_kb['KB_ID']))
KB_NAMES    = df_kb['Monument'].tolist()

# ── Full KB text for dense retrieval encoding ────────────────────────────
df_kb['KB_Full'] = df_kb.apply(lambda r: ' | '.join(filter(None, [
    r['Monument'], r['City'], r['Country'], r.get('Region', ''),
    r['Category'], r['Disambiguation_Cues'],
    r['Cultural_Significance'], r['Nearby_Attractions']])), axis=1)

# ── Structured KB passage with field labels for LLM reasoning ────────────
# Field labels are critical so the LLM can reason about each evidence type:
#   [Physical Description] → Disambiguation_Cues   (primary match signal)
#   [Cultural Significance]→ Cultural_Significance  (famous-for queries)
#   [Nearby Landmarks]     → Nearby_Attractions     (spatial anchor queries)
def build_kb_passage(r) -> str:
    parts = [
        f"Geographic Entity: {r['Monument']}",
        f"Type: {r['Category']}",
        f"Location: {r['City']}, {r['Country']} "
        f"({r.get('Region','').strip() or 'Global'})",
    ]
    if str(r['Disambiguation_Cues']).strip():
        parts.append(f"[Physical Description] {r['Disambiguation_Cues']}")
    if str(r['Cultural_Significance']).strip():
        parts.append(f"[Cultural Significance] {r['Cultural_Significance']}")
    if str(r['Nearby_Attractions']).strip():
        parts.append(f"[Nearby Landmarks] {r['Nearby_Attractions']}")
    return '\n'.join(parts)

df_kb['KB_Passage'] = df_kb.apply(build_kb_passage, axis=1)

# ── Ablation field variants ───────────────────────────────────────────────
df_kb['KB_Minimal'] = df_kb.apply(
    lambda r: f"{r['Monument']} {r['City']} {r['Country']}", axis=1)

df_kb['KB_NoDisambig'] = df_kb.apply(lambda r: ' | '.join(filter(None, [
    r['Monument'], r['City'], r['Country'], r.get('Region', ''),
    r['Category'], r['Cultural_Significance'],
    r['Nearby_Attractions']])), axis=1)

df_kb['KB_NoNearby'] = df_kb.apply(lambda r: ' | '.join(filter(None, [
    r['Monument'], r['City'], r['Country'], r.get('Region', ''),
    r['Category'], r['Disambiguation_Cues'],
    r['Cultural_Significance']])), axis=1)

df_kb['KB_NoCultural'] = df_kb.apply(lambda r: ' | '.join(filter(None, [
    r['Monument'], r['City'], r['Country'], r.get('Region', ''),
    r['Category'], r['Disambiguation_Cues'],
    r['Nearby_Attractions']])), axis=1)

KB_TEXTS    = df_kb['KB_Full'].tolist()
KB_PASSAGES = df_kb['KB_Passage'].tolist()

print(f"KB: {len(df_kb)} monuments | All in KB: "
      f"{len(df_kb) == df['Monument'].nunique()}")
print(f"KB_Full   avg: {pd.Series(KB_TEXTS).str.len().mean():.0f} chars")
print(f"KB_Passage avg: {pd.Series(KB_PASSAGES).str.len().mean():.0f} chars")
print("Cell 4 OK")



#@@ CELL 5 @@ original lines 686-751
# =========================================================================
# CELL 5 — Query-Level Train / Test Split
# =========================================================================

# ── Evaluation scope ──────────────────────────────────────────────────────
# GeoRAG is TRAINING-FREE: no component is fine-tuned on df_train, so the
# held-out split is not required to avoid leakage. Evaluating on ALL
# queries is methodologically clean and ~5x the statistical power
# (N: ~401 at 20% -> ~2001 at 100%), which is what lets small but real
# gaps over strong baselines (e.g. mE5) reach significance.
#
#   EVAL_ON_ALL = True   → df_test = all queries (recommended; max power)
#   EVAL_ON_ALL = False  → stratified held-out split of size TEST_SIZE
#                          (use if a reviewer specifically wants a split)
EVAL_ON_ALL = globals().get('EVAL_ON_ALL', True)
TEST_SIZE   = globals().get('TEST_SIZE', 0.20)

df['_strat'] = df['Region'].replace('', 'Other').fillna('Other')
rc = df['_strat'].value_counts()
df['_strat'] = df['_strat'].apply(
    lambda r: 'Other' if rc.get(r, 0) < 2 else r)

if EVAL_ON_ALL:
    df_train = df.reset_index(drop=True)          # KB uses all monuments
    df_test  = df.reset_index(drop=True)          # evaluate on everything
    print(f"  Evaluation scope: ALL queries (N={len(df_test)}) "
          f"— training-free pipeline, no leakage")
else:
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    for tr_i, te_i in sss.split(df, df['_strat']):
        df_train = df.iloc[tr_i].reset_index(drop=True)
        df_test  = df.iloc[te_i].reset_index(drop=True)
    print(f"  Evaluation scope: held-out {TEST_SIZE:.0%} split "
          f"(N={len(df_test)})")

df_test = df_test.copy()
df_test['Query_Norm'] = df_test['Contextual_Query'].apply(
    lambda t: re.sub(r'\s+', ' ', str(t).strip()))
df_test['Tier'] = df_test['Query_Language'].apply(resource_tier)

assert df_test['Monument'].isin(MON_TO_KBID).all(), "KB coverage < 100%!"

# ── Difficulty: token-level lexical overlap between query and KB text ─────
_kb_text_map = dict(zip(df_kb['Monument'], df_kb['KB_Full']))
df_test['KB_GT_text'] = df_test['Monument'].map(_kb_text_map).fillna('')

def token_overlap(q, t):
    qt = set(re.sub(r'[^\w\s]', '', q.lower()).split())
    tt = set(re.sub(r'[^\w\s]', '', t.lower()).split())
    return len(qt & tt) / len(qt) if qt else 0.0

df_test['Overlap']    = df_test.apply(
    lambda r: token_overlap(r['Query_Norm'], r['KB_GT_text']), axis=1)
df_test['Difficulty'] = df_test['Overlap'].apply(
    lambda o: 'Hard (Zero Overlap)' if o < 0.05 else
              'Medium (Partial Overlap)' if o < 0.35 else
              'Easy (High Overlap)')

print(f"Train: {len(df_train):,} | Test: {len(df_test):,} | KB: 100%")
for r in REGIME_ORDER:
    n = (df_test['Difficulty'] == r).sum()
    print(f"  {r:<35}: {n:4d} ({n/len(df_test)*100:.1f}%)")
print("Cell 5 OK")


