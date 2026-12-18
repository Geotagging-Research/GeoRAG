"""Entity resolution (fuzzy KB matching), coordinate-consistency check and the GeoTag (geocoding) layer.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 13 @@ original lines 1549-1773
# =========================================================================
# CELL 13 — Entity Extraction + Coordinate-Consistency Check  (v5.0 new)
# =========================================================================
#
# Stage 6 of GeoRAG v5.0 now has TWO sub-stages:
#
#   6a. Fuzzy KB-ID entity resolution   (same as v4.0)
#       clean_llm_output → exact match → fuzzy match (candidate pool)
#       → fuzzy match (full KB fallback)
#
#   6b. Coordinate consistency check    (NEW in v5.0)
#       Cross-validates the resolved KB_ID's lat/lon (from GeoQueryCA)
#       against the coordinates returned by Nominatim in Stage 3.
#       If the resolved candidate is geographically implausible
#       (distance > COORD_THRESH_DEG) AND a Nominatim-consistent
#       candidate exists in the top-10 retrieval pool, the pipeline
#       substitutes that candidate instead.
#
# Why this matters for publication:
#   GeoRAG v5.0 is the ONLY geographic IR system that cross-validates
#   retrieval decisions against real-world coordinates.
#   Every other RAG system treats coordinates as decorative metadata.
#   The coordinate check is a genuinely novel contribution — one paragraph
#   in Section 3 (System Design) and one row in the ablation table.
#
# Ablation:  georag_v5_nocoord  — full v5.0 minus coordinate check
#            georag_v5          — full v5.0 with  coordinate check
#   The R@1 difference between these two is the coordinate check's
#   isolated contribution (expected +0.5–2pp on ambiguous monuments).
# =========================================================================

from rapidfuzz import fuzz as _rfuzz

# ── Haversine distance (degrees shortcut; accurate enough for IR) ─────────
# 1 degree ≈ 111 km at the equator.
# COORD_THRESH_DEG = 2.0  →  ~222 km tolerance.
# Generous enough to handle coordinate noise in the dataset,
# strict enough to catch continent-level mismatches.
COORD_THRESH_DEG = 2.0

# Cache: KB_ID → (lat_dec, lon_dec) built from df_kb at runtime
_KB_COORD_CACHE: dict = {}

def _build_coord_cache():
    """Populate KB_ID → (lat, lon) from df_kb Lat_Dec / Lon_Dec columns."""
    global _KB_COORD_CACHE
    _KB_COORD_CACHE = {}
    for row in df_kb.itertuples():
        lat = getattr(row, 'Lat_Dec', None)
        lon = getattr(row, 'Lon_Dec', None)
        if lat is not None and lon is not None:
            try:
                _KB_COORD_CACHE[int(row.KB_ID)] = (float(lat), float(lon))
            except (TypeError, ValueError):
                pass
    valid = sum(1 for v in _KB_COORD_CACHE.values()
                if v[0] is not None and not math.isnan(v[0]))
    print(f"  Coord cache: {valid}/{len(df_kb)} KB entries have valid coords")

def _coord_distance(lat1, lon1, lat2, lon2) -> float:
    """Euclidean distance in degrees (fast approximation, sufficient for IR)."""
    if any(x is None or math.isnan(x)
           for x in [lat1, lon1, lat2, lon2]):
        return float('inf')
    return math.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2)

def coordinate_check(pred_id: int,
                     candidates: list,
                     nominatim_result: dict,
                     thresh_deg: float = COORD_THRESH_DEG) -> dict:
    """
    Stage 6b — Coordinate consistency check.

    Parameters
    ----------
    pred_id         : KB_ID resolved by Stage 6a (fuzzy match)
    candidates      : top-10 KB_IDs from retrieval (fallback pool)
    nominatim_result: dict returned by fetch_nominatim() in Stage 3
                      must have keys 'lat' and 'lon' (string floats)
    thresh_deg      : max allowed distance in degrees (default 2.0 ≈ 222 km)

    Returns
    -------
    dict with keys:
        final_id        : KB_ID after coordinate check (may differ from pred_id)
        coord_verified  : True  — pred_id passed coordinate check
                          False — pred_id failed; substitution attempted
        coord_dist_deg  : distance in degrees between pred_id and Nominatim
        substituted     : True if a different candidate was substituted
        sub_id          : KB_ID of substitute (None if not substituted)
        sub_dist_deg    : distance of substitute to Nominatim
        nom_lat         : Nominatim latitude used (None if unavailable)
        nom_lon         : Nominatim longitude used (None if unavailable)
    """
    result = {
        'final_id'      : pred_id,
        'coord_verified': False,
        'coord_dist_deg': float('inf'),
        'substituted'   : False,
        'sub_id'        : None,
        'sub_dist_deg'  : float('inf'),
        'nom_lat'       : None,
        'nom_lon'       : None,
    }

    # ── Parse Nominatim coordinates ───────────────────────────────────────
    try:
        nom_lat = float(nominatim_result.get('lat', ''))
        nom_lon = float(nominatim_result.get('lon', ''))
        result['nom_lat'] = nom_lat
        result['nom_lon'] = nom_lon
    except (TypeError, ValueError):
        # Nominatim returned no usable coordinates — no external evidence.
        # Genuine SKIP (not a pass), so metrics separate "no geocoder hit"
        # from "prediction passed verification".
        result['coord_verified'] = False
        result['no_evidence']    = True
        return result

    # ── Check predicted KB_ID ─────────────────────────────────────────────
    if pred_id is not None and pred_id in _KB_COORD_CACHE:
        kb_lat, kb_lon = _KB_COORD_CACHE[pred_id]
        dist = _coord_distance(kb_lat, kb_lon, nom_lat, nom_lon)
        result['coord_dist_deg'] = dist

        if dist <= thresh_deg:
            # Passes coordinate check — no substitution needed
            result['coord_verified'] = True
            return result

    # ── Coordinate check failed — search candidate pool for better match ──
    # Walk the retrieval-ranked candidates (already ordered by relevance).
    # Pick the highest-ranked candidate whose KB coordinates are within
    # thresh_deg of the Nominatim position.
    best_sub_id   = None
    best_sub_dist = float('inf')

    for j in candidates:
        if j == pred_id:
            continue
        if j not in _KB_COORD_CACHE:
            continue
        kb_lat, kb_lon = _KB_COORD_CACHE[j]
        dist = _coord_distance(kb_lat, kb_lon, nom_lat, nom_lon)
        if dist < best_sub_dist:
            best_sub_dist = dist
            best_sub_id   = j

    if best_sub_id is not None and best_sub_dist <= thresh_deg:
        # Substitute with coordinate-consistent candidate
        result['final_id']     = best_sub_id
        result['substituted']  = True
        result['sub_id']       = best_sub_id
        result['sub_dist_deg'] = best_sub_dist
    else:
        # No coordinate-consistent candidate found — keep original pred_id
        result['final_id'] = pred_id

    return result


# ── Text cleaning + fuzzy KB matching (unchanged from v4.0 logic) ─────────

NOISE_PATTERNS = [
    r'(?i)(the monument is|the location is|the answer is|it is|this is)',
    r'(?i)(based on|according to|from the|i believe|i think)',
    r'(?i)(passage\s*\d+|context|retrieved|unknown)',
    r'["\'\`]',
]

def clean_llm_output(text: str) -> str:
    text = text.strip().split('\n')[0].strip()
    text = re.sub(r'\[/?INST\]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    for pat in NOISE_PATTERNS:
        text = re.sub(pat, ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) > 60:
        text = text[:60].rsplit(' ', 1)[0]
    return text.strip()

def match_to_kb(raw_output: str, candidates: list,
                kb_names: list, thresh: int = 70):
    """
    Stage 6a — Fuzzy KB-ID entity resolution.
    1. Exact match against retrieval candidates
    2. Fuzzy match (token_set_ratio) against candidates
    3. Fuzzy match against full KB  (fallback)
    Returns KB_ID (int) or None.
    """
    clean = clean_llm_output(raw_output).lower().strip()
    if not clean or clean == 'unknown':
        return None

    # Step 1: exact
    for j in candidates:
        if kb_names[j].lower() == clean:
            return j

    # Step 2: fuzzy on candidates
    best_j, best_s = None, 0
    for j in candidates:
        s = _rfuzz.token_set_ratio(clean, kb_names[j].lower())
        if s > best_s:
            best_s = s; best_j = j
    if best_s >= thresh:
        return best_j

    # Step 3: fuzzy on full KB
    best_j, best_s = None, 0
    for j, name in enumerate(kb_names):
        s = _rfuzz.token_set_ratio(clean, name.lower())
        if s > best_s:
            best_s = s; best_j = j
    if best_s >= thresh:
        return best_j

    return None

# Build coordinate cache now that df_kb is available
_build_coord_cache()
print("Cell 13 OK — entity extraction + coordinate check ready")
print(f"  COORD_THRESH_DEG = {COORD_THRESH_DEG}  (~{COORD_THRESH_DEG*111:.0f} km)")



#@@ CELL 13D @@ original lines 2262-2501
# =========================================================================
# CELL 13D — GeoTag Engine: Google-Maps-Style Geocoding Layer  (NEW)
# =========================================================================
#
# Adds true GEOCODING / GEOTAGGING on top of the v5.0 entity pipeline.
# Output format deliberately mirrors the Google Maps Geocoding API so the
# system can be described (and compared) in industry-standard terms:
#
#   {
#     "status"            : OK | ZERO_RESULTS,
#     "formatted_address" : "Monument, City, Country",
#     "geometry": {
#        "location"       : {lat, lng},
#        "location_type"  : ROOFTOP | GEOMETRIC_CENTER | APPROXIMATE,
#        "viewport"       : {northeast, southwest}      (dynamic, per-entity)
#     },
#     "plus_code"         : Open Location Code (10-char global code),
#     "partial_match"     : True if entity resolution was non-exact,
#     "ambiguous"         : True if Stage 6c disambiguation was triggered,
#     "confidence"        : fuzzy-resolution confidence ∈ [0,1],
#     "candidates"        : ranked alternatives (the disambiguation layer)
#   }
#
# location_type semantics (direct analogue of Google Maps):
#   ROOFTOP          — KB coordinates cross-validated against OSM Nominatim
#                      (Stage 6b verified within COORD_THRESH_DEG)
#   GEOMETRIC_CENTER — KB coordinates available but not externally verified
#   APPROXIMATE      — only external (Nominatim) coordinates available
#   ZERO_RESULTS     — prediction cannot be grounded to ANY coordinate
#                      → counted as an UNGROUNDED (hallucinated) geotag
#
# Disambiguation: the "best possible option" is the output of the full
# Stage 6a→6b→6c cascade (fuzzy resolution → coordinate consistency →
# adaptive RAG disambiguation). The remaining retrieval-ranked pool is
# exposed as `candidates`, exactly as Google Maps returns multiple results
# ordered by relevance.
#
# Zero-hardcoding note: the four precision tiers (100 m / 1 km / 10 km /
# 50 km) are EVALUATION standards from the geocoding literature (street /
# district / city / region level), not tuned pipeline hyper-parameters —
# identical in role to R@1 / R@5 cut-offs. All pipeline-side quantities
# (viewport radius, confidence, ambiguity) are derived dynamically from
# the data at runtime.
# =========================================================================

# ── Geodesic distance (haversine, km) ─────────────────────────────────────
_EARTH_R_KM = 6371.0088   # IUGG mean Earth radius

def _valid_coord(x) -> bool:
    try:
        return x is not None and not math.isnan(float(x))
    except (TypeError, ValueError):
        return False

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km. Returns inf on invalid input."""
    if not all(_valid_coord(v) for v in (lat1, lon1, lat2, lon2)):
        return float('inf')
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dphi   = p2 - p1
    dlmb   = math.radians(float(lon2) - float(lon1))
    a = (math.sin(dphi / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2)
    return 2 * _EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))

# ── Standard geocoding precision tiers (evaluation constants) ─────────────
GEO_TIERS = [
    ('Street (<100 m)',  0.1),
    ('District (<1 km)', 1.0),
    ('City (<10 km)',    10.0),
    ('Region (<50 km)',  50.0),
    # Legacy geoparsing standard (100 miles ~= 161 km) -- reported for
    # direct comparability with prior toponym-resolution literature
    # (Gritta et al. 2018; CamCoder; Edinburgh Geoparser evaluations).
    ('Geoparsing (<161 km)', 161.0),
]

# Antipodal maximum geodesic distance (km). Assigned to UNGROUNDED
# predictions when computing AUC so hallucinated geotags are maximally
# penalised instead of being silently dropped from the curve.
GEO_MAX_ERR_KM = math.pi * _EARTH_R_KM

# ── Open Location Code (plus code) — minimal standard encoder ─────────────
_OLC_ALPHABET = '23456789CFGHJMPQRVWX'

def encode_pluscode(lat, lon) -> str:
    """Encode lat/lon as a 10-character Open Location Code (≈14 m cell)."""
    if not (_valid_coord(lat) and _valid_coord(lon)):
        return ''
    lat = min(max(float(lat), -90.0), 90.0)
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    if lat == 90.0:
        lat -= 1e-9                       # clip pole into top-most cell
    lat += 90.0
    lon += 180.0
    code, res = '', 20.0
    for _ in range(5):                    # 5 digit pairs → 10 characters
        di, dj = int(lat // res), int(lon // res)
        di, dj = min(di, 19), min(dj, 19)
        code  += _OLC_ALPHABET[di] + _OLC_ALPHABET[dj]
        lat   -= di * res
        lon   -= dj * res
        res   /= 20.0
    return code[:8] + '+' + code[8:]

# ── Dynamic per-entity viewport radius (Voronoi half-spacing) ─────────────
# Radius = half the distance to the nearest OTHER KB entity → the viewport
# covers exactly the region in which this entity is the unambiguous nearest
# match. Fully data-derived; no fixed zoom levels.
_KB_NN_RADIUS_KM: dict = {}

def _build_kb_nn_radius():
    """Vectorised nearest-neighbour half-distance for every KB entity."""
    global _KB_NN_RADIUS_KM
    ids  = [k for k, (la, lo) in _KB_COORD_CACHE.items()
            if _valid_coord(la) and _valid_coord(lo)]
    if len(ids) < 2:
        _KB_NN_RADIUS_KM = {}
        return
    lats = np.radians(np.array([_KB_COORD_CACHE[k][0] for k in ids]))
    lons = np.radians(np.array([_KB_COORD_CACHE[k][1] for k in ids]))
    sin_la, cos_la = np.sin(lats), np.cos(lats)
    _KB_NN_RADIUS_KM = {}
    for i, k in enumerate(ids):
        a = (np.sin((lats - lats[i]) / 2) ** 2 +
             cos_la[i] * cos_la *
             np.sin((lons - lons[i]) / 2) ** 2)
        d = 2 * _EARTH_R_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
        d[i] = np.inf
        _KB_NN_RADIUS_KM[k] = float(np.min(d)) / 2.0
    med = np.median(list(_KB_NN_RADIUS_KM.values()))
    print(f"  Viewport radii: {len(_KB_NN_RADIUS_KM)} entities | "
          f"median Voronoi half-spacing = {med:.1f} km")

def _viewport(lat, lon, radius_km) -> dict:
    """Bounding box around (lat, lon) with the given radius in km."""
    if not (_valid_coord(lat) and _valid_coord(lon)) or \
            not np.isfinite(radius_km):
        return {}
    dlat = radius_km / 111.32
    dlon = radius_km / max(1e-6, 111.32 * math.cos(math.radians(lat)))
    return {
        'northeast': {'lat': round(lat + dlat, 6),
                      'lng': round(lon + dlon, 6)},
        'southwest': {'lat': round(lat - dlat, 6),
                      'lng': round(lon - dlon, 6)},
    }

# ── Helpers for post-hoc use on saved result rows ─────────────────────────
def _parse_ids(x):
    """Top10_IDs may be a list (in-memory) or its string repr (from CSV)."""
    if isinstance(x, (list, tuple)):
        return [int(j) for j in x]
    if isinstance(x, str) and x.strip():
        return [int(t) for t in re.findall(r'\d+', x)]
    return []

def _formatted_address(kb_id) -> str:
    r = df_kb.iloc[kb_id]
    parts = [r['Monument'], r['City'], r['Country']]
    return ', '.join(p for p in parts if str(p).strip())

def geotag_record(res_row, include_candidates: int = 5) -> dict:
    """
    Build a Google-Maps-style geocoding record from one result row of
    `evaluate_georag_v5` output. Purely post-hoc — no model calls.
    """
    pred   = str(res_row.get('Pred', '') or '')
    kb_id  = MON_TO_KBID.get(pred)
    kb_la, kb_lo = _KB_COORD_CACHE.get(kb_id, (None, None)) \
        if kb_id is not None else (None, None)
    nom_la = res_row.get('Nom_Lat', None)
    nom_lo = res_row.get('Nom_Lon', None)
    has_kb  = _valid_coord(kb_la) and _valid_coord(kb_lo)
    has_nom = _valid_coord(nom_la) and _valid_coord(nom_lo)

    # location_type cascade (Google Maps analogue)
    if has_kb and bool(res_row.get('Coord_Verified', False)):
        loc_type, lat, lon = 'ROOFTOP', kb_la, kb_lo
    elif has_kb:
        loc_type, lat, lon = 'GEOMETRIC_CENTER', kb_la, kb_lo
    elif has_nom:
        loc_type, lat, lon = 'APPROXIMATE', float(nom_la), float(nom_lo)
    else:
        loc_type, lat, lon = 'ZERO_RESULTS', None, None

    # Fuzzy-resolution confidence ∈ [0,1] (dynamic, from Stage 6a)
    fz = res_row.get('Fuzzy_Score', None)
    try:
        conf = round(min(max(float(fz), 0.0), 100.0) / 100.0, 3) \
            if fz is not None and not (isinstance(fz, float)
                                       and math.isnan(fz)) else None
    except (TypeError, ValueError):
        conf = None

    # Ranked alternatives — the disambiguation candidate pool
    cands = []
    for rank, j in enumerate(_parse_ids(res_row.get('Top10_IDs', []))):
        if j == kb_id or j >= len(KB_NAMES):
            continue
        cla, clo = _KB_COORD_CACHE.get(j, (None, None))
        cands.append({
            'rank'   : rank + 1,
            'name'   : KB_NAMES[j],
            'address': _formatted_address(j),
            'lat'    : cla, 'lng': clo,
            'types'  : [str(df_kb.iloc[j]['Category'])],
        })
        if len(cands) >= include_candidates:
            break

    rec = {
        'status'           : 'OK' if loc_type != 'ZERO_RESULTS'
                              else 'ZERO_RESULTS',
        'formatted_address': _formatted_address(kb_id)
                              if kb_id is not None else pred,
        'geometry': {
            'location'     : ({'lat': round(lat, 6), 'lng': round(lon, 6)}
                              if loc_type != 'ZERO_RESULTS' else None),
            'location_type': loc_type,
            'viewport'     : (_viewport(
                                  lat, lon,
                                  _KB_NN_RADIUS_KM.get(kb_id, float('nan')))
                              if loc_type != 'ZERO_RESULTS' and
                                 kb_id is not None else {}),
        },
        'plus_code'    : encode_pluscode(lat, lon)
                          if loc_type != 'ZERO_RESULTS' else '',
        'partial_match': (conf is not None and conf < 1.0),
        'ambiguous'    : bool(res_row.get('Disambig_Triggered', False)),
        'confidence'   : conf,
        'candidates'   : cands,
    }
    return rec

_build_kb_nn_radius()
print("Cell 13D OK — GeoTag engine ready "
      "(ROOFTOP / GEOMETRIC_CENTER / APPROXIMATE, plus codes, viewports)")


