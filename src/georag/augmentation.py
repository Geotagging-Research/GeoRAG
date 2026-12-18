"""Multi-source knowledge augmentation: Wikipedia, Wikidata, GeoNames, OSM Nominatim.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 10 @@ original lines 1159-1341
# =========================================================================
# CELL 10 — Wikipedia + Wikidata + GeoNames + Nominatim Augmentation
# =========================================================================
# v5.0 adds Wikidata, GeoNames and Nominatim on top of v4.0 Wikipedia.
# All sources are called with graceful fallback — a failed API call
# simply contributes an empty string; the pipeline never crashes.

WIKI_CACHE      = {}
WIKIDATA_CACHE  = {}
GEONAMES_CACHE  = {}
NOM_CACHE       = {}
WIKI_TIMEOUT    = 4

# ── Wikipedia (identical to v4.0) ────────────────────────────────────────
def fetch_wikipedia(entity_name: str,
                    max_chars: int = WIKI_CHARS) -> str:
    key = entity_name.strip().lower()
    if key in WIKI_CACHE: return WIKI_CACHE[key]
    try:
        encoded = urllib.parse.quote(
            entity_name.strip().replace(' ', '_'))
        url  = (f'https://en.wikipedia.org/api/rest_v1/'
                f'page/summary/{encoded}')
        req  = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0 (academic)'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data    = json.loads(resp.read().decode('utf-8'))
            extract = data.get('extract', '')[:max_chars]
            coords  = data.get('coordinates', {})
            lat, lon = coords.get('lat', ''), coords.get('lon', '')
            if lat and lon:
                extract += f' [Coordinates: {lat}, {lon}]'
            WIKI_CACHE[key] = extract
            return extract
    except Exception:
        WIKI_CACHE[key] = ''
        return ''

def fetch_wikipedia_search(query: str, max_chars: int = WIKI_CHARS) -> str:
    try:
        params = urllib.parse.urlencode({
            'action': 'query', 'list': 'search',
            'srsearch': query[:100], 'srlimit': 1, 'format': 'json'})
        url = f'https://en.wikipedia.org/w/api.php?{params}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data    = json.loads(resp.read())
            results = data.get('query', {}).get('search', [])
            if not results: return ''
            return fetch_wikipedia(results[0]['title'], max_chars)
    except Exception:
        return ''

# ── Wikidata entity lookup ────────────────────────────────────────────────
def fetch_wikidata(entity_name: str) -> str:
    """Fetch Wikidata label + description for geographic entity."""
    key = entity_name.strip().lower()
    if key in WIKIDATA_CACHE: return WIKIDATA_CACHE[key]
    try:
        params = urllib.parse.urlencode({
            'action': 'wbsearchentities', 'search': entity_name,
            'language': 'en', 'format': 'json', 'limit': 1})
        url = f'https://www.wikidata.org/w/api.php?{params}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data   = json.loads(resp.read())
            items  = data.get('search', [])
            if not items:
                WIKIDATA_CACHE[key] = ''
                return ''
            item   = items[0]
            result = (f"[Wikidata: {item.get('label', '')}] "
                      f"{item.get('description', '')}")
            WIKIDATA_CACHE[key] = result
            return result
    except Exception:
        WIKIDATA_CACHE[key] = ''
        return ''

# ── GeoNames lookup ───────────────────────────────────────────────────────
GEONAMES_USER = 'demo'   # replace with your free GeoNames account username

def fetch_geonames(entity_name: str) -> str:
    """Fetch feature type and country name from GeoNames API."""
    key = entity_name.strip().lower()
    if key in GEONAMES_CACHE: return GEONAMES_CACHE[key]
    try:
        params = urllib.parse.urlencode({
            'q': entity_name[:80], 'maxRows': 1,
            'username': GEONAMES_USER, 'type': 'json',
            'featureClass': 'S',
        })
        url  = f'http://api.geonames.org/searchJSON?{params}'
        req  = urllib.request.Request(
            url, headers={'User-Agent': 'GeoRAG-Research/5.0'})
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data  = json.loads(resp.read())
            items = data.get('geonames', [])
            if not items:
                GEONAMES_CACHE[key] = ''
                return ''
            g = items[0]
            result = (f"[GeoNames: {g.get('name','')}] "
                      f"{g.get('fclName','')} in "
                      f"{g.get('countryName','')} "
                      f"({g.get('lat','')}, {g.get('lng','')})")
            GEONAMES_CACHE[key] = result
            return result
    except Exception:
        GEONAMES_CACHE[key] = ''
        return ''

# ── OSM Nominatim ─────────────────────────────────────────────────────────
def fetch_nominatim(entity_name: str) -> str:
    """Fetch display name and type from OpenStreetMap Nominatim."""
    key = entity_name.strip().lower()
    if key in NOM_CACHE: return NOM_CACHE[key]
    try:
        params = urllib.parse.urlencode({
            'q': entity_name[:80], 'format': 'json',
            'limit': 1, 'addressdetails': 0,
        })
        url  = f'https://nominatim.openstreetmap.org/search?{params}'
        req  = urllib.request.Request(
            url,
            headers={'User-Agent': 'GeoRAG-Research/5.0 (academic)'},
        )
        with urllib.request.urlopen(req, timeout=WIKI_TIMEOUT) as resp:
            data = json.loads(resp.read())
            if not data:
                NOM_CACHE[key] = ''
                return ''
            d = data[0]
            result = (f"[Nominatim: {d.get('display_name','')[:80]}] "
                      f"type={d.get('type','')} "
                      f"({d.get('lat','')}, {d.get('lon','')})")
            NOM_CACHE[key] = result
            return result
    except Exception:
        NOM_CACHE[key] = ''
        return ''

def build_v5_context(row, max_entities: int = 3) -> str:
    """
    Build multi-source augmentation context for a query row.
    Sources tried in order: Wikipedia, Wikidata, GeoNames, Nominatim.
    Returns concatenated context string (empty if all fail).
    """
    ents = row.get('GNER', [])
    if not isinstance(ents, list): ents = []
    parts = []

    for ent in ents[:max_entities]:
        wiki = fetch_wikipedia(ent)
        if wiki:
            parts.append(f'[Wikipedia: {ent}] {wiki}')
        wd = fetch_wikidata(ent)
        if wd:
            parts.append(wd)
        gn = fetch_geonames(ent)
        if gn:
            parts.append(gn)

    # Fallback: Nominatim on first entity / raw query
    if not parts:
        fallback_target = ents[0] if ents else row['Query_Norm'][:60]
        nom = fetch_nominatim(fallback_target)
        if nom:
            parts.append(nom)
        else:
            wiki_fb = fetch_wikipedia_search(row['Query_Norm'][:60])
            if wiki_fb:
                parts.append(f'[Wikipedia search] {wiki_fb}')

    return '\n'.join(parts)

print("Multi-source augmentation module ready")
print("  Sources: Wikipedia · Wikidata · GeoNames · Nominatim")
print("Cell 10 OK")


