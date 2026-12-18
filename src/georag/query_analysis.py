"""Geographic NER (spaCy) and language detection of the queries.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 6 @@ original lines 752-800
# =========================================================================
# CELL 6 — GNER + Language Detection
# =========================================================================

import spacy
nlp_en = None
for _sp_model in ('en_core_web_trf', 'en_core_web_lg', 'xx_ent_wiki_sm'):
    try:
        nlp_en = spacy.load(_sp_model)
        print(f"  GNER English model: {_sp_model}")
        break
    except Exception:
        continue
if nlp_en is None:
    raise RuntimeError(
        "No spaCy model loadable — rerun Cell 1 and check its output.")
try:    nlp_xx = spacy.load('xx_ent_wiki_sm')
except: nlp_xx = None

GEO_LABELS = {'GPE', 'LOC', 'FAC', 'ORG', 'WORK_OF_ART'}

def geo_ner(text, lang='en'):
    if lang.startswith('en'):
        doc  = nlp_en(text[:512])
        ents = [e.text.strip() for e in doc.ents if e.label_ in GEO_LABELS]
        if ents: return ents
    if nlp_xx:
        doc  = nlp_xx(text[:512])
        ents = [e.text.strip() for e in doc.ents if e.label_ in GEO_LABELS]
        if ents: return ents
    return [c.strip()
            for c in re.findall(r'\b[A-Z][a-zA-Z\s\-]{2,25}\b', text)][:5]

try:
    from langdetect import detect as _det
    def detect_lang(t):
        try: return _det(str(t))
        except: return 'unk'
except ImportError:
    def detect_lang(t): return 'unk'

df_test['Det_Lang'] = df_test['Query_Norm'].progress_apply(detect_lang)
df_test['GNER']     = df_test.progress_apply(
    lambda r: geo_ner(r['Query_Norm'], r['Det_Lang']), axis=1)
df_test['N_Ents']   = df_test['GNER'].apply(len)
print(f"GNER mean entities/query: {df_test['N_Ents'].mean():.2f}")
print("Cell 6 OK")


