#!/usr/bin/env python3
# ============================================================================
# patch_pipeline_multigen.py — upgrade georag_v5_pipeline_geotag.py (v5 → v5.1)
# ----------------------------------------------------------------------------
# Adds, with exact-anchor in-place edits (backup saved first):
#   P1  Generator selection via env var  GEORAG_GENERATOR ∈
#       {llama3 | mistral | qwen25}   (default: llama3)
#   P2  NO silent fallback — load failure raises with the real error
#   P3  Unified chat-template prompting (LLM_FORMAT='chat') for BOTH the
#       main v5 prompt (identical semantics incl. difficulty hint) AND the
#       Stage-6c disambiguation prompt
#   P4  Persistent on-disk evidence cache (Wikipedia/Wikidata/GeoNames/
#       Nominatim + Stage-6b name geocodes) → one shared snapshot across
#       all generators; runs 2-3 replay it
#   P5  Per-generator result names: results_georag_v5__<gen>.csv (originals
#       untouched); RUN_ONLY_MODE settable via env GEORAG_RUN_ONLY
#   P6  ext_sleep + GEONAMES_USER overridable via env
#   P7  'Generator' provenance column in every result row
#
# Usage on mca-lab6:
#   cd ~/georag
#   python patch_pipeline_multigen.py          # patches + verifies
# ============================================================================
import re, shutil, sys, os

PIPE = 'georag_v5_pipeline_geotag.py'
assert os.path.exists(PIPE), f'{PIPE} not found — run from ~/georag'
shutil.copy(PIPE, PIPE + '.bak_pre_multigen')
src = open(PIPE, encoding='utf-8').read()
n_before = len(src)

def rep(old, new, label, count=1):
    global src
    assert src.count(old) == count, (
        f'ANCHOR MISMATCH [{label}]: found {src.count(old)} of expected '
        f'{count}. Pipeline file differs — do NOT proceed; tell Claude.')
    src = src.replace(old, new, count)
    print(f'  ✓ {label}')

# ── P1: env-driven generator selection ──────────────────────────────────────
rep("""LLM_MODEL  = 'meta-llama/Meta-Llama-3-8B-Instruct'
LLM_FORMAT = 'llama3'""",
"""_GEN_REPOS = {
    'llama3' : 'meta-llama/Meta-Llama-3-8B-Instruct',
    'mistral': 'mistralai/Mistral-7B-Instruct-v0.3',
    'qwen25' : 'Qwen/Qwen2.5-7B-Instruct',
}
GEN_TAG    = os.environ.get('GEORAG_GENERATOR', 'llama3').strip().lower()
assert GEN_TAG in _GEN_REPOS, f'GEORAG_GENERATOR must be one of {list(_GEN_REPOS)}'
LLM_MODEL  = _GEN_REPOS[GEN_TAG]
LLM_FORMAT = 'chat'   # unified: every model uses its own chat template
print(f'[multigen] generator={GEN_TAG} → {LLM_MODEL}  (LLM_FORMAT=chat)')""",
    'P1 generator env selection')

# ── P2: strict load (no silent fallback) ────────────────────────────────────
rep("""except Exception as ex:
    LLM_MODEL  = 'mistralai/Mistral-7B-Instruct-v0.3'
    LLM_FORMAT = 'mistral'
    print(f"  ⚠ Llama-3 failed ({type(ex).__name__}: {ex})")""",
"""except Exception as ex:
    raise RuntimeError(
        f'Generator load FAILED for {LLM_MODEL} — NOT falling back '
        f'(multi-generator study requires exact provenance). '
        f'For llama3, export HF_TOKEN first. '
        f'({type(ex).__name__}: {ex})') from ex
    print(f"  ⚠ unreachable ({type(ex).__name__}: {ex})")""",
    'P2 strict loader')

# ── P3a: chat-template main prompt (v5 semantics preserved) ─────────────────
rep("""def build_prompt(query, passages, context='', difficulty='Unknown'):
    \"\"\"Route to correct template based on loaded LLM.\"\"\"
    if LLM_FORMAT == 'llama3':
        return build_rag_prompt_v5(query, passages, context, difficulty)
    return build_rag_prompt_v4(query, passages, context)""",
"""def _diff_hint(difficulty):
    if difficulty.startswith('Hard'):
        return ("NOTE: This is a HARD query with zero lexical overlap. "
                "Focus exclusively on [Physical Description] cues and "
                "spatial context rather than monument name tokens.")
    if difficulty.startswith('Medium'):
        return ("NOTE: This is a MEDIUM query with partial name overlap. "
                "Match on partial name tokens and location context.")
    return ("NOTE: This is an EASY query with high lexical overlap. "
            "Direct name matching is likely sufficient.")

def build_prompt(query, passages, context='', difficulty='Unknown'):
    \"\"\"Route to correct template based on loaded LLM.\"\"\"
    if LLM_FORMAT == 'chat':
        ctx_block = '\\n\\n'.join(
            [f'Passage {i+1}:\\n{p}' for i, p in enumerate(passages)])
        ext_block = (f'\\n\\n=== External Knowledge ===\\n{context}'
                     if context.strip() else '')
        msgs = [
            {'role': 'system',
             'content': f'{SYSTEM_PROMPT}\\n\\n{_diff_hint(difficulty)}'},
            {'role': 'user',
             'content': (f'=== Retrieved Knowledge Base Passages ===\\n'
                         f'{ctx_block}{ext_block}\\n\\n'
                         f'=== Query ===\\n{query}\\n\\n'
                         f'Output the monument name only:')},
        ]
        return llm_tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
    if LLM_FORMAT == 'llama3':
        return build_rag_prompt_v5(query, passages, context, difficulty)
    return build_rag_prompt_v4(query, passages, context)""",
    'P3a chat main prompt')

# ── P3b: chat-template disambiguation prompt (identical semantics) ──────────
rep("""        # Route to correct LLM format
        if LLM_FORMAT == 'llama3':""",
"""        # Route to correct LLM format
        if LLM_FORMAT == 'chat':
            _sys = (
                f'You are a geographic entity disambiguation expert. '
                f'You will be shown a query and '
                f'{len(candidates[:self.N_DISAMBIG_CANDS])} '
                f'candidate monuments from a knowledge base. '
                f'Your task: choose the ONE candidate that best matches '
                f'the query. Use [Physical Description], '
                f'[Cultural Significance], [Nearby Landmarks], and '
                f'[Coordinates] as evidence. {instr}')
            _usr = (
                f'=== Query ===\\n{query}\\n'
                f'Language: {language}\\n'
                f'Difficulty: {difficulty}'
                f'{ext_block}\\n\\n'
                f'=== Candidates ===\\n{candidates_text}\\n\\n'
                f'Which candidate best matches the query?\\n'
                f'Output ONLY the KB_ID of the best match, nothing else.\\n'
                f'KB_ID:')
            return llm_tokenizer.apply_chat_template(
                [{'role': 'system', 'content': _sys},
                 {'role': 'user',   'content': _usr}],
                tokenize=False, add_generation_prompt=True)
        if LLM_FORMAT == 'llama3':""",
    'P3b chat disambig prompt')

# ── P4a: persistent evidence cache (S3 sources) ─────────────────────────────
rep("""NOM_CACHE       = {}
WIKI_TIMEOUT    = 4""",
"""NOM_CACHE       = {}
WIKI_TIMEOUT    = 4

# [multigen] Persistent shared evidence snapshot — all generators replay
# identical evidence bytes; API is hit only on first encounter.
import pickle as _ev_pickle, atexit as _ev_atexit
_EVCACHE_PATH = os.path.join('checkpoints', 'evidence_cache_full.pkl')
os.makedirs('checkpoints', exist_ok=True)
_EV_REGISTRY = {'WIKI': WIKI_CACHE, 'WIKIDATA': WIKIDATA_CACHE,
                'GEONAMES': GEONAMES_CACHE, 'NOM': NOM_CACHE}
if os.path.exists(_EVCACHE_PATH):
    try:
        _ev = _ev_pickle.load(open(_EVCACHE_PATH, 'rb'))
        for _k, _d in _EV_REGISTRY.items():
            _d.update(_ev.get(_k, {}))
        print(f'[multigen] evidence cache loaded: '
              + ', '.join(f'{k}={len(d)}' for k, d in _EV_REGISTRY.items()))
    except Exception as _e:
        print(f'[multigen] evidence cache load failed ({_e}) — starting fresh')

def _save_evidence_cache():
    try:
        _ev_pickle.dump({k: dict(d) for k, d in _EV_REGISTRY.items()},
                        open(_EVCACHE_PATH, 'wb'))
        print(f'[multigen] evidence cache saved → {_EVCACHE_PATH}')
    except Exception as _e:
        print(f'[multigen] evidence cache save failed: {_e}')
_ev_atexit.register(_save_evidence_cache)""",
    'P4a evidence cache S3')

# ── P4b: persist the Stage-6b name-geocode cache too ────────────────────────
rep("""_NOM_NAME_CACHE = {}""",
"""_NOM_NAME_CACHE = {}
if '_EV_REGISTRY' in globals():
    if os.path.exists(_EVCACHE_PATH):
        try:
            _NOM_NAME_CACHE.update(
                _ev_pickle.load(open(_EVCACHE_PATH, 'rb'))
                .get('NOM_NAME', {}))
        except Exception:
            pass
    _EV_REGISTRY['NOM_NAME'] = _NOM_NAME_CACHE""",
    'P4b evidence cache S6b')

# ── P5a: RUN_ONLY_MODE via env ───────────────────────────────────────────────
rep("""RUN_ONLY_MODE = globals().get('RUN_ONLY_MODE', None)""",
"""RUN_ONLY_MODE = (os.environ.get('GEORAG_RUN_ONLY', '').strip() or
                 globals().get('RUN_ONLY_MODE', None) or None)
if 'GEN_TAG' not in globals():
    GEN_TAG = ''
print(f'[multigen] RUN_ONLY_MODE={RUN_ONLY_MODE!r}  GEN_TAG={GEN_TAG!r}')""",
    'P5a env RUN_ONLY')

# ── P5b: per-generator checkpoint names inside _run_v5_mode ─────────────────
rep("""    if RUN_ONLY_MODE is not None and name != RUN_ONLY_MODE:
        # Try to restore a prior checkpoint so summary/downstream cells
        # still see it; if absent, leave a placeholder.
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{name}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):""",
"""    _ck = f'{name}__{GEN_TAG}' if GEN_TAG else name
    if RUN_ONLY_MODE is not None and name != RUN_ONLY_MODE:
        # Try to restore a prior checkpoint so summary/downstream cells
        # still see it; if absent, leave a placeholder.
        ckpt = (_os.path.join(_RESULTS_CKPT_DIR, f'results_{_ck}.csv')
                if _RESULTS_CKPT_DIR else None)
        if ckpt and _os.path.exists(ckpt):""",
    'P5b suffix + skip-restore path')

rep("""    res = _run_or_restore(name, evaluate_georag_v5, name, **_V5_MODES[name])""",
"""    res = _run_or_restore(_ck, evaluate_georag_v5, _ck, **_V5_MODES[name])""",
    'P5c run with suffixed name')

rep("""    _savecsv(res, f'results_{name}.csv', index=False)""",
"""    _savecsv(res, f'results_{_ck}.csv', index=False)""",
    'P5d save with suffixed name')

# ── P6: env-tunable sleep + GeoNames user ───────────────────────────────────
rep("""                        ext_sleep:       float = 0.5) -> pd.DataFrame:""",
"""                        ext_sleep:       float = float(
                            os.environ.get('GEORAG_EXT_SLEEP', 0.5))
                        ) -> pd.DataFrame:""",
    'P6a ext_sleep env')

rep("""GEONAMES_USER = 'demo'   # replace with your free GeoNames account username""",
"""GEONAMES_USER = os.environ.get('GEONAMES_USER', 'demo')""",
    'P6b geonames env')

# ── P7: provenance column in every result row ───────────────────────────────
rep("""            'Ext_Hit'   : bool(ext_ctx),""",
"""            'Generator' : LLM_MODEL,
            'Prompt_Fmt': LLM_FORMAT,
            'Ext_Hit'   : bool(ext_ctx),""",
    'P7 provenance columns')

open(PIPE, 'w', encoding='utf-8').write(src)
import ast
ast.parse(src)
print(f'\\nAll patches applied ({n_before} → {len(src)} chars). '
      f'Syntax OK. Backup: {PIPE}.bak_pre_multigen')
print('\\nRun matrix (one command per generator):')
print('  GEORAG_GENERATOR=qwen25  GEORAG_RUN_ONLY=georag_v5 python ' + PIPE)
print('  GEORAG_GENERATOR=llama3  GEORAG_RUN_ONLY=georag_v5 python ' + PIPE)
print('  GEORAG_GENERATOR=mistral GEORAG_RUN_ONLY=georag_v5 python ' + PIPE)
