"""Run-time environment: output folder, resource diagnostics, dependency install, HF login, spaCy models.

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL header @@ original lines 1-62
# =============================================================================
# GeoRAG-CA  v5.0 — Enhanced RAG Pipeline
# Target: Q1 Journal  (IPM / TKDE / TOIS / Information Sciences)
#
# ARCHITECTURE — GeoRAG v5.0:
#
#   ┌──────────────────────────────────────────────────────────────┐
#   │                      GeoRAG v5.0                            │
#   │                                                              │
#   │  Query (any language)                                        │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S0] Query Intelligence                                     │
#   │       Language detect · Difficulty score · Expansion        │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S1] Hybrid Retrieval  (mE5-large + BGE-M3 + BM25 → RRF)  │
#   │       Top-50 KB candidates                                   │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S2] BGE-Reranker-v2-M3                                    │
#   │       Cross-encoder reranking → Top-10                      │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S3] Multi-source Knowledge Augmentation                   │
#   │       Wikipedia · Wikidata · GeoNames · OSM Nominatim       │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S4] Evidence Fusion                                        │
#   │       Weighted source merge · Conflict resolution           │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S5] LLM Generation  (Llama-3-8B-Instruct)                │
#   │       Difficulty-aware geographic prompt → answer            │
#   │       │                                                      │
#   │       ▼                                                      │
#   │  [S6] Entity Resolution                                      │
#   │       Fuzzy KB-ID match · Fallback to retrieval rank        │
#   └──────────────────────────────────────────────────────────────┘
#
# Baselines (carried over from v4.0, zero changes):
#   TF-IDF, BM25, BGE-M3 Sparse, BGE-M3 Dense, BGE-M3 ColBERT,
#   LaBSE, mE5-large, Translate→Retrieve, GeoRAG+CE,
#   GeoRAG-KB (RAG, no Wiki), GeoRAG-Wiki (RAG + Wiki), GeoRAG v4.0
#
# New in v5.0 vs v4.0:
#   · mE5-large replaces BGE-M3 Dense as primary retriever
#   · BGE-Reranker-v2-M3 replaces multilingual CE
#   · Query expansion for Hard regime
#   · Wikidata + GeoNames + Nominatim augmentation (was Wiki-only)
#   · Llama-3-8B replaces Mistral-7B
#   · Full statistical suite: Wilcoxon, McNemar, Cohen d, bootstrap CI
#   · GeoTag layer: Google-Maps-style geocoding output (ROOFTOP /
#     GEOMETRIC_CENTER / APPROXIMATE), plus codes, dynamic viewports,
#     4-tier coordinate accuracy + reverse-geocoding validation
#   · Optional dual-source KB coordinate validation against the
#     Google Geocoding API + structured OSM Nominatim (key-gated,
#     ToS-compliant: only derived distances exported, never Google
#     coordinates)
# =============================================================================



#@@ CELL 0 @@ original lines 63-125
# =========================================================================
# CELL 0 — Output Directory & Universal Auto-Download
# =========================================================================

import os, pathlib, zipfile as _zf, mimetypes, base64

OUTPUT_DIR = pathlib.Path('GeoRAG_v5_outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def _detect_env():
    try:
        import google.colab; return 'colab'
    except ImportError: pass
    try:
        from IPython import get_ipython
        if get_ipython() is not None: return 'jupyter'
    except ImportError: pass
    return 'script'

_ENV = _detect_env()
print(f"Runtime: {_ENV.upper()} | Output: {OUTPUT_DIR.resolve()}")

def _out(name): return str(OUTPUT_DIR / name)

def auto_download(path, silent=False):
    p = pathlib.Path(path)
    if not p.exists(): print(f"  [missing] {p}"); return
    kb = p.stat().st_size / 1024
    if _ENV == 'colab':
        from google.colab import files as _cf
        _cf.download(str(p))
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

def _savefig(fig, name, dpi=300):
    import matplotlib.pyplot as plt
    p = _out(name)
    fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.show(); auto_download(p)

def _savecsv(df, name, **kw):
    p = _out(name); df.to_csv(p, **kw); auto_download(p)

def _savezip(name, files):
    zp = _out(name)
    with _zf.ZipFile(zp, 'w', _zf.ZIP_DEFLATED) as z:
        for f in files:
            fp = pathlib.Path(f)
            if fp.exists(): z.write(fp, fp.name); print(f"  + {fp.name}")
            else: print(f"  ✗ {fp.name}")
    auto_download(zp)

print("Cell 0 OK")



#@@ CELL 0B @@ original lines 126-204
# =========================================================================
# CELL 0B — Resource Diagnostics  (run every session)
# =========================================================================
# Prints the actual resource budget of THIS Colab/Jupyter session so you
# know before a long run whether it will fit. Also defines mem_report(),
# used by the heavy cells to show live RAM/VRAM headroom.
#
# This pipeline is tuned to run on FREE-TIER Colab (T4, ~13 GB RAM).
# If RAM climbs above ~85% during Cells 16-18, the memory-minimisation
# paths (ColBERT mmap in 8R, sequential model loading, per-mode split in
# Cell 18) keep peak usage under the ceiling.
# =========================================================================

import os as _os0b, shutil as _shutil0b

def _ram_stats():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.used / 1e9, vm.total / 1e9, vm.percent
    except Exception:
        return float('nan'), float('nan'), float('nan')

def _vram_stats():
    try:
        import torch as _t
        if _t.cuda.is_available():
            free, total = _t.cuda.mem_get_info()
            return (total - free) / 1e9, total / 1e9
    except Exception:
        pass
    return float('nan'), float('nan')

def mem_report(tag=''):
    """One-line live memory report. Called from heavy cells."""
    ru, rt, rp = _ram_stats()
    vu, vt = _vram_stats()
    msg = f"  [mem{(' ' + tag) if tag else ''}] RAM {ru:.1f}/{rt:.1f} GB ({rp:.0f}%)"
    if vt == vt:
        msg += f" | VRAM {vu:.1f}/{vt:.1f} GB"
    if rp == rp and rp > 85:
        msg += "  ⚠ HIGH"
    print(msg)

try:
    import torch as _t0b
    _gpu = (_t0b.cuda.get_device_name(0)
            if _t0b.cuda.is_available() else 'NONE (CPU only)')
except Exception:
    _gpu = 'unknown (torch not yet imported)'

_ru, _rt, _rp = _ram_stats()
_vu, _vt = _vram_stats()
try:
    _du = _shutil0b.disk_usage('/content' if _os0b.path.isdir('/content')
                               else '.')
    _disk = f"{_du.free / 1e9:.0f} GB free / {_du.total / 1e9:.0f} GB"
except Exception:
    _disk = 'unknown'

print("=" * 60)
print("  SESSION RESOURCE DIAGNOSTICS")
print("=" * 60)
print(f"  GPU       : {_gpu}")
if _vt == _vt:
    print(f"  VRAM      : {_vt:.1f} GB total")
print(f"  System RAM: {_rt:.1f} GB total ({_ru:.1f} used, {_rp:.0f}%)")
print(f"  Disk      : {_disk}")
print("-" * 60)
if _rt == _rt and _rt < 20:
    print("  Profile: FREE-TIER (low RAM). Memory-minimisation paths")
    print("  are active: run 8R (not 8/8B), 17M before 18, and consider")
    print("  the per-mode split in Cell 18 (RUN_ONLY_MODE) if 18 crashes.")
elif _rt == _rt:
    print("  Profile: HIGH-RAM. Full pipeline should run without splitting.")
print("=" * 60)
print("Cell 0B OK")



#@@ CELL 1 @@ original lines 205-412
# =========================================================================
# CELL 1 — Install Dependencies
# =========================================================================

import subprocess, sys, os

# ── Detect Colab and GPU availability early ───────────────────────────────
_IN_COLAB = False
try:
    import google.colab; _IN_COLAB = True
except ImportError:
    pass

import importlib, torch as _torch_check
_HAS_GPU = _torch_check.cuda.is_available()

def _pip(*pkgs):
    """Install packages quietly; skip if already importable."""
    for p in pkgs:
        # Derive importable name from pip package name
        import_name = (p.split('==')[0].split('>=')[0]
                        .replace('-', '_').lower())
        # Always attempt install for meta-packages
        try:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', '-q', p],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as e:
            print(f"  ⚠ pip install {p} failed: {e}")

# ── Issue 1: faiss — use faiss-gpu on Colab GPU, faiss-cpu otherwise ──────
# faiss-cpu and faiss-gpu conflict; installing both crashes the runtime.
# Colab A100/T4/V100 should use faiss-gpu for ~10× faster ANN search.
_faiss_pkg = 'faiss-gpu-cu12' if _HAS_GPU and _IN_COLAB else 'faiss-cpu'

# ── Issue 2: torch — already pre-installed in Colab; reinstalling breaks CUDA
# Skip torch/torchvision/torchaudio on Colab to avoid CUDA version conflicts.
_base_pkgs = [
    'sentence-transformers', 'transformers>=4.41,<5',
    'accelerate', 'bitsandbytes',
    'spacy', 'rapidfuzz', 'langdetect', 'tqdm', 'requests',
    'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn', 'scipy',
    'rank_bm25', 'statsmodels', 'FlagEmbedding',
    # Pinned: hub 1.x removed APIs that transformers/FlagEmbedding's
    # import chain still references on some version combinations.
    'huggingface_hub>=0.30,<1.0', 'SPARQLWrapper', 'geopy',
    _faiss_pkg,
]

# Only install torch outside Colab (Colab has it pre-installed correctly)
if not _IN_COLAB:
    _base_pkgs.append('torch')

_pip(*_base_pkgs)

# ── Issue 3: HuggingFace authentication — Llama-3 is a gated model ────────
# meta-llama/Meta-Llama-3-8B-Instruct requires HF token.
# We read from env var HF_TOKEN (set in Colab Secrets) or prompt once.
# This avoids hardcoding credentials anywhere in the notebook.
# ── Issue 3b: huggingface_hub version-skew guard ──────────────────────────
# Colab imports huggingface_hub at kernel startup. If the installs above
# CHANGED its version on disk, the old half-imported module in sys.modules
# collides with newly loaded submodules, producing errors like
#   ImportError: cannot import name 'reset_sessions'
#   from 'huggingface_hub.utils'
# (typically surfacing at Cell 7's sentence_transformers import).
# Two checks: (a) disk state is internally consistent in a CLEAN
# interpreter; (b) the in-kernel copy matches the on-disk version.
import importlib.metadata as _ilmd

_hub_probe = [sys.executable, '-c',
              'import huggingface_hub, transformers, sentence_transformers']
_hc = subprocess.run(_hub_probe, capture_output=True, text=True)
if _hc.returncode != 0:
    print("  ⚠ HF stack inconsistent on disk — force-reinstalling "
          "huggingface_hub …")
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                    '--force-reinstall', '--no-deps',
                    'huggingface_hub>=0.30,<1.0'],
                   check=False, capture_output=True)
    _hc = subprocess.run(_hub_probe, capture_output=True, text=True)
    if _hc.returncode != 0:
        print("  ⚠ Still inconsistent:\n" + (_hc.stderr or '')[-600:])

_hub_disk = _ilmd.version('huggingface_hub')
_hub_mem  = getattr(sys.modules.get('huggingface_hub', None),
                    '__version__', None)
if _hub_mem is not None and _hub_mem != _hub_disk:
    print('!' * 74)
    print(f"  RUNTIME RESTART REQUIRED")
    print(f"  huggingface_hub changed on disk ({_hub_mem} → {_hub_disk}) "
          f"while already imported in this kernel.")
    print(f"  Do: Runtime → Restart session, then rerun from Cell 0.")
    print(f"  (After restart, versions are already satisfied, so this "
          f"will not repeat.)")
    print('!' * 74)
    raise RuntimeError(
        "Restart the runtime (Runtime → Restart session), then rerun "
        "from Cell 0. This is a one-time restart after the version pin.")

from huggingface_hub import login as _hf_login
try:
    from huggingface_hub import get_token as _hf_get_token   # hub >= 0.23
except ImportError:
    from huggingface_hub import HfFolder as _HfFolder        # hub < 0.23
    _hf_get_token = _HfFolder.get_token

def _ensure_hf_auth():
    """
    Authenticate with HuggingFace Hub.
    Priority:
      1. HF_TOKEN environment variable  (set in Colab Secrets or shell)
      2. Already cached token           (from previous hf login)
      3. Interactive prompt             (fallback, works in Colab)
    """
    # Already logged in?
    if _hf_get_token() is not None:
        print("  HF: already authenticated")
        return True

    # Try environment variable
    token = os.environ.get('HF_TOKEN', '').strip()
    if token:
        _hf_login(token=token, add_to_git_credential=False)
        print("  HF: authenticated via HF_TOKEN env var")
        return True

    # Colab Secrets (Colab >= 2024)
    if _IN_COLAB:
        try:
            from google.colab import userdata
            token = userdata.get('HF_TOKEN')
            if token:
                _hf_login(token=token, add_to_git_credential=False)
                print("  HF: authenticated via Colab Secrets")
                return True
        except Exception:
            pass

    # Interactive prompt — only blocks if truly needed
    print("  ⚠ No HF_TOKEN found.")
    print("  To access Llama-3, set HF_TOKEN in Colab Secrets or run:")
    print("  import os; os.environ['HF_TOKEN'] = 'hf_...'")
    print("  Pipeline will fall back to Mistral-7B if Llama-3 fails.")
    return False

_hf_auth_ok = _ensure_hf_auth()

# ── Issue 4: spaCy models — download only if not already installed ─────────
# en_core_web_trf is large (~500 MB); avoid re-downloading on every run.
# xx_ent_wiki_sm is multilingual and needed for non-English GNER.
def _spacy_download(model_name: str):
    """Ensure a spaCy model is installed AND loadable. NEVER fatal —
    GNER (Cell 6) falls back trf → lg → xx automatically, so a broken
    model here must not kill Cell 1."""
    def _try_load():
        import importlib
        importlib.invalidate_caches()
        import spacy as _spacy
        _spacy.load(model_name)

    try:
        _try_load()
        print(f"  spaCy: {model_name} already installed")
        return
    except OSError:
        print(f"  spaCy: downloading {model_name} …")
        subprocess.run(
            [sys.executable, '-m', 'spacy', 'download',
             model_name, '--quiet'],
            check=False, capture_output=True,
        )
    except Exception as e:
        # Model package present but unloadable. Typical Colab case:
        # en_core_web_trf installed without its transformer plugin →
        # ValueError: "Can't find factory for 'curated_transformer'".
        # Install both plugin generations and retry once.
        print(f"  spaCy: {model_name} present but unloadable "
              f"({type(e).__name__}) — installing transformer plugins …")
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--quiet',
             'spacy-curated-transformers', 'spacy-transformers'],
            check=False, capture_output=True,
        )

    try:
        _try_load()
        print(f"  spaCy: {model_name} OK")
    except Exception as e:
        print(f"  ⚠ spaCy: {model_name} unavailable "
              f"({type(e).__name__}: {str(e)[:80]}) — GNER will fall "
              f"back to the next available model in Cell 6.")

for _m in ['en_core_web_trf', 'en_core_web_lg', 'xx_ent_wiki_sm']:
    _spacy_download(_m)

import torch
print(f"\nCell 1 OK | PyTorch {torch.__version__} | "
      f"GPU: {torch.cuda.is_available()} | "
      f"FAISS pkg: {_faiss_pkg} | "
      f"HF auth: {_hf_auth_ok}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"  {props.name}  {props.total_memory/1e9:.1f} GB VRAM")


