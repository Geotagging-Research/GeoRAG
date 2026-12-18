"""LLM loading and prompt templates (grounded generation).

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 11 @@ original lines 1342-1453
# =========================================================================
# CELL 11 — LLM Loading (Llama-3-8B-Instruct)
# =========================================================================
# v5.0 upgrades from Mistral-7B to Llama-3-8B-Instruct.
# Both share the same generate_answer() interface so baseline prompts
# (v4.0 variants) continue to work unchanged.

from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          BitsAndBytesConfig, pipeline as hf_pipeline)

LLM_MODEL  = 'meta-llama/Meta-Llama-3-8B-Instruct'
LLM_FORMAT = 'llama3'

# ── VRAM pre-check before loading LLM ────────────────────────────────────
# Llama-3-8B in 4-bit NF4 needs ~5.5 GB on GPU.
# If VRAM remaining is under 5 GB, warn but continue — 4-bit will fit
# as long as mE5/BGE/LaBSE have been offloaded (Cells 8, 8B).
_vram_free_gb = 0.0
if torch.cuda.is_available():
    _vram_free_gb = (torch.cuda.get_device_properties(0).total_memory
                     - torch.cuda.memory_allocated()) / 1e9
    print(f"[VRAM free before LLM: {_vram_free_gb:.2f} GB]")
    if _vram_free_gb < 5.0:
        print("  ⚠ Less than 5 GB free — ensure Cells 8 and 8B have run "
              "(they offload mE5/BGE/LaBSE to CPU)")

# ── Reclaim encoder memory BEFORE loading the LLM ────────────────────────
# CRITICAL on the Cell-8R restore path: Cell 8's offload step never runs,
# so mE5 (~2.2 GB) and BGE-M3 (~2.3 GB) can still be resident on the GPU
# here. If VRAM is short, device_map='auto' silently spills LLM layers to
# SYSTEM RAM — the primary cause of "session crashed: all available RAM"
# around Cells 17–18. BGE-M3 and LaBSE are never needed again once the
# encodings exist (Cell 8 or 8R) → delete them outright. mE5 is still
# needed later (Cells 16/19) → park it on CPU; Cell 17M frees it fully.
import gc as _gc
for _dead in ('bgem3', 'labse_model'):
    if _dead in globals() and globals()[_dead] is not None:
        globals()[_dead] = None
        print(f"  freed: {_dead} (not needed after encodings exist)")
if globals().get('me5_model') is not None:
    try:
        me5_model.to('cpu')
        print("  me5_model → CPU (still needed by Cells 16/19)")
    except Exception:
        pass
_gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"[VRAM after encoder reclaim: {_vram_used_gb():.2f} GB used]")
    if 'mem_report' in globals(): mem_report('after encoder reclaim')

# ── Get HF token for gated model access ───────────────────────────────────
_hf_token = (os.environ.get('HF_TOKEN', '').strip() or
             _hf_get_token() or None)

print(f"Loading LLM: {LLM_MODEL} …")
try:
    if DEVICE == 'cuda':
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4',
        )
        llm_tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL, token=_hf_token)
        llm_model     = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            quantization_config=bnb_cfg,
            device_map='auto',
            token=_hf_token,
        )
    else:
        llm_tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL, torch_dtype=torch.float32, token=_hf_token)
        llm_model     = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL, torch_dtype=torch.float32, token=_hf_token)
        llm_model.to(DEVICE)

    llm_pipe = hf_pipeline(
        'text-generation',
        model=llm_model,
        tokenizer=llm_tokenizer,
        max_new_tokens=64,
        max_length=None,
        do_sample=False,
        temperature=1.0,
        device_map='auto' if DEVICE == 'cuda' else None,
    )
    print(f"LLM loaded: {LLM_MODEL}")
    if torch.cuda.is_available():
        print(f"[VRAM after LLM: {_vram_used_gb():.2f} GB]")

except Exception as ex:
    LLM_MODEL  = 'mistralai/Mistral-7B-Instruct-v0.3'
    LLM_FORMAT = 'mistral'
    print(f"  ⚠ Llama-3 failed ({type(ex).__name__}: {ex})")
    print(f"  Falling back to {LLM_MODEL} (no gating required)")
    llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    llm_model     = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL, device_map='auto',
        torch_dtype=torch.float16 if DEVICE == 'cuda' else torch.float32,
    )
    llm_pipe = hf_pipeline(
        'text-generation', model=llm_model, tokenizer=llm_tokenizer,
        max_new_tokens=64, max_length=None, do_sample=False, temperature=1.0,
    )
    print(f"Fallback LLM loaded: {LLM_MODEL}")

print("Cell 11 OK")



#@@ CELL 12 @@ original lines 1454-1548
# =========================================================================
# CELL 12 — Prompt Templates (v5.0 + v4.0 carry-over)
# =========================================================================

SYSTEM_PROMPT = (
    "You are a multilingual geographic entity resolution expert. "
    "Your task is to identify EXACTLY which geographic monument or heritage "
    "site the query describes. "
    "Use [Physical Description], [Cultural Significance], and "
    "[Nearby Landmarks] fields to match the query. "
    "Output ONLY the monument name — no explanation, no sentence."
)

# ── v4.0 Mistral / Zephyr prompt (kept unchanged for baseline) ────────────
def build_rag_prompt_v4(query, passages, wiki_context=''):
    ctx_block  = '\n\n'.join(
        [f'Passage {i+1}:\n{p}' for i, p in enumerate(passages)])
    wiki_block = (f'\n\n=== Wikipedia Context ===\n{wiki_context}'
                  if wiki_context.strip() else '')
    return (
        f'[INST] {SYSTEM_PROMPT}\n\n'
        f'=== Retrieved Knowledge Base Passages ===\n'
        f'{ctx_block}{wiki_block}\n\n'
        f'=== Query ===\n{query}\n\n'
        f'Using [Physical Description], [Cultural Significance], and '
        f'[Nearby Landmarks] to match the query, the monument name is:\n'
        f'Output: [/INST]'
    )

# ── v5.0 Llama-3 prompt — adds multi-source evidence + difficulty hint ────
def build_rag_prompt_v5(query, passages, multi_context='',
                         difficulty='Unknown'):
    ctx_block = '\n\n'.join(
        [f'Passage {i+1}:\n{p}' for i, p in enumerate(passages)])

    ext_block = (f'\n\n=== External Knowledge ===\n{multi_context}'
                 if multi_context.strip() else '')

    # Difficulty-aware instruction
    if difficulty.startswith('Hard'):
        diff_hint = (
            "NOTE: This is a HARD query with zero lexical overlap. "
            "Focus exclusively on [Physical Description] cues and "
            "spatial context rather than monument name tokens.")
    elif difficulty.startswith('Medium'):
        diff_hint = (
            "NOTE: This is a MEDIUM query with partial name overlap. "
            "Match on partial name tokens and location context.")
    else:
        diff_hint = (
            "NOTE: This is an EASY query with high lexical overlap. "
            "Direct name matching is likely sufficient.")

    return (
        f'<|begin_of_text|>'
        f'<|start_header_id|>system<|end_header_id|>\n'
        f'{SYSTEM_PROMPT}\n\n{diff_hint}'
        f'<|eot_id|>'
        f'<|start_header_id|>user<|end_header_id|>\n'
        f'=== Retrieved Knowledge Base Passages ===\n'
        f'{ctx_block}{ext_block}\n\n'
        f'=== Query ===\n{query}\n\n'
        f'Output the monument name only:'
        f'<|eot_id|>'
        f'<|start_header_id|>assistant<|end_header_id|>\n'
    )

def build_prompt(query, passages, context='', difficulty='Unknown'):
    """Route to correct template based on loaded LLM."""
    if LLM_FORMAT == 'llama3':
        return build_rag_prompt_v5(query, passages, context, difficulty)
    return build_rag_prompt_v4(query, passages, context)

def generate_answer(prompt: str) -> str:
    """Model-agnostic generation; extracts only newly generated tokens."""
    try:
        result = llm_pipe(prompt, pad_token_id=llm_tokenizer.eos_token_id)
        full   = result[0]['generated_text']
        if '<|start_header_id|>assistant<|end_header_id|>' in full:
            answer = full.split(
                '<|start_header_id|>assistant<|end_header_id|>')[-1]
        elif '[/INST]' in full:
            answer = full.split('[/INST]')[-1]
        elif 'Output:' in full:
            answer = full.split('Output:')[-1]
        else:
            answer = full[len(prompt):]
        return answer.strip().split('\n')[0].strip()
    except Exception:
        return ''

print(f"Prompt templates ready | LLM format: {LLM_FORMAT}")
print("Cell 12 OK")


