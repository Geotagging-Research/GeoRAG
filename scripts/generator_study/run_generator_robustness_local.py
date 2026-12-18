#!/usr/bin/env python3
# ============================================================================
# run_generator_robustness_local.py — for mca-lab6 (~/georag)
# ----------------------------------------------------------------------------
# Answers reviewer point 1 ("only Mistral"): swaps the S5 generator over the
# EXACT frozen retrieval of the published run and reports paired comparisons.
#
# Design:
#   * Frozen S0–S2: Top10_IDs are read from results_georag_v5.csv — the
#     bitwise-identical reranked candidates of the published run. No
#     retrieval stack, no FAISS, no encoders needed.
#   * Evidence: the KB passages of the top-5 candidates (declared as the
#     "KB-evidence generator study" in the paper — evidence identical across
#     generators by construction; external APIs deliberately excluded to
#     avoid evidence drift).
#   * Generators: Qwen2.5-7B-Instruct (UNGATED — no HF token needed),
#     Mistral-7B-v0.3 (already cached on this machine, 14 GB),
#     Llama-3-8B (optional; runs only if HF_TOKEN is set + licence accepted).
#   * Prompting: tokenizer.apply_chat_template for every model — the
#     semantic prompt is byte-identical; only chat delimiters differ.
#   * S6a resolution: identical fuzzy match to KB names (as the pipeline).
#   * Resumable: checkpoints every 100 queries; re-run to continue.
#
# Usage:
#   cd ~/georag && conda activate georag
#   pip install -q transformers accelerate bitsandbytes rapidfuzz
#   python run_generator_robustness_local.py            # all available gens
#   python run_generator_robustness_local.py qwen25     # one generator
# ============================================================================
import os, re, sys, gc, json, ast
import numpy as np, pandas as pd
from rapidfuzz import fuzz

HERE        = os.path.dirname(os.path.abspath(__file__))
CSV         = os.path.join(HERE, 'GEOQUERYCA_DATASET_JUNE_FINAL.csv')
V5_RESULTS  = os.path.join(HERE, 'checkpoints/results/results_georag_v5.csv')
OUT_DIR     = os.path.join(HERE, 'checkpoints/results')
PROMPT_VERSION = 'v5.1_chat_template_kb_evidence'

GENERATORS = {
    'qwen25':  'Qwen/Qwen2.5-7B-Instruct',          # ungated
    'mistral': 'mistralai/Mistral-7B-Instruct-v0.3', # cached locally
    'llama3':  'meta-llama/Meta-Llama-3-8B-Instruct',# gated (optional)
}

# ── 1. Rebuild dataset + KB (verbatim logic, pandas-3-safe) ─────────────────
df_raw = pd.read_csv(CSV, encoding='utf-8-sig')
df_raw.columns = [c.strip() for c in df_raw.columns]
for c in df_raw.columns:
    if df_raw[c].dtype == object or str(df_raw[c].dtype).startswith('str'):
        df_raw[c] = df_raw[c].fillna('').astype(str).str.strip()
df_raw['_key'] = (df_raw['Monument'] + '||' + df_raw['Query_Language']
                  + '||' + df_raw['Contextual_Query'])
df = df_raw.drop_duplicates('_key').drop(columns='_key').reset_index(drop=True)

df_test = df.reset_index(drop=True).copy()          # EVAL_ON_ALL=True path
df_test['Query_Norm'] = df_test['Contextual_Query'].apply(
    lambda t: re.sub(r'\s+', ' ', str(t).strip()))

d2 = df.copy(); d2['_ord'] = np.arange(len(d2))
d2['_pref'] = (d2['Query_Language'] != 'English').astype(int)
d2 = d2.sort_values(['Monument', '_pref', '_ord'], kind='stable')
df_kb = (d2.drop_duplicates('Monument').drop(columns=['_ord', '_pref'])
           .reset_index(drop=True))
df_kb['KB_ID'] = df_kb.index.astype(int)
MON_TO_KBID = dict(zip(df_kb['Monument'], df_kb['KB_ID']))
KB_NAMES    = df_kb['Monument'].tolist()

def build_kb_passage(r):
    parts = [f"Geographic Entity: {r['Monument']}",
             f"Type: {r['Category']}",
             f"Location: {r['City']}, {r['Country']} "
             f"({str(r.get('Region','')).strip() or 'Global'})"]
    if str(r['Disambiguation_Cues']).strip():
        parts.append(f"[Physical Description] {r['Disambiguation_Cues']}")
    if str(r['Cultural_Significance']).strip():
        parts.append(f"[Cultural Significance] {r['Cultural_Significance']}")
    if str(r['Nearby_Attractions']).strip():
        parts.append(f"[Nearby Landmarks] {r['Nearby_Attractions']}")
    return '\n'.join(parts)
KB_PASSAGES = [build_kb_passage(r) for _, r in df_kb.iterrows()]

# ── 2. Frozen retrieval from the published run + alignment check ────────────
v5 = pd.read_csv(V5_RESULTS)
assert len(v5) == len(df_test), 'row count mismatch vs published results'
assert (v5['GT'].values == df_test['Monument'].values).all(), \
    'GT sequence mismatch — wrong CSV?'
def _parse_ids(s):
    s = re.sub(r'np\.\w+\(', '', str(s)).replace(')', '')
    return [int(x) for x in ast.literal_eval(s)]
TOP10 = [_parse_ids(s) for s in v5['Top10_IDs']]

# ── FIX: adopt the ORIGINAL run's KB_ID space (from the results CSV) ──
MON_TO_KBID = dict(zip(v5['GT'], v5['GT_ID'].astype(int)))
_by_name = {r['Monument']: build_kb_passage(r) for _, r in df_kb.iterrows()}
_n = max(MON_TO_KBID.values()) + 1
KB_NAMES, KB_PASSAGES = [''] * _n, [''] * _n
for _m, _j in MON_TO_KBID.items():
    KB_NAMES[_j], KB_PASSAGES[_j] = _m, _by_name[_m]
_cov = np.mean([MON_TO_KBID[v5['GT'].iloc[i]] in TOP10[i][:10]
                for i in range(len(v5))])
print(f'Sanity: GT in frozen top-10 for {_cov:.1%} of queries (expect ~94.5%)')
assert _cov > 0.90, 'ID space still misaligned — abort, tell Claude'

print(f'Frozen retrieval loaded: {len(TOP10)} queries, '
      f'alignment 100% vs published run')

# ── 3. Prompting (identical semantics across generators) ────────────────────
SYSTEM_MSG = (
    'You are a geographic entity resolution expert. Using ONLY the evidence '
    'provided, identify which single monument the query refers to. Reply '
    'with the exact monument name from the evidence and nothing else. Use '
    '[Physical Description], [Cultural Significance], and [Nearby '
    'Landmarks] to match the query.')

def build_user_msg(query, dossiers):
    ev = '\n\n'.join(f'Passage {i+1}:\n{d}' for i, d in enumerate(dossiers))
    return (f'=== Retrieved Knowledge Base Passages ===\n{ev}\n\n'
            f'=== Query ===\n{query}\n\nMonument name:')

def resolve_to_kbid(answer, top10):
    best_j, best_s = top10[0], -1
    for j in top10:
        s = fuzz.token_set_ratio(answer.lower(), KB_NAMES[j].lower())
        if s > best_s:
            best_j, best_s = j, s
    return best_j, best_s

# ── 4. Generator loop ───────────────────────────────────────────────────────
def run_generator(tag):
    out_csv = os.path.join(OUT_DIR, f'results_genrobust_{tag}.csv')
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    start = len(done)
    if start >= len(df_test):
        print(f'[{tag}] complete ({start} rows) — delete CSV to rerun')
        return done
    print(f'[{tag}] starting at query {start}/{len(df_test)}')

    import torch
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              BitsAndBytesConfig)
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    if not torch.cuda.is_available():
        print(f'[{tag}] WARNING: no CUDA — 7B generation on CPU is '
              f'impractically slow. Aborting this generator.')
        return done
    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type='nf4')
    repo = GENERATORS[tag]
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        mdl = AutoModelForCausalLM.from_pretrained(
            repo, quantization_config=bnb, device_map='auto')
    except Exception as ex:
        print(f'[{tag}] LOAD FAILED ({type(ex).__name__}: {ex}) — skipping. '
              f'(Llama-3 needs HF_TOKEN env var + accepted licence.)')
        return done

    records = done.to_dict('records')
    for qi in range(start, len(df_test)):
        row  = df_test.iloc[qi]
        t10  = TOP10[qi]
        doss = [KB_PASSAGES[j] for j in t10[:5]]
        msgs = [{'role': 'system', 'content': SYSTEM_MSG},
                {'role': 'user',
                 'content': build_user_msg(row['Query_Norm'], doss)}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors='pt').to(mdl.device)
        with torch.no_grad():
            out = mdl.generate(ids, max_new_tokens=48, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids.shape[1]:],
                         skip_special_tokens=True).strip().split('\n')[0]
        pred_j, conf = resolve_to_kbid(ans, t10)
        gt = MON_TO_KBID[row['Monument']]
        ranked = [pred_j] + [j for j in t10 if j != pred_j]
        rank = (ranked.index(gt) + 1) if gt in ranked else 999
        records.append(dict(
            qi=qi, GT=row['Monument'], Language=row['Query_Language'],
            Difficulty=v5['Difficulty'].iloc[qi], Tier=v5['Tier'].iloc[qi],
            answer=ans[:120], pred_id=pred_j, fuzzy_conf=conf, rank=rank,
            hit1=int(rank == 1), hit5=int(rank <= 5), hit10=int(rank <= 10),
            rr=1.0/rank if rank <= 10 else 0.0,
            generator=repo, prompt_version=PROMPT_VERSION))
        if (qi + 1) % 100 == 0 or qi + 1 == len(df_test):
            pd.DataFrame(records).to_csv(out_csv, index=False)
            r1 = np.mean([r['hit1'] for r in records])
            print(f'[{tag}] {qi+1}/{len(df_test)}  running R@1={r1:.4f}')

    del mdl; gc.collect(); torch.cuda.empty_cache()
    return pd.DataFrame(records)

def bci(v, n=2000, seed=42):
    rng = np.random.default_rng(seed); v = np.asarray(v)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def mcnemar_p(a, b):
    from scipy import stats
    a, b = np.asarray(a), np.asarray(b)
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    if n01 + n10 == 0: return 1.0, n01, n10
    return (min(1.0, 2*stats.binom.cdf(min(n01, n10), n01+n10, 0.5)),
            n01, n10)

if __name__ == '__main__':
    want = sys.argv[1:] or ['qwen25', 'mistral', 'llama3']
    res = {t: run_generator(t) for t in want if t in GENERATORS}
    res = {t: d for t, d in res.items() if len(d) == len(df_test)}
    print('\n=== GENERATOR ROBUSTNESS (frozen retrieval, KB evidence) ===')
    for t, d in res.items():
        lo, hi = bci(d.hit1.values)
        print(f'{GENERATORS[t]:45s} R@1={d.hit1.mean():.4f} '
              f'[{lo:.3f},{hi:.3f}]  R@5={d.hit5.mean():.4f} '
              f'R@10={d.hit10.mean():.4f}  MRR@10={d.rr.mean():.4f}')
    tags = list(res)
    for i in range(len(tags)):
        for j in range(i+1, len(tags)):
            p, n01, n10 = mcnemar_p(res[tags[i]].hit1, res[tags[j]].hit1)
            print(f'  McNemar {tags[i]} vs {tags[j]}: '
                  f'n01={n01} n10={n10} p={p:.4f}')
    pd.DataFrame([{**{'generator': GENERATORS[t]},
                   'R@1': res[t].hit1.mean(), 'R@5': res[t].hit5.mean(),
                   'R@10': res[t].hit10.mean(), 'MRR@10': res[t].rr.mean()}
                  for t in res]).to_csv(
        os.path.join(OUT_DIR, 'generator_robustness_table.csv'), index=False)
    print(f'\nWritten: {OUT_DIR}/generator_robustness_table.csv')
    print('Send the printed table back for manuscript integration (§6.5).')
