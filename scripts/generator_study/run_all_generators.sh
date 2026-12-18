#!/usr/bin/env bash
# ============================================================================
# run_all_generators.sh — unattended full-pipeline matrix for mca-lab6
# ----------------------------------------------------------------------------
# Runs georag_v5 (full pipeline) for every generator that is not yet
# complete, sequentially, with logging, one retry on failure, and an
# automatic final comparison. Safe to re-run any time: completed
# generators are skipped by checking their result CSVs (2001 rows).
#
# Setup (once):
#   echo 'hf_YOURTOKEN' > ~/.hf_token && chmod 600 ~/.hf_token
#   chmod +x run_all_generators.sh
#
# Launch (survives logout — no screen needed):
#   nohup ./run_all_generators.sh > logs/orchestrator.log 2>&1 &
#
# Watch progress later:
#   tail -f logs/orchestrator.log        (or logs/run_<gen>_*.log)
# ============================================================================
set -u
cd "$(dirname "$0")"

GENERATORS=("llama3" "mistral" "qwen25")   # qwen25 last: already done → skipped
PIPE="georag_v5_pipeline_geotag.py"
RESULTS_DIR="checkpoints/results"
LOGDIR="logs"; mkdir -p "$LOGDIR"
STAMP() { date '+%Y-%m-%d %H:%M:%S'; }
say()   { echo "[$(STAMP)] $*"; }

# ── conda env (non-interactive shells don't auto-load conda) ────────────────
source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null || \
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate georag || { say "FATAL: cannot activate conda env 'georag'"; exit 1; }

# ── HF token from protected file (never hardcode in scripts) ────────────────
if [[ -f "$HOME/.hf_token" ]]; then
    export HF_TOKEN="$(tr -d '[:space:]' < "$HOME/.hf_token")"
    say "HF_TOKEN loaded from ~/.hf_token"
else
    say "WARN: ~/.hf_token not found — llama3 will fail to load (gated)."
fi

# ── GPU guard: refuse to burn days on CPU ───────────────────────────────────
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    say "FATAL: CUDA not available in env 'georag'. Check nvidia-smi / reboot."
    exit 1
fi
say "GPU OK: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"

# ── keep the box awake for the duration (best-effort) ───────────────────────
INHIBIT=""
: # systemd-inhibit removed (killed runs under nohup)
INHIBIT=""  # disabled

complete() {  # complete <gen> → 0 if results CSV exists with 2001 data rows
    local f="$RESULTS_DIR/results_georag_v5__$1.csv"
    [[ -f "$f" ]] && [[ "$(($(wc -l < "$f") - 1))" -ge 2001 ]]
}

run_gen() {   # run_gen <gen> → runs one generator, returns its exit code
    local gen="$1"
    local log="$LOGDIR/run_${gen}_$(date +%Y%m%d_%H%M%S).log"
    say "── starting generator: $gen   (log: $log)"
    GEORAG_GENERATOR="$gen" GEORAG_RUN_ONLY="georag_v5" GEORAG_EXT_SLEEP=0 \
        $INHIBIT python "$PIPE" > "$log" 2>&1
    local rc=$?
    # SystemExit(0) after single-mode completion → rc 0. Anything else failed.
    say "── generator $gen finished with exit code $rc"
    return $rc
}

say "=========== GeoRAG multi-generator orchestrator start ==========="
for gen in "${GENERATORS[@]}"; do
    if complete "$gen"; then
        say "SKIP $gen — results_georag_v5__$gen.csv already complete (2001 rows)"
        continue
    fi
    if run_gen "$gen"; then
        complete "$gen" && say "OK   $gen — result verified (2001 rows)" \
                        || say "WARN $gen — exit 0 but CSV incomplete?!"
    else
        say "RETRY $gen once after 60 s cooldown…"
        sleep 60
        if run_gen "$gen" && complete "$gen"; then
            say "OK   $gen — succeeded on retry"
        else
            say "FAIL $gen — giving up after retry; see its log. Continuing."
        fi
    fi
done

# ── final comparison (only if all three are complete) ───────────────────────
if complete llama3 && complete mistral && complete qwen25; then
    say "All three complete — writing full_pipeline_comparison.txt"
    python3 - << 'EOF' > full_pipeline_comparison.txt 2>&1
import numpy as np, pandas as pd
from scipy import stats

R = {g: pd.read_csv(f'checkpoints/results/results_georag_v5__{g}.csv')
     for g in ('qwen25', 'llama3', 'mistral')}
def bci(v, n=2000, seed=42):
    rng = np.random.default_rng(seed); v = np.asarray(v)
    m = [v[rng.integers(0,len(v),len(v))].mean() for _ in range(n)]
    return np.percentile(m,2.5), np.percentile(m,97.5)
def mcn(a, b):
    a, b = np.asarray(a,int), np.asarray(b,int)
    n01 = int(((a==1)&(b==0)).sum()); n10 = int(((a==0)&(b==1)).sum())
    p = min(1.0, 2*stats.binom.cdf(min(n01,n10), n01+n10, .5)) if n01+n10 else 1.0
    return n01, n10, p

print('=== FULL-PIPELINE GENERATOR COMPARISON (shared evidence snapshot) ===')
for g, d in R.items():
    lo, hi = bci(d['R@1'].values)
    print(f"{d['Generator'].iloc[0]:42s} R@1={d['R@1'].mean():.4f} "
          f"[{lo:.3f},{hi:.3f}]  R@5={d['R@5'].mean():.4f} "
          f"R@10={d['R@10'].mean():.4f}  MRR@10={d['MRR@10'].mean():.4f}")
print('\nPairwise McNemar (exactly paired: same retrieval, same evidence):')
gens = list(R)
for i in range(len(gens)):
    for j in range(i+1, len(gens)):
        n01, n10, p = mcn(R[gens[i]]['R@1'], R[gens[j]]['R@1'])
        print(f'  {gens[i]:8s} vs {gens[j]:8s}: n01={n01:4d} n10={n10:4d} p={p:.2e}')
print('\nBy tier (R@1):')
t = pd.DataFrame({g: R[g].groupby('Tier')['R@1'].mean() for g in R}).round(4)
print(t.to_string())
print('\nBy difficulty (R@1):')
t = pd.DataFrame({g: R[g].groupby('Difficulty')['R@1'].mean() for g in R}).round(4)
print(t.to_string())
print('\nPipeline health per run:')
for g, d in R.items():
    print(f"  {g:8s} ext={d['Ext_Hit'].mean():.1%} "
          f"coordVerified={d['Coord_Verified'].fillna(False).mean():.1%} "
          f"disambig={d['Disambig_Triggered'].mean():.1%} "
          f"changed={int(d['Disambig_Changed'].sum())}")
EOF
    say "Comparison written. Orchestrator done."
else
    say "Not all generators complete — comparison skipped. Re-run me to resume."
fi
say "=========== orchestrator end ==========="
