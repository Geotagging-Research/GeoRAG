# Robustness check: 4-bit Mistral on GeoQueryCA v1.1 (December 2026)

This is a complete re-run of the pipeline, 9–16 December 2026, on one RTX 3060 (12 GB). It differs from the paper's run in two ways:

| | Paper (`results/` main folders) | This run |
|---|---|---|
| Generator | Mistral-7B-Instruct-v0.3, float16 (fallback path of Cell 11) | Mistral-7B-Instruct-v0.3, 4-bit NF4 (lines 20–21 of `generation.py` set to Mistral; see `reproduction/README.md` §2) |
| Dataset | June-2026 file (135 countries) | GeoQueryCA v1.1, the public release (125 countries) |

Everything else is the original code. The run log is `run_mistral_4bit.log.gz`, which shows `LLM loaded: mistralai/Mistral-7B-Instruct-v0.3`. The environment is recorded in `analysis/reproducibility_statement.txt`.

## R@1 compared with Table 2

| System | Paper | This run | Δ (pp) |
|---|---|---|---|
| Zero-shot LLM | 0.305 | 0.301 | −0.3 |
| mE5-large | 0.641 | 0.642 | +0.0 |
| Translate→Retrieve | 0.654 | 0.655 | +0.1 |
| GeoRAG+CE | 0.606 | 0.608 | +0.2 |
| GeoRAG baseline (v4) | 0.650 | 0.643 | −0.7 |
| GeoRAG-KB | 0.682 | 0.668 | −1.3 |
| GeoRAG-Wiki | 0.683 | 0.670 | −1.3 |
| GeoRAG (KB only) | 0.695 | 0.687 | −0.7 |
| GeoRAG (−reranker) | 0.684 | 0.682 | −0.2 |
| GeoRAG (−coord) | 0.697 | 0.688 | −0.8 |
| GeoRAG (−disambig.) | 0.697 | 0.688 | −0.9 |
| **GeoRAG (Full)** | **0.711** | **0.703** | −0.8 |

For GeoRAG (Full):
- **R@5 and R@10:** 0.919 and 0.945, identical to the paper
- **MRR@10:** 0.803 (paper 0.806)
- **nDCG@10:** 0.798 (paper 0.803)

## What holds and what differs

**These conclusions hold:**
- **Ranking of systems:** zero-shot < retrieval baselines < GeoRAG baseline < GeoRAG-KB ≈ GeoRAG-Wiki < ablations < Full.
- **Full GeoRAG vs every baseline:** significantly better after Holm correction.
  - +6.15 pp over mE5 (p < 0.001)
  - +4.8 pp over Translate→Retrieve (p = 0.0004)
  - +6.0 pp over the GeoRAG baseline (p < 0.001)
- **Ablations:** every ablation is below Full, and removing the reranker costs the most (−2.1 pp).
- **Geotagging:**
  - Full GeoRAG: 77.9% within 1 km, 83.5% within 161 km, median error 0 km (paper: 78.1%, 83.0%, 0 km)
  - GeoRAG baseline: 71.2% within 1 km; mE5: 70.6%; zero-shot: 36.0%
- **Strata (Full GeoRAG):**
  - Easy / Medium / Hard: 0.858 / 0.801 / 0.614 (paper 0.861 / 0.824 / 0.620)
  - High / Mid / Low resource: 0.811 / 0.554 / 0.549 (paper 0.826 / 0.578 / 0.517)

**What differs:**
- **Ablation significance:** each ablation is significant before correction (McNemar p = 0.038–0.046) but none after Holm correction (p = 0.151). The paper reports the −reranker ablation as the only significant one (p = .031). The direction of every ablation effect is the same; their size (1.5–2.1 pp) is near the detection limit for N = 2,001.
- **TOP_K sweep (Cell 34, not reported in the paper):**

  | k | 1 | 3 | 5 | 7 | 10 |
  |---|---|---|---|---|---|
  | R@1 | 0.709 | 0.688 | 0.691 | 0.671 | 0.647 |

  More candidates in the prompt reduce R@1 beyond k = 5, but k = 1 scores higher than the k = 5 used by the pipeline.

## Files

- `per_query/`: one CSV per system, plus `geo_accuracy_summary.csv` (`scripts/posthoc/geo_accuracy.py`)
- `analysis/`:
  - main table and significance tests
  - TOP_K sweep and KB-field ablation
  - latency and qualitative examples
  - coordinate-check and disambiguation logs
  - reproducibility statement
- `figures/`: figures written by the pipeline; `figures/ppt/` holds those from `scripts/posthoc/make_ppt_figures.py` and `geo_accuracy.py`
- `run_mistral_4bit.log.gz`: full log. The only failing cell is 29 (known `KeyError: 'Bonferroni'`).
