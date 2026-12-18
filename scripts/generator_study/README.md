# Generator robustness study (§5.7, Tables 3–4, Fig. 10)

These scripts were run on mca-lab6 in July 2026, on the June-2026 dataset. They are archived here as they were run.

| Script | What it does | Table 3 column |
|---|---|---|
| `patch_pipeline_multigen.py` | Patches a copy of the original single-file pipeline (`georag_v5_pipeline_geotag.py`, as in `legacy/original_scripts/`) into v5.1. The generator is chosen by `GEORAG_GENERATOR` = `llama3` / `mistral` / `qwen25`; there is no silent fallback; all three use a shared chat-template prompt and a shared on-disk evidence cache; each generator writes its own `results_georag_v5__<gen>.csv`. The original file is backed up first. | Full pipeline |
| `run_all_generators.sh` | Runs the patched pipeline (`GEORAG_RUN_ONLY=georag_v5`) once per generator, skips those already complete, and writes `full_pipeline_comparison.txt` with bootstrap CIs and paired McNemar tests | Full pipeline |
| `run_generator_robustness_local.py` | "Reduced harness". It freezes retrieval to the `Top10_IDs` of the published `results_georag_v5.csv`, uses KB evidence only, swaps the generator, and writes `results_genrobust_<gen>.csv` and `generator_robustness_table.csv` | Reduced harness |

All three expect to run from the working folder (`~/georag`), next to `GEOQUERYCA_DATASET_JUNE_FINAL.csv` and `checkpoints/results/`.

## Outputs archived

`results/generator_robustness/` holds the full-pipeline outputs: `results_georag_v5__{mistral,llama3,qwen25}.csv`, plus the Qwen2.5 ablations `results_georag_v5_{kb,norerank,nocoord,nodisambig}__qwen25.csv`. They give the full-pipeline column of Table 3 exactly:

| Generator | R@1 |
|---|---|
| Mistral-7B-Instruct-v0.3 | 0.657 |
| Llama-3-8B-Instruct | 0.703 |
| Qwen2.5-7B-Instruct | 0.745 |

`results/generator_robustness/reduced_harness/` holds the reduced-harness outputs: `results_genrobust_{mistral,llama3,qwen25}.csv` (one row per query; `hit1` = R@1) and `generator_robustness_table.csv`. They give the reduced-harness column of Table 3 exactly:

| Generator | R@1 |
|---|---|
| Mistral-7B-Instruct-v0.3 | 0.653 |
| Llama-3-8B-Instruct | 0.708 |
| Qwen2.5-7B-Instruct | 0.736 |

## Table 4

The like-for-like comparison uses the two archived files with the same shared prompt.

| Stratum | Mistral-7B | Qwen2.5-7B | Δ (pp) |
|---|---|---|---|
| Hard (zero overlap), n = 1,188 | 0.551 | 0.656 | +10.4 |
| Low-resource, n = 377 | 0.488 | 0.557 | +6.9 |

The Mistral column in the manuscript (0.620 / 0.517) is taken from the main Table 2 run, which uses Mistral's native prompt template, not from `results_georag_v5__mistral.csv`. See `reproduction/KNOWN_ISSUES.md` §10.
