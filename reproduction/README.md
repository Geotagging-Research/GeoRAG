# Running the original pipeline: what to know first

The code is unchanged from the October-2026 notebook export, so it behaves exactly as it did then. Check these points before a run.

## 1. Reproducing the paper (Table 2, ablations, geotagging)

```bash
conda activate georag
cd GeoRAG-CA
export HF_TOKEN=hf_...      # fine-grained token: read access to mistralai/Mistral-7B-Instruct-v0.3 ONLY
python scripts/run_experiments.py --dataset june
```

**Use `--dataset june`.** The paper's numbers come from the June-2026 file (`data/GeoQueryCA/GEOQUERYCA_DATASET_JUNE_FINAL.csv`, 135 countries). The default, `v1.1`, is the public release.

**Use a token that cannot read Llama-3.** Cell 11 (`src/georag/generation.py`) first tries `meta-llama/Meta-Llama-3-8B-Instruct` in 4-bit. Only if that fails does it fall back to `mistralai/Mistral-7B-Instruct-v0.3` in **float16**. The paper's results come from that fallback.
- **If your Hugging Face account can read Llama-3**, the code loads Llama-3 and the results will not match the paper.
- **The fix:** create a *fine-grained* token at huggingface.co/settings/tokens. Leave every *User permissions* box unticked, in particular "Read access to contents of all public gated repos you can access". Under *Repositories permissions*, add `mistralai/Mistral-7B-Instruct-v0.3` with "Read access to contents of selected repos".
- **Check it before the run:**

```python
from huggingface_hub import auth_check
auth_check('mistralai/Mistral-7B-Instruct-v0.3')      # must pass
auth_check('meta-llama/Meta-Llama-3-8B-Instruct')     # must raise an error
```

The log then shows `⚠ Llama-3 failed (…)`, `Falling back to mistralai/Mistral-7B-Instruct-v0.3` and `Fallback LLM loaded: …`. If it shows `LLM loaded: meta-llama/…` instead, stop the run.

**Run time.** Mistral in float16 needs about 14.5 GB. On a 12 GB GPU (the RTX 3060 used for the paper), part of the model is offloaded to CPU memory. On mca-lab6 this measured 34 s per query for the zero-shot baseline. All LLM experiments together then take several weeks. A GPU with ≥ 16 GB runs it entirely on the GPU and is much faster.

## 2. Faster check: 4-bit Mistral

To check the pipeline in about a week on a 12 GB GPU, change two lines of `src/georag/generation.py`. Lines 20–21 become:

```python
LLM_MODEL  = 'mistralai/Mistral-7B-Instruct-v0.3'
LLM_FORMAT = 'mistral'
```

The model then loads in 4-bit NF4 through the main path (no fallback), with any token that can read Mistral. `tests/test_split_integrity.py` fails while this edit is in place, because the code is no longer the original.

We ran exactly this on GeoQueryCA v1.1 in December 2026. The results are in `results/robustness_4bit_v1.1/` (see its README). Every conclusion of the paper holds, and every R@1 is within 1.4 points of Table 2.

## 3. Dataset

Cell 3 looks for `GEOQUERYCA*.csv` in the working folder and reads a column named `Monument`, so the runner:
- verifies the checksum of the chosen file (`--dataset v1.1` downloads it if missing)
- for v1.1, writes `GEOQUERYCA_DATASET_v1.1_pipeline.csv` with only the header `Landmark` renamed to `Monument`
- stops if any other `GEOQUERYCA*.csv` is in the folder, because Cell 3 would pick whichever it finds first

`scripts/posthoc/geo_accuracy.py` reads the v1.1 pipeline copy by default; set `GEOQUERYCA_CSV` to use the June file.

On v1.1, expect 125 countries (not 135) and Hard / Medium / Easy = 1,189 / 346 / 466 (June: 1,188 / 346 / 467).

## 4. Restored vs. recomputed results

Cell 15R restores any `results_<system>.csv` already in `$GEORAG_HOME/checkpoints/results` instead of recomputing it. For a fresh run, use an empty `GEORAG_HOME` or move the old CSVs away first. The runner prints how many it found. The same mechanism lets a run continue after an interruption: start the same command again.

## 5. Run time and resources

Cells 16B (zero-shot), 17, 18, 19 (KB-field ablation, 5 × 2,001 queries), 32 (latency) and 34 (TOP_K sweep, 5 × 2,001) all call the LLM. Measured on one RTX 3060 with 4-bit Mistral (December 2026):

| Cells | Time |
|---|---|
| 16B zero-shot | 8.5 h |
| 17 (GeoRAG-KB, -Wiki, baseline) | ~21 h |
| 18 (Full and 4 ablations) | ~3.3 days |
| 19 (KB-field ablation) | ~1.5 days |
| 34 (TOP_K sweep) | ~1.2 days |

The whole run took 7.3 days. `--to 19` stops after the main experiments.

**GPU stability.** On mca-lab6 the RTX 3060 also drove the monitor. Under load its display engine hung (driver messages `Xid 16` / `Xid 45` in `sudo dmesg`), and the run stopped with `CUDA error: unspecified launch failure`. What helped:
- Connect the monitor to the motherboard video output (integrated graphics), so the NVIDIA GPU only computes.
- `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 150`: power cap, reset at the next reboot.
- If a run stops, reboot and start the same command again. Finished systems are restored (§4).

Do **not** switch the machine to a text-only boot target to free the GPU. With the NVIDIA driver, the text console may not be displayed at all.

## 6. Cells that fail as written

- **Cell 29 (Figure 8):** reads a `'Bonferroni'` column that Cell 20 does not create (`KeyError`). The runner reports it and continues with the next cell.
- **Cell 35F:** runs only if `GOOGLE_MAPS_API_KEY` is set. Otherwise it is skipped by design.
- **Cell 36B:** needs `setuptools<81` (for `pkg_resources`); this is pinned in `requirements.txt`.

## 7. Known issues

See `KNOWN_ISSUES.md`. They are **not** fixed here, because this version keeps the code unchanged.
