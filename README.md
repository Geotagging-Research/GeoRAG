# GeoRAG-CA

Code, data and per-query results for

> **GeoRAG: Retrieval-Augmented Geographic Entity Resolution and Geotagging for Context-Aware Multilingual Queries Across Language Resource Levels**
> Madhusmita Sahoo, Ramakrishna M, Tanvi Banerjee

GeoRAG resolves free-form multilingual descriptions of landmarks to a knowledge-base entity and its coordinates. It is evaluated on **GeoQueryCA**: 2,001 queries, 1,904 monuments and 82 languages.

The code is the original GeoRAG v5.0 pipeline (`legacy/original_scripts/georag_v5_pipeline_geotag.py`), split into files by implementation. Every line is unchanged. `tests/test_split_integrity.py` proves this: it reassembles the files and checks the result is byte-identical to the original.

## Layout

```
GeoRAG-CA/
├── data/GeoQueryCA/                 GeoQueryCA v1.1 (GitHub release, used by default) + June file (Oct-2026 run)
├── src/georag/
│   ├── setup_env.py                 Cells 0, 0B, 1   output folder, diagnostics, installs, HF login
│   ├── config.py                    Cell 2           imports, constants, language tiers, palette
│   ├── data.py                      Cells 3, 4, 5    dataset, coordinates, KB, split, difficulty
│   ├── query_analysis.py            Cell 6           geographic NER, language detection
│   ├── retrieval.py                 Cells 7, 8, 8B, 8C, 8R, 15 (hybrid helpers)
│   │                                                 mE5 / BGE-M3 / LaBSE / sparse encoders,
│   │                                                 FAISS, BM25, TF-IDF, ColBERT, RRF
│   ├── reranking.py                 Cell 7 (reranker), 9, 15 (bge_rerank)
│   │                                                 BGE-Reranker-v2-M3, multilingual CE
│   ├── augmentation.py              Cell 10          Wikipedia, Wikidata, GeoNames, Nominatim
│   ├── generation.py                Cells 11, 12     LLM loading, prompt templates
│   ├── coordinate_verification.py   Cells 13, 13D    entity resolution, coordinate check, GeoTag layer
│   ├── disambiguation.py            Cell 13C         RAG-based disambiguation engine
│   ├── evaluation.py                Cells 14, 35D, 35E, 35F   metrics; geotagging evaluation
│   ├── pipeline.py                  Cells 15R, 16, 16B, 17, 17M, 18, 18E, 19, 32, 34   experiments
│   └── cell_order.json              original order and line range of every cell
├── scripts/
│   ├── run_experiments.py           runs all cells in the original order (the only new code)
│   ├── statistical_analysis.py      Cell 20          McNemar, Wilcoxon, Holm, Cohen's d
│   ├── reproduce_tables.py          Cells 21, 30, 33 main table, LaTeX tables, qualitative examples
│   ├── reproduce_figures.py         Cells 22–29, 35, 35B, 35C, 36   figures and analyses
│   ├── export_results.py            Cells 31, 36B, 37   ZIP export, reproducibility statement
│   ├── coord_validation.py          coordinate validation of GeoQueryCA v1.1 (§3.4, Fig. 2)
│   ├── generator_study/             generator robustness scripts, July 2026 (§5.7, Tables 3–4)
│   └── posthoc/                     original stand-alone scripts that read the saved CSVs:
│                                    make_main_table, make_table_figure, make_figures,
│                                    make_breakdown_figures, make_ppt_figures,
│                                    make_pipeline_diagram, geo_accuracy
├── results/                         per-query results of the October-2026 run (the paper)
│   ├── generator_robustness/        Table 3: full-pipeline and reduced-harness outputs per generator
│   └── robustness_4bit_v1.1/        complete re-run, 4-bit Mistral on v1.1 (December 2026)
├── figures/                         figures of the October-2026 run
├── tests/                           split integrity + archived results
├── reproduction/                    how to run; known issues
└── legacy/                          original notebook export, combined file, stale validation CSVs
```

The cells share one namespace, as in the notebook, so the files in `src/georag/` are not imported one by one. `scripts/run_experiments.py` reads `cell_order.json` and executes every cell in its original order. Tracebacks show the original line numbers.

## Reproducing the paper

```bash
conda env create -f environment.yml && conda activate georag
export HF_TOKEN=hf_...                 # fine-grained token: Mistral-7B-Instruct-v0.3 only (see below)
export GEORAG_HOME=~/georag            # working folder (default ~/georag)
python scripts/run_experiments.py --dataset june    # all cells, 0 -> 37, on the paper's dataset
```

**Read [`reproduction/README.md`](reproduction/README.md) before running.** The code behaves exactly as the original did, and two points decide whether you get the paper's numbers:

- **Language model:** Cell 11 tries Llama-3-8B-Instruct first and falls back to Mistral-7B-Instruct-v0.3 (float16) only if Llama-3 cannot be loaded. The paper's results come from that Mistral fallback, so use a Hugging Face token that can read Mistral but not Llama-3.
- **Dataset:** the paper uses the June-2026 file (`--dataset june`). Without the flag, the runner uses GeoQueryCA v1.1, the public release.

Float16 Mistral does not fit in 12 GB, so on an RTX 3060 the LLM experiments take weeks. `reproduction/README.md` §2 gives a two-line switch to 4-bit Mistral, which takes about a week. We ran that on v1.1 in December 2026: every conclusion of the paper holds, and every R@1 is within 1.4 points of Table 2 (`results/robustness_4bit_v1.1/`).

Other options:
```bash
python scripts/run_experiments.py                  # GeoQueryCA v1.1 (public release)
python scripts/run_experiments.py --to 19          # experiments only
python scripts/run_experiments.py --list           # cells and their files
```

The runner puts the dataset into `$GEORAG_HOME` and executes the cells there.
- **Dataset file:** the runner checks the checksum, and downloads v1.1 if it is missing. The original Cell 3 reads a column named `Monument`, which v1.1 calls `Landmark`, so the runner writes `GEOQUERYCA_DATASET_v1.1_pipeline.csv` with only that header renamed.
- **One dataset only:** Cell 3 takes the first `GEOQUERYCA*.csv` it finds, so the runner stops if another one is in the folder.
- **Outputs** go to `$GEORAG_HOME/GeoRAG_v5_outputs`.
- **Per-system results** go to `$GEORAG_HOME/checkpoints/results`. A run that stops can be restarted with the same command: finished systems are restored, not recomputed.

After the run:
```bash
python scripts/posthoc/make_main_table.py
python scripts/posthoc/make_ppt_figures.py
python scripts/posthoc/geo_accuracy.py
python scripts/coord_validation.py          # needs GeoNames; about 2.5 h
pytest -q
```

Known issues found in auditing the code against the archived results are listed in [`reproduction/KNOWN_ISSUES.md`](reproduction/KNOWN_ISSUES.md).

## Licence

- **Code:** MIT ([`LICENSE`](LICENSE)).
- **Dataset:** CC BY 4.0.
- **Models and APIs:** each has its own licence or terms of use.

## Citation

See [`CITATION.cff`](CITATION.cff).
