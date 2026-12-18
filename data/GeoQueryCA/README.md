# GeoQueryCA

| File | Used by | Notes |
|---|---|---|
| `GEOQUERYCA_DATASET_v1.1.csv` | the pipeline (default) and `scripts/coord_validation.py` | public GitHub release; SHA-256 `3fe343de…a8a4cf`; entity column `Landmark`; 2,001 queries, 1,904 landmarks, 82 languages, 125 countries |
| `GEOQUERYCA_DATASET_JUNE_FINAL.csv` | `--dataset june` and the October-2026 results in `results/` | entity column `Monument`; 125 country names (duplicates such as USA / United States) |

v1.1 corrects 18 coordinates (rows 531–547 had been shifted by one row), relabels one query (Lake Titicaca, previously "Havana Old City") and standardises country names. The difficulty split becomes 1,189 / 346 / 466.

The original Cell 3 reads `Monument`. For v1.1, `scripts/run_experiments.py` writes `GEOQUERYCA_DATASET_v1.1_pipeline.csv` into the working folder; it is identical except that the header `Landmark` becomes `Monument`.

Licence: CC BY 4.0.
