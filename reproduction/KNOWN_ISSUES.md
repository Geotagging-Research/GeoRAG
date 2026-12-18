# Known issues (audit of the October-2026 run, 1 Dec 2026)

These were found by checking the original code against the archived per-query results in `results/`. The code in this repository is unchanged, so every issue below still applies.

## Numbers that do reproduce

Table 2 of the manuscript is reproduced exactly by the CSVs in `results/` (all 17 rows, all metrics; `tests/test_archived_results.py`). So are:
- the difficulty and tier strata (0.861 / 0.824 / 0.620; 0.826 / 0.578 / 0.517)
- the McNemar/Holm p-values (vs mE5 and vs Translate→Retrieve p < 0.001; −reranker p = .031, Holm-adjusted over 18 comparisons)
- the geotagging summary (78.1% within 1 km, 83.0% within 161 km)

## 1. Coordinate verification never ran (Cell 3, `parse_coord`)

`if not isinstance(raw, str): return None`. Latitude and Longitude are floats in the CSV, so every KB coordinate is None and `_KB_COORD_CACHE` is empty. In `results_georag_v5.csv`:
- `Coord_Verified` is never True.
- `Coord_Substituted` is never True.
- `Coord_Dist_Deg` is infinite for all 1,984 checked queries.

As a result, T3 fired on every query that reached the check, and disambiguation ran on all 2,001 queries.

## 2. Ablations are cumulative (Cell 18, `_V5_MODES`)

"−reranker", "−coord" and "KB only" also set `use_disambig=False` (and `use_coord_check=False`). Isolated effects, from matched pairs of the archived runs:

| Component | Δ R@1 | McNemar p |
|---|---|---|
| reranker | 1.25 pp | 0.19 |
| external sources | 0.20 pp | 0.69 |
| coordinate check | 0.00 pp | – |
| disambiguation | 1.45 pp | 0.053 |

The −2.70 pp reported for the reranker is reranker plus disambiguation removed together. "−coord" and "−disambig." are identical because both lack disambiguation.

## 3. Ground-truth difficulty used at inference (Cells 5, 16–19)

`hard = row['Difficulty']` is the overlap with the ground-truth KB entry. It decides:
- whether BM25 is skipped
- which HARD/MEDIUM/EASY hint goes into the prompt
- whether trigger T4 fires

Section 4.1 of the paper says difficulty is estimated from the retrieved candidates.

## 4. nDCG@10 (Cell 14)

`ndcg_score(np.sort(rel)[:, ::-1], rel)` with one relevant item returns 1.0 at rank 1 and 0.3937 at every rank from 2 to 10, which is why nDCG < MRR in Table 2. Standard nDCG@10 (1/log2(rank+1)) gives:
- GeoRAG (Full): 0.841 (paper 0.803)
- mE5-large: 0.782 (paper 0.749)
- GeoRAG (baseline): 0.765 (paper 0.738)

MAP@10 equals MRR@10, because each query has only one relevant item.

## 5. Methods in the paper that the code does not perform

| Paper | Code |
|---|---|
| §4.1 query expansion for Hard queries | not implemented; BM25 is skipped instead |
| §4.4 evidence fetched for each top-5 candidate | evidence for ≤2 place names extracted from the query |
| §4.5 source-weighted fusion, coordinate clustering | plain concatenation (`fused_context = ext_ctx`) |
| §4.7 fuzzy match vs top-10; geodesic check vs fused consensus | top-5, then full KB; Euclidean 2° vs Nominatim geocode of the predicted name |
| §5.1 reranking on top-10 | top-50 |
| §5.2 Translate→Retrieve | `"[<lang> geographic query] "` prefix + mE5; no translation |
| GeoNames as a source | `GEONAMES_USER = 'demo'` (rate-limited) |
| Gazetteer baseline | 0 / 2,001 hits; the hit rate is printed but not reported |

## 6. Geotagging accuracy (Fig. 9, `posthoc/geo_accuracy.py`)

Predicted and true coordinates both come from the KB, so a correct entity is always 0 km away, and Acc@1km ≈ R@1. The script also matches names without stripping whitespace: 6 monuments with trailing spaces are unresolved. With stripping, the figures are 78.2% within 1 km and 83.1% within 161 km.

## 7. Not in the archive

- **Fig. 2 / §3.4:** `validate_coords.py` was an empty file. `legacy/stale_coord_validation/` gives 1,221 / 64.1% / 0.78 km, not the paper's 1,026 / 53.9% / 1.10 km. `scripts/coord_validation.py` (v3) validates v1.1, which is a different dataset version.
- **Generator robustness (§5.7, Tables 3–4, Fig. 10):** the July-2026 scripts are in `scripts/generator_study/`, and the outputs of both protocols are in `results/generator_robustness/`. Both columns of Table 3 reproduce exactly.

## 8. Dataset

- **Version mismatch:** the experiments use the June file, while the public release is v1.1. v1.1:
  - fixes 18 shifted coordinates and one mislabelled query
  - standardises country names, giving 125 countries, not 135
  - shifts the difficulty split to 1,189 / 346 / 466
- **Near-duplicate entities:** 175 pairs of KB entities share a name and lie within 2 km of each other (e.g. Sun Temple / Konark Sun Temple, Louvre / Louvre Museum). 313 queries (15.6%) have such an answer, and predicting the twin is scored as wrong.

## 9. Behaviour to be aware of

- **Language model:** Cell 11 loads Llama-3 if it can and only falls back to Mistral (see `reproduction/README.md` §1). A full run with Llama-3 (2 December 2026) gives results that do not match the paper. The prompts of the zero-shot, GeoRAG-KB, -Wiki and baseline systems are written in Mistral's `[INST]` format, so Llama-3 returned `[/INST` fragments or blanks for them (zero-shot R@1 0.000), and GeoRAG (Full) scored below its own ablations.
- **Cell 29:** fails with `KeyError: 'Bonferroni'`.
- **Cell 36B:** writes "Bootstrap CI iterations: 1000" and "Bonferroni / t-test", but the code uses 2,000 resamples, Holm and McNemar.
- **Disambiguation:** in a 20-query smoke test on mca-lab6 (refactored test harness, shared prompt, not this code), the forced-choice step changed correct answers to wrong ones for Llama-3 (0.80 → 0.50), Mistral (0.55 → 0.45) and Qwen2.5 (0.80 → 0.75).

## 10. Table 4 mixes two prompt protocols

Table 4 compares Mistral and Qwen2.5 on the Hard and Low-resource strata, but its two columns come from different setups:
- **Qwen2.5 column (0.656 / 0.557):** from `results_georag_v5__qwen25.csv`, which uses the shared chat-template prompt.
- **Mistral column (0.620 / 0.517):** from the main Table 2 run, which uses Mistral's native prompt.

With the shared prompt for both (`results_georag_v5__mistral.csv`), Mistral scores 0.551 (Hard) and 0.488 (Low-resource). The gains are then +10.4 and +6.9 pp, not +3.6 and +4.0 pp. See `scripts/generator_study/README.md`.

## 11. Observations from the December-2026 re-run

These come from `results/robustness_4bit_v1.1/`: 4-bit Mistral on GeoQueryCA v1.1.

- **Ablation significance.** The direction of every ablation effect matches the paper. Each is significant before correction (McNemar p = 0.038–0.046), but none after Holm correction (p = 0.151). The paper reports −reranker as significant (p = .031). Ablation effects of 1.5–2.1 pp are near the detection limit for N = 2,001.
- **TOP_K.** The sweep (Cell 34, not in the paper) gives R@1 = 0.709 / 0.688 / 0.691 / 0.671 / 0.647 for k = 1 / 3 / 5 / 7 / 10. The pipeline uses k = 5.
