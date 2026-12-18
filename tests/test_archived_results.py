"""The October-2026 per-query results reproduce the R@1 column of Table 2."""
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "results"
TABLE2_R1 = {
    "baselines/results_tfidf.csv": 0.210, "baselines/results_bm25.csv": 0.223,
    "baselines/results_bge_sparse.csv": 0.274, "baselines/results_bge_dense.csv": 0.568,
    "baselines/results_bge_colbert.csv": 0.612, "baselines/results_labse.csv": 0.494,
    "baselines/results_me5_large.csv": 0.641, "baselines/results_translate_ret.csv": 0.654,
    "baselines/results_georag_ce.csv": 0.606, "baselines/results_georag_rag_kb.csv": 0.682,
    "baselines/results_georag_rag_wiki.csv": 0.683, "baselines/results_georag_v4.csv": 0.650,
    "ablations/results_georag_v5_kb.csv": 0.695, "ablations/results_georag_v5_norerank.csv": 0.684,
    "ablations/results_georag_v5_nocoord.csv": 0.697,
    "ablations/results_georag_v5_nodisambig.csv": 0.697,
    "main_results/results_georag_v5.csv": 0.711,
    "baselines/results_gazetteer.csv": 0.000, "baselines/results_llm_zeroshot.csv": 0.305,
}


@pytest.mark.parametrize("f", list(TABLE2_R1))
def test_r1(f):
    d = pd.read_csv(R / f)
    assert len(d) == 2001
    assert abs(d["R@1"].mean() - TABLE2_R1[f]) <= 0.0006
