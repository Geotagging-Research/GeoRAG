"""Archived results of the December-2026 re-run and of the July-2026 generator study."""
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "results"

# 4-bit Mistral on GeoQueryCA v1.1 (results/robustness_4bit_v1.1/README.md)
ROBUST_R1 = {
    "llm_zeroshot": 0.3013, "me5_large": 0.6417, "translate_ret": 0.6552,
    "georag_ce": 0.6082, "georag_v4": 0.6432, "georag_rag_kb": 0.6682,
    "georag_rag_wiki": 0.6697, "georag_v5_kb": 0.6872, "georag_v5_norerank": 0.6822,
    "georag_v5_nocoord": 0.6882, "georag_v5_nodisambig": 0.6877, "georag_v5": 0.7031,
}

# Table 3, full-pipeline column
GENERATOR_R1 = {"mistral": 0.657, "llama3": 0.703, "qwen25": 0.745}


@pytest.mark.parametrize("system", list(ROBUST_R1))
def test_robustness_r1(system):
    d = pd.read_csv(R / "robustness_4bit_v1.1" / "per_query" / f"results_{system}.csv")
    assert len(d) == 2001
    assert abs(d["R@1"].mean() - ROBUST_R1[system]) <= 0.00006


def test_full_is_best_in_robustness_run():
    full = ROBUST_R1["georag_v5"]
    assert all(v < full for k, v in ROBUST_R1.items() if k != "georag_v5")


@pytest.mark.parametrize("gen", list(GENERATOR_R1))
def test_table3_full_pipeline(gen):
    d = pd.read_csv(R / "generator_robustness" / f"results_georag_v5__{gen}.csv")
    assert len(d) == 2001
    assert abs(d["R@1"].mean() - GENERATOR_R1[gen]) <= 0.0006


# Table 3, reduced-harness column
REDUCED_R1 = {"mistral": 0.653, "llama3": 0.708, "qwen25": 0.736}


@pytest.mark.parametrize("gen", list(REDUCED_R1))
def test_table3_reduced_harness(gen):
    d = pd.read_csv(R / "generator_robustness" / "reduced_harness" / f"results_genrobust_{gen}.csv")
    assert len(d) == 2001
    assert abs(d["hit1"].mean() - REDUCED_R1[gen]) <= 0.0006
