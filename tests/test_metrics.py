"""CPU-only unit tests for answer extraction, grading, and exact paired McNemar stats."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dcm.evaluation import (
    THINK_END_ID,
    THINK_START_ID,
    answers_match,
    clean_gsm8k_gt,
    extract_boxed,
    get_think_bounds,
    normalize_ans,
)
from dcm.stats import (
    exact_mcnemar_test,
    paired_subset_mcnemar,
    summarize_completion_subsets,
    summarize_csv,
)


def test_extract_boxed_nested_braces_and_fallback() -> None:
    assert extract_boxed(r"Final answer: \boxed{42}.") == "42"
    assert extract_boxed(r"Step 1 \boxed{10}, Final \boxed{\frac{14}{3}}") == r"\frac{14}{3}"
    assert extract_boxed(r"\boxed{\left( 3, \frac{\pi}{2} \right)}") == r"\left( 3, \frac{\pi}{2} \right)"
    assert extract_boxed("No boxed tag, the answer is 1,250.5 dollars.") == "1250.5"
    assert extract_boxed("No numbers at all.") == ""


def test_clean_gsm8k_gt_and_answers_match() -> None:
    assert clean_gsm8k_gt("Step 1... \n#### 70,000") == "70000"
    assert clean_gsm8k_gt("Calc\n#### -12.5") == "-12.5"
    assert answers_match("$1,250.00", "1250")
    assert answers_match("20.00", "20")
    assert not answers_match("19", "20")


def test_normalize_ans_and_whitespace_boxed_grading() -> None:
    assert normalize_ans(r"  \left( 3, \frac{\pi}{2} \right) ") == r"\left(3,\frac{\pi}{2}\right)"
    assert normalize_ans(" 2k + 2 ") == "2k+2"

    pred_tuple = extract_boxed(r"Therefore, \boxed{\left(3, \frac{\pi}{2}\right)}.")
    assert answers_match(pred_tuple, r"\left( 3, \frac{\pi}{2} \right)")

    pred_expr = extract_boxed(r"Thus \boxed{6r^2 - 4r - 24}")
    assert answers_match(pred_expr, "6r^2-4r-24")

    pred_radical = extract_boxed(r"Distance is \boxed{3\sqrt{5}}")
    assert answers_match(pred_radical, r"3 \sqrt{5}")

    pred_interval = extract_boxed(r"\boxed{(2, 12) \cup (12, 102)}")
    assert answers_match(pred_interval, r"(2,12) \cup (12,102)")


def test_get_think_bounds() -> None:
    tokens = [10, 11, 12, THINK_END_ID, 20, 21]
    assert get_think_bounds(tokens, prompt_has_think=True) == (0, 3, True)

    tokens_with_start = [1, THINK_START_ID, 10, 11, THINK_END_ID, 20]
    assert get_think_bounds(tokens_with_start, prompt_has_think=False) == (2, 4, True)

    tokens_unfinished = [10, 11, 12]
    assert get_think_bounds(tokens_unfinished, prompt_has_think=True) == (0, 3, False)


def test_exact_mcnemar_known_tables() -> None:
    # 8 baseline-0/candidate-1 vs 0 baseline-1/candidate-0 => 2 * (0.5)^8 = 0.0078125
    a = [0] * 8 + [1] * 2
    b = [1] * 8 + [1] * 2
    res = exact_mcnemar_test(a, b, method_a="raw", method_b="dcm")
    assert res.b_wins == 8
    assert res.a_wins == 0
    assert res.p_value == pytest.approx(2 * (0.5**8), abs=1e-9)

    # Identical vectors => p = 1.0
    res_same = exact_mcnemar_test([1, 0, 1], [1, 0, 1])
    assert res_same.b_wins == 0
    assert res_same.a_wins == 0
    assert res_same.p_value == pytest.approx(1.0)


def test_exact_mcnemar_matches_verified_csv_results() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    gsm_base = pd.read_csv(results_dir / "gsm8k50_logit_satiation_a2.5.csv")["is_correct"].values
    gsm_dcm = pd.read_csv(results_dir / "gsm8k50_dcm_0.10_0.35.csv")["is_correct"].values
    gsm_res = exact_mcnemar_test(gsm_base, gsm_dcm)
    assert gsm_res.b_wins == 16
    assert gsm_res.a_wins == 2
    assert f"{gsm_res.p_value:.5f}" == "0.00131"

    math_base = pd.read_csv(results_dir / "math50_logit_satiation_a2.5.csv")["is_correct"].values
    math_dcm = pd.read_csv(results_dir / "math50_dcm_0.10_0.35.csv")["is_correct"].values
    math_res = exact_mcnemar_test(math_base, math_dcm)
    assert math_res.b_wins == 12
    assert math_res.a_wins == 1
    assert f"{math_res.p_value:.5f}" == "0.00342"


def test_phase4b_math100_2048_integrity_and_stats() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    raw_path = results_dir / "math100_2048_raw_r1.csv"
    stat_path = results_dir / "math100_2048_static_entropy_0.3.csv"
    dcm_path = results_dir / "math100_2048_dcm_0.10_0.35.csv"

    dfs = [pd.read_csv(p) for p in (raw_path, stat_path, dcm_path)]
    for df in dfs:
        assert len(df) == 100
        assert list(df["idx"]) == list(range(100))
    assert list(dfs[0]["ground_truth"]) == list(dfs[1]["ground_truth"]) == list(dfs[2]["ground_truth"])

    raw_sum = summarize_csv(raw_path)
    stat_sum = summarize_csv(stat_path)
    dcm_sum = summarize_csv(dcm_path)
    assert (raw_sum["accuracy_pct"], raw_sum["avg_think_tokens"], raw_sum["avg_total_tokens"]) == (39.0, 1570.8, 1744.4)
    assert (stat_sum["accuracy_pct"], stat_sum["avg_think_tokens"], stat_sum["avg_total_tokens"]) == (49.0, 45.8, 1361.8)
    assert (dcm_sum["accuracy_pct"], dcm_sum["avg_think_tokens"], dcm_sum["avg_total_tokens"]) == (53.0, 105.3, 1209.0)

    res_dcm_raw = exact_mcnemar_test(dfs[0]["is_correct"].values, dfs[2]["is_correct"].values)
    assert (res_dcm_raw.b_wins, res_dcm_raw.a_wins) == (19, 5)
    assert f"{res_dcm_raw.p_value:.5f}" == "0.00661"

    res_stat_raw = exact_mcnemar_test(dfs[0]["is_correct"].values, dfs[1]["is_correct"].values)
    assert (res_stat_raw.b_wins, res_stat_raw.a_wins) == (13, 3)
    assert f"{res_stat_raw.p_value:.5f}" == "0.02127"

    res_dcm_stat = exact_mcnemar_test(dfs[1]["is_correct"].values, dfs[2]["is_correct"].values)
    assert (res_dcm_stat.b_wins, res_dcm_stat.a_wins) == (10, 6)
    assert f"{res_dcm_stat.p_value:.5f}" == "0.45450"

    subsets = summarize_completion_subsets([raw_path, stat_path, dcm_path], reference_csv=raw_path)
    finished = subsets[subsets["subset"] == "raw_r1_finished (n=60)"].set_index("method")
    assert (finished.loc["dcm_0.10_0.35", "accuracy_pct"], finished.loc["dcm_0.10_0.35", "avg_total_tokens"]) == (66.7, 888.3)
    assert (finished.loc["static_entropy_0.3", "accuracy_pct"], finished.loc["static_entropy_0.3", "avg_total_tokens"]) == (63.3, 1082.9)
    assert (finished.loc["raw_r1", "accuracy_pct"], finished.loc["raw_r1", "avg_total_tokens"]) == (56.7, 1542.0)


def test_phase4a_math500_2048_integrity_and_stats() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    raw_path = results_dir / "math500_2048_raw_r1.csv"
    stat_path = results_dir / "math500_2048_static_entropy_0.3.csv"
    dcm_path = results_dir / "math500_2048_dcm_0.10_0.35.csv"

    dfs = [pd.read_csv(p) for p in (raw_path, stat_path, dcm_path)]
    for df in dfs:
        assert len(df) == 500
        assert df["idx"].nunique() == 500
        assert list(df["idx"]) == list(range(500))
    assert list(dfs[0]["ground_truth"]) == list(dfs[1]["ground_truth"]) == list(dfs[2]["ground_truth"])

    raw_sum = summarize_csv(raw_path)
    stat_sum = summarize_csv(stat_path)
    dcm_sum = summarize_csv(dcm_path)
    assert (
        raw_sum["accuracy_pct"],
        raw_sum["avg_think_tokens"],
        raw_sum["avg_total_tokens"],
        raw_sum["finished_pct"],
    ) == (41.8, 1629.4, 1774.0, 50.4)
    assert (
        stat_sum["accuracy_pct"],
        stat_sum["avg_think_tokens"],
        stat_sum["avg_total_tokens"],
        stat_sum["finished_pct"],
    ) == (48.0, 48.1, 1373.5, 100.0)
    assert (
        dcm_sum["accuracy_pct"],
        dcm_sum["avg_think_tokens"],
        dcm_sum["avg_total_tokens"],
        dcm_sum["finished_pct"],
    ) == (50.6, 111.1, 1242.2, 100.0)

    res_dcm_raw = exact_mcnemar_test(dfs[0]["is_correct"].values, dfs[2]["is_correct"].values)
    assert (res_dcm_raw.b_wins, res_dcm_raw.a_wins) == (74, 30)
    assert res_dcm_raw.p_value == pytest.approx(1.89408e-5, rel=1e-4)

    res_stat_raw = exact_mcnemar_test(dfs[0]["is_correct"].values, dfs[1]["is_correct"].values)
    assert (res_stat_raw.b_wins, res_stat_raw.a_wins) == (68, 37)
    assert f"{res_stat_raw.p_value:.5f}" == "0.00322"

    res_dcm_stat = exact_mcnemar_test(dfs[1]["is_correct"].values, dfs[2]["is_correct"].values)
    assert (res_dcm_stat.b_wins, res_dcm_stat.a_wins) == (55, 42)
    assert f"{res_dcm_stat.p_value:.4f}" == "0.2229"

    subsets = summarize_completion_subsets([raw_path, stat_path, dcm_path], reference_csv=raw_path)
    finished = subsets[subsets["subset"] == "raw_r1_finished (n=252)"].set_index("method")
    assert (finished.loc["raw_r1", "accuracy_pct"], finished.loc["raw_r1", "avg_total_tokens"]) == (82.5, 1504.3)
    assert (finished.loc["static_entropy_0.3", "accuracy_pct"], finished.loc["static_entropy_0.3", "avg_total_tokens"]) == (69.8, 1097.8)
    assert (finished.loc["dcm_0.10_0.35", "accuracy_pct"], finished.loc["dcm_0.10_0.35", "avg_total_tokens"]) == (71.8, 925.7)

    paired_sub = dict(paired_subset_mcnemar(raw_path, dcm_path, reference_csv=raw_path))
    assert (paired_sub["raw_r1_finished (n=252)"].b_wins, paired_sub["raw_r1_finished (n=252)"].a_wins) == (3, 30)
    assert (paired_sub["raw_r1_truncated (n=248)"].b_wins, paired_sub["raw_r1_truncated (n=248)"].a_wins) == (71, 0)


def test_phase5_qwen7b_math100_2048_integrity_and_stats() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    raw_path = results_dir / "qwen7b_math100_2048_raw_r1.csv"
    dcm_path = results_dir / "qwen7b_math100_2048_dcm_0.10_0.35.csv"

    raw_df = pd.read_csv(raw_path)
    dcm_df = pd.read_csv(dcm_path)
    for df in (raw_df, dcm_df):
        assert len(df) == 100
        assert df["idx"].nunique() == 100
        assert list(df["idx"]) == list(range(100))
    assert list(raw_df["ground_truth"]) == list(dcm_df["ground_truth"])

    raw_sum = summarize_csv(raw_path)
    dcm_sum = summarize_csv(dcm_path)
    assert (
        raw_sum["accuracy_pct"],
        raw_sum["avg_think_tokens"],
        raw_sum["avg_total_tokens"],
        raw_sum["finished_pct"],
        raw_sum["mean_entropy"],
    ) == (47.0, 1566.8, 1710.3, 59.0, 0.3703)
    assert (
        dcm_sum["accuracy_pct"],
        dcm_sum["avg_think_tokens"],
        dcm_sum["avg_total_tokens"],
        dcm_sum["finished_pct"],
        dcm_sum["mean_entropy"],
    ) == (61.0, 94.1, 1031.5, 100.0, 0.2961)
    assert (raw_df["total_token_count"] >= 2048).mean() * 100 == pytest.approx(54.0)
    assert (dcm_df["total_token_count"] >= 2048).mean() * 100 == pytest.approx(21.0)

    res = exact_mcnemar_test(raw_df["is_correct"].values, dcm_df["is_correct"].values)
    assert (res.b_wins, res.a_wins) == (18, 4)
    assert f"{res.p_value:.5f}" == "0.00434"

    subsets = summarize_completion_subsets([raw_path, dcm_path], reference_csv=raw_path)
    finished = subsets[subsets["subset"] == "raw_r1_finished (n=59)"].set_index("method")
    truncated = subsets[subsets["subset"] == "raw_r1_truncated (n=41)"].set_index("method")
    assert (finished.loc["raw_r1", "accuracy_pct"], finished.loc["raw_r1", "avg_total_tokens"]) == (79.7, 1475.6)
    assert (finished.loc["dcm_0.10_0.35", "accuracy_pct"], finished.loc["dcm_0.10_0.35", "avg_total_tokens"]) == (76.3, 845.3)
    assert (truncated.loc["raw_r1", "accuracy_pct"], truncated.loc["dcm_0.10_0.35", "accuracy_pct"]) == (0.0, 39.0)

    paired_sub = dict(paired_subset_mcnemar(raw_path, dcm_path, reference_csv=raw_path))
    assert (paired_sub["raw_r1_finished (n=59)"].b_wins, paired_sub["raw_r1_finished (n=59)"].a_wins) == (2, 4)
    assert (paired_sub["raw_r1_truncated (n=41)"].b_wins, paired_sub["raw_r1_truncated (n=41)"].a_wins) == (16, 0)
