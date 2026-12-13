"""Scoreboard aggregation and paired exact McNemar significance testing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


@dataclass(frozen=True)
class McNemarResult:
    """Result of an exact two-sided paired McNemar test on binary correctness vectors."""

    method_a: str
    method_b: str
    n: int
    b_wins: int  # A incorrect (0), B correct (1)
    a_wins: int  # A correct (1), B incorrect (0)
    p_value: float


def exact_mcnemar_test(
    baseline_correct: Sequence[int] | np.ndarray,
    candidate_correct: Sequence[int] | np.ndarray,
    method_a: str = "baseline",
    method_b: str = "candidate",
) -> McNemarResult:
    """Compute the exact two-sided paired McNemar test via ``scipy.stats.binomtest``.

    Args:
        baseline_correct: Binary (0/1) correctness vector for method A (baseline).
        candidate_correct: Binary (0/1) correctness vector for method B (candidate).
        method_a: Display name for baseline method.
        method_b: Display name for candidate method.

    Returns:
        ``McNemarResult`` containing discordant counts and exact two-sided p-value.
    """
    a = np.asarray(baseline_correct, dtype=int)
    b = np.asarray(candidate_correct, dtype=int)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched lengths: {a.shape} vs {b.shape}")

    b_wins = int(np.sum((a == 0) & (b == 1)))
    a_wins = int(np.sum((a == 1) & (b == 0)))
    n_disc = b_wins + a_wins
    p_val = float(binomtest(min(b_wins, a_wins), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return McNemarResult(
        method_a=method_a,
        method_b=method_b,
        n=len(a),
        b_wins=b_wins,
        a_wins=a_wins,
        p_value=p_val,
    )


def _summarize_df(
    df: pd.DataFrame,
    dataset: str | None = None,
    method: str | None = None,
) -> dict[str, object]:
    """Compute aggregate metrics from an in-memory per-sample evaluation DataFrame."""
    think_col = "think_token_count" if "think_token_count" in df.columns else "think_length"
    total_col = "total_token_count" if "total_token_count" in df.columns else "total_length"
    avg_total = round(float(df[total_col].mean()), 1) if total_col in df.columns else float("nan")
    return {
        "dataset": dataset if dataset is not None else str(df["dataset"].iloc[0]),
        "method": method if method is not None else str(df["method"].iloc[0]),
        "n": len(df),
        "accuracy_pct": round(float(df["is_correct"].mean() * 100.0), 1),
        "avg_think_tokens": round(float(df[think_col].mean()), 1),
        "avg_total_tokens": avg_total,
        "finished_pct": round(float(df["finished_thinking"].mean() * 100.0), 1),
        "mean_entropy": round(float(df["mean_think_entropy"].mean()), 4),
    }


def summarize_csv(csv_path: str | Path) -> dict[str, object]:
    """Compute aggregate metrics from a single per-sample evaluation CSV."""
    df = pd.read_csv(csv_path)
    return _summarize_df(df)


def summarize_results_dir(results_dir: str | Path = "results") -> pd.DataFrame:
    """Aggregate all ``*.csv`` evaluation files in ``results_dir`` into a scoreboard DataFrame."""
    paths = sorted(Path(results_dir).glob("*.csv"))
    rows = [summarize_csv(p) for p in paths]
    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "method",
                "n",
                "accuracy_pct",
                "avg_think_tokens",
                "avg_total_tokens",
                "finished_pct",
                "mean_entropy",
            ]
        )
    return pd.DataFrame(rows)


def _load_aligned_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an evaluation CSV sorted by ``idx`` when present."""
    df = pd.read_csv(csv_path)
    if "idx" in df.columns:
        df = df.sort_values("idx").reset_index(drop=True)
    return df


def summarize_completion_subsets(
    csv_paths: Sequence[str | Path],
    reference_csv: str | Path,
) -> pd.DataFrame:
    """Break down each method by whether ``reference_csv`` finished ``</think>`` or truncated."""
    ref_df = _load_aligned_csv(reference_csv)
    finished_mask = ref_df["finished_thinking"].astype(int) == 1
    subsets = [
        (f"raw_r1_finished (n={int(finished_mask.sum())})", finished_mask),
        (f"raw_r1_truncated (n={int((~finished_mask).sum())})", ~finished_mask),
    ]
    rows: list[dict[str, object]] = []
    for subset_label, mask in subsets:
        for path in csv_paths:
            df = _load_aligned_csv(path)
            sub_df = df.loc[mask.values]
            if sub_df.empty:
                continue
            summary = _summarize_df(sub_df)
            summary["subset"] = subset_label
            rows.append(summary)
    return pd.DataFrame(rows)


def paired_subset_mcnemar(
    baseline_csv: str | Path,
    candidate_csv: str | Path,
    reference_csv: str | Path | None = None,
) -> list[tuple[str, McNemarResult]]:
    """Run paired exact McNemar tests separately on finished and truncated ``reference_csv`` subsets."""
    ref_df = _load_aligned_csv(reference_csv or baseline_csv)
    base_df = _load_aligned_csv(baseline_csv)
    cand_df = _load_aligned_csv(candidate_csv)

    base_method = str(base_df["method"].iloc[0])
    cand_method = str(cand_df["method"].iloc[0])
    finished_mask = ref_df["finished_thinking"].astype(int) == 1
    subsets = [
        (f"raw_r1_finished (n={int(finished_mask.sum())})", finished_mask),
        (f"raw_r1_truncated (n={int((~finished_mask).sum())})", ~finished_mask),
    ]

    results: list[tuple[str, McNemarResult]] = []
    for subset_label, mask in subsets:
        if int(mask.sum()) == 0:
            continue
        res = exact_mcnemar_test(
            baseline_correct=base_df.loc[mask.values, "is_correct"].values,
            candidate_correct=cand_df.loc[mask.values, "is_correct"].values,
            method_a=base_method,
            method_b=cand_method,
        )
        results.append((subset_label, res))
    return results
