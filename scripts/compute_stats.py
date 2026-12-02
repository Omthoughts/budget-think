"""Recompute scoreboards and paired exact McNemar p-values from results/*.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dcm.stats import exact_mcnemar_test, summarize_results_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute scoreboard metrics and exact McNemar statistics from CSVs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory containing evaluation CSVs (default: results/).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df_summary = summarize_results_dir(args.results_dir)
    if df_summary.empty:
        print(f"No CSV files found in {args.results_dir}")
        return

    print("=== VERIFIED CSV SCOREBOARD ===")
    display_df = df_summary.rename(
        columns={
            "dataset": "Dataset",
            "method": "Method",
            "n": "N",
            "accuracy_pct": "Accuracy (%)",
            "avg_think_tokens": "Avg <think> Tokens",
            "finished_pct": "Finished </think> (%)",
            "mean_entropy": "Mean Entropy",
        }
    )
    print(display_df.to_string(index=False))

    print("\n=== PAIRED EXACT MCNEMAR SIGNIFICANCE TESTS (dcm_0.10_0.35 vs. raw_r1 / logit_satiation_a2.5) ===")
    for ds in ("gsm8k50", "math50"):
        raw_path = args.results_dir / f"{ds}_raw_r1.csv"
        sat_path = args.results_dir / f"{ds}_logit_satiation_a2.5.csv"
        base_path = raw_path if raw_path.exists() else sat_path
        dcm_path = args.results_dir / f"{ds}_dcm_0.10_0.35.csv"
        if not (base_path.exists() and dcm_path.exists()):
            continue

        base_df = pd.read_csv(base_path)
        dcm_df = pd.read_csv(dcm_path)
        res = exact_mcnemar_test(
            baseline_correct=base_df["is_correct"].values,
            candidate_correct=dcm_df["is_correct"].values,
            method_a=base_path.stem,
            method_b=dcm_path.stem,
        )
        print(
            f"{ds.upper():8s} | DCM wins: {res.b_wins:2d} vs Raw wins: {res.a_wins:2d} "
            f"| Exact McNemar p = {res.p_value:.5f}"
        )


if __name__ == "__main__":
    main()
