"""Recompute scoreboards and paired exact McNemar p-values from results/*.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dcm.stats import exact_mcnemar_test, summarize_completion_subsets, summarize_results_dir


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


def _print_mcnemar_pair(
    results_dir: Path,
    dataset: str,
    base_method: str,
    cand_method: str,
    label_base: str | None = None,
    label_cand: str | None = None,
) -> None:
    base_path = results_dir / f"{dataset}_{base_method}.csv"
    cand_path = results_dir / f"{dataset}_{cand_method}.csv"
    if not (base_path.exists() and cand_path.exists()):
        return

    base_df = pd.read_csv(base_path)
    cand_df = pd.read_csv(cand_path)
    res = exact_mcnemar_test(
        baseline_correct=base_df["is_correct"].values,
        candidate_correct=cand_df["is_correct"].values,
        method_a=base_method,
        method_b=cand_method,
    )
    a_name = label_base or base_method
    b_name = label_cand or cand_method
    print(
        f"{dataset.upper():12s} | {b_name} vs {a_name}: "
        f"{res.b_wins:2d} wins vs {res.a_wins:2d} "
        f"| Exact McNemar p = {res.p_value:.5f}"
    )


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
            "avg_total_tokens": "Avg Total Tokens",
            "finished_pct": "Finished </think> (%)",
            "mean_entropy": "Mean Entropy",
        }
    )
    print(display_df.to_string(index=False))

    print("\n=== PAIRED EXACT MCNEMAR SIGNIFICANCE TESTS ===")
    for ds in ("gsm8k50", "math50"):
        raw_path = args.results_dir / f"{ds}_raw_r1.csv"
        base_method = "raw_r1" if raw_path.exists() else "logit_satiation_a2.5"
        _print_mcnemar_pair(
            args.results_dir,
            ds,
            base_method=base_method,
            cand_method="dcm_0.10_0.35",
            label_base="Raw",
            label_cand="DCM",
        )

    for base_m, cand_m in (
        ("raw_r1", "dcm_0.10_0.35"),
        ("raw_r1", "static_entropy_0.3"),
        ("static_entropy_0.3", "dcm_0.10_0.35"),
    ):
        _print_mcnemar_pair(args.results_dir, "math100_2048", base_method=base_m, cand_method=cand_m)

    raw_2048 = args.results_dir / "math100_2048_raw_r1.csv"
    stat_2048 = args.results_dir / "math100_2048_static_entropy_0.3.csv"
    dcm_2048 = args.results_dir / "math100_2048_dcm_0.10_0.35.csv"
    if raw_2048.exists() and stat_2048.exists() and dcm_2048.exists():
        subset_df = summarize_completion_subsets(
            [raw_2048, stat_2048, dcm_2048],
            reference_csv=raw_2048,
        )
        subset_display = subset_df[
            [
                "subset",
                "method",
                "n",
                "accuracy_pct",
                "avg_think_tokens",
                "avg_total_tokens",
                "finished_pct",
                "mean_entropy",
            ]
        ].rename(
            columns={
                "subset": "Subset",
                "method": "Method",
                "n": "N",
                "accuracy_pct": "Accuracy (%)",
                "avg_think_tokens": "Avg <think> Tokens",
                "avg_total_tokens": "Avg Total Tokens",
                "finished_pct": "Finished </think> (%)",
                "mean_entropy": "Mean Entropy",
            }
        )
        print("\n=== MATH100_2048 SUBSET BREAKDOWN (BY raw_r1 COMPLETION) ===")
        print(subset_display.to_string(index=False))


if __name__ == "__main__":
    main()
