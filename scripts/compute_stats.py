"""Recompute scoreboards and paired exact McNemar p-values from results/*.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dcm.stats import (
    exact_mcnemar_test,
    paired_subset_mcnemar,
    summarize_completion_subsets,
    summarize_results_dir,
)

SCOREBOARD_RENAME = {
    "dataset": "Dataset",
    "method": "Method",
    "n": "N",
    "accuracy_pct": "Accuracy (%)",
    "avg_think_tokens": "Avg <think> Tokens",
    "avg_total_tokens": "Avg Total Tokens",
    "finished_pct": "Finished </think> (%)",
    "mean_entropy": "Mean Entropy",
}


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


def _format_p(p_val: float) -> str:
    return f"{p_val:.2e} ({p_val:.5f})" if p_val < 1e-4 else f"{p_val:.5f}"


def _print_scoreboard_section(title: str, df_section: pd.DataFrame) -> None:
    if df_section.empty:
        return
    print(f"=== {title} ===")
    print(df_section.rename(columns=SCOREBOARD_RENAME).to_string(index=False))
    print()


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
    if "idx" in base_df.columns:
        base_df = base_df.sort_values("idx").reset_index(drop=True)
    if "idx" in cand_df.columns:
        cand_df = cand_df.sort_values("idx").reset_index(drop=True)

    res = exact_mcnemar_test(
        baseline_correct=base_df["is_correct"].values,
        candidate_correct=cand_df["is_correct"].values,
        method_a=base_method,
        method_b=cand_method,
    )
    a_name = label_base or base_method
    b_name = label_cand or cand_method
    print(
        f"{dataset.upper():19s} | {b_name} vs {a_name}: "
        f"{res.b_wins:2d} wins vs {res.a_wins:2d} "
        f"| Exact McNemar p = {_format_p(res.p_value)}"
    )


def _print_2048_subset_diagnostic(results_dir: Path, dataset: str) -> None:
    raw_path = results_dir / f"{dataset}_raw_r1.csv"
    stat_path = results_dir / f"{dataset}_static_entropy_0.3.csv"
    dcm_path = results_dir / f"{dataset}_dcm_0.10_0.35.csv"
    if not (raw_path.exists() and dcm_path.exists()):
        return

    csv_paths = [p for p in (raw_path, stat_path, dcm_path) if p.exists()]
    subset_df = summarize_completion_subsets(
        csv_paths,
        reference_csv=raw_path,
    )
    subset_cols = [
        "subset",
        "method",
        "n",
        "accuracy_pct",
        "avg_think_tokens",
        "avg_total_tokens",
        "finished_pct",
        "mean_entropy",
    ]
    subset_display = subset_df[subset_cols].rename(
        columns={"subset": "Subset", **SCOREBOARD_RENAME}
    )
    print(f"\n=== {dataset.upper()} NON-TRUNCATED VS. TRUNCATED SUBSET DIAGNOSTIC ===")
    print(subset_display.to_string(index=False))

    for subset_label, res in paired_subset_mcnemar(raw_path, dcm_path, reference_csv=raw_path):
        print(
            f"  {subset_label}: dcm_0.10_0.35 vs raw_r1 = "
            f"{res.b_wins} wins vs {res.a_wins} losses (p = {_format_p(res.p_value)})"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df_summary = summarize_results_dir(args.results_dir)
    if df_summary.empty:
        print(f"No CSV files found in {args.results_dir}")
        return

    phase3_df = df_summary[df_summary["dataset"].isin(["gsm8k50", "math50"])]
    phase4b_df = df_summary[df_summary["dataset"] == "math100_2048"]
    phase4a_df = df_summary[df_summary["dataset"] == "math500_2048"]
    phase5_df = df_summary[df_summary["dataset"] == "qwen7b_math100_2048"]
    known = {"gsm8k50", "math50", "math100_2048", "math500_2048", "qwen7b_math100_2048"}
    other_df = df_summary[~df_summary["dataset"].isin(known)]

    _print_scoreboard_section("PHASE 3 SCOREBOARD (1,024 TOKENS: GSM8K-50 & MATH-50)", phase3_df)
    _print_scoreboard_section("PHASE 4B SCOREBOARD (2,048 TOKENS: MATH-100)", phase4b_df)
    _print_scoreboard_section("PHASE 4A SCOREBOARD (2,048 TOKENS: FULL MATH-500, n=500)", phase4a_df)
    _print_scoreboard_section(
        "PHASE 5 SCOREBOARD (7B CROSS-SCALE, 2,048 TOKENS: MATH-100, n=100)", phase5_df
    )
    _print_scoreboard_section("OTHER VERIFIED CSV RESULTS", other_df)

    print("=== PAIRED EXACT MCNEMAR SIGNIFICANCE TESTS ===")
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

    for ds in ("math100_2048", "math500_2048", "qwen7b_math100_2048"):
        for base_m, cand_m in (
            ("raw_r1", "dcm_0.10_0.35"),
            ("raw_r1", "static_entropy_0.3"),
            ("static_entropy_0.3", "dcm_0.10_0.35"),
        ):
            _print_mcnemar_pair(args.results_dir, ds, base_method=base_m, cand_method=cand_m)

    for ds in ("math100_2048", "math500_2048", "qwen7b_math100_2048"):
        _print_2048_subset_diagnostic(args.results_dir, ds)


if __name__ == "__main__":
    main()
