"""CLI entrypoint for running DCM and baseline reasoning evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure src/ is importable when invoked directly as `python scripts/run_eval.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dcm.datasets import load_benchmark
from dcm.evaluation import (
    DEFAULT_MODEL_ID,
    evaluate_dataset,
    load_model_and_tokenizer,
)

SUPPORTED_DATASETS = ("gsm8k50", "gsm8k", "math50", "math100", "math500")
SUPPORTED_METHODS = (
    "raw_r1",
    "nowait",
    "static_entropy_0.3",
    "dcm_0.15_0.45",
    "dcm_0.10_0.35",
    "logit_satiation_a2.5",
    "asli_fast_g0.5",
    "asli_fast_g0.7",
    "asli_fast_g0.85",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adaptive entropy early-exit (DCM) or baseline evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=SUPPORTED_DATASETS,
        help="Benchmark split to evaluate.",
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=SUPPORTED_METHODS,
        help="Decoding steering method.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum generated tokens per example (default: 1024).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for greedy generation (default: 4).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for resumable per-sample CSV outputs (default: results).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load datasets from local Hugging Face cache only.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dataset = load_benchmark(args.dataset, local_files_only=args.local_files_only)
    model, tokenizer = load_model_and_tokenizer(args.model)
    df = evaluate_dataset(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        dataset_name=args.dataset,
        method_name=args.method,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    think_col = "think_token_count" if "think_token_count" in df.columns else "think_length"
    total_col = "total_token_count" if "total_token_count" in df.columns else "total_length"
    print(f"\n--- REPORT: {args.model} | {args.dataset} | {args.method} ---")
    print(f"Accuracy:           {df['is_correct'].mean() * 100:.1f}%")
    print(f"Avg <think> Tokens: {df[think_col].mean():.1f}")
    if total_col in df.columns:
        print(f"Avg Total Tokens:   {df[total_col].mean():.1f}")
    print(f"Finished </think>:  {df['finished_thinking'].mean() * 100:.1f}%")
    print(f"Mean Entropy:       {df['mean_think_entropy'].mean():.4f}")


if __name__ == "__main__":
    main()
