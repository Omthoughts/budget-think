"""Diminishing Criterion Model (DCM) & ASLI reasoning-efficiency research package."""

from .datasets import load_benchmark, load_gsm8k, load_math500
from .evaluation import (
    DEFAULT_MODEL_ID,
    REFLECTION_WORDS,
    answers_match,
    build_method_components,
    build_prompt,
    clean_gsm8k_gt,
    evaluate_dataset,
    extract_boxed,
    get_reflection_token_ids,
    get_think_bounds,
    load_model_and_tokenizer,
)
from .hooks import ASLIFastEmbeddingHook, ASLIStateTracker
from .processors import (
    THINK_END_ID,
    THINK_START_ID,
    DiminishingCriterionProcessor,
    LogitSatiationProcessor,
    NoWaitProcessor,
    StaticEntropyEarlyExitProcessor,
    compute_shannon_entropy,
)
from .stats import McNemarResult, exact_mcnemar_test, summarize_csv, summarize_results_dir

__all__ = [
    "ASLIFastEmbeddingHook",
    "ASLIStateTracker",
    "DEFAULT_MODEL_ID",
    "DiminishingCriterionProcessor",
    "LogitSatiationProcessor",
    "McNemarResult",
    "NoWaitProcessor",
    "REFLECTION_WORDS",
    "StaticEntropyEarlyExitProcessor",
    "THINK_END_ID",
    "THINK_START_ID",
    "answers_match",
    "build_method_components",
    "build_prompt",
    "clean_gsm8k_gt",
    "compute_shannon_entropy",
    "evaluate_dataset",
    "exact_mcnemar_test",
    "extract_boxed",
    "get_reflection_token_ids",
    "get_think_bounds",
    "load_benchmark",
    "load_gsm8k",
    "load_math500",
    "load_model_and_tokenizer",
    "summarize_csv",
    "summarize_results_dir",
]
