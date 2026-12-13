"""Diminishing Criterion Model (DCM) & ASLI reasoning-efficiency research package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
        normalize_ans,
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
    from .stats import (
        McNemarResult,
        exact_mcnemar_test,
        paired_subset_mcnemar,
        summarize_completion_subsets,
        summarize_csv,
        summarize_results_dir,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "load_benchmark": (".datasets", "load_benchmark"),
    "load_gsm8k": (".datasets", "load_gsm8k"),
    "load_math500": (".datasets", "load_math500"),
    "DEFAULT_MODEL_ID": (".evaluation", "DEFAULT_MODEL_ID"),
    "REFLECTION_WORDS": (".evaluation", "REFLECTION_WORDS"),
    "answers_match": (".evaluation", "answers_match"),
    "build_method_components": (".evaluation", "build_method_components"),
    "build_prompt": (".evaluation", "build_prompt"),
    "clean_gsm8k_gt": (".evaluation", "clean_gsm8k_gt"),
    "evaluate_dataset": (".evaluation", "evaluate_dataset"),
    "extract_boxed": (".evaluation", "extract_boxed"),
    "get_reflection_token_ids": (".evaluation", "get_reflection_token_ids"),
    "get_think_bounds": (".evaluation", "get_think_bounds"),
    "load_model_and_tokenizer": (".evaluation", "load_model_and_tokenizer"),
    "normalize_ans": (".evaluation", "normalize_ans"),
    "ASLIFastEmbeddingHook": (".hooks", "ASLIFastEmbeddingHook"),
    "ASLIStateTracker": (".hooks", "ASLIStateTracker"),
    "THINK_END_ID": (".processors", "THINK_END_ID"),
    "THINK_START_ID": (".processors", "THINK_START_ID"),
    "DiminishingCriterionProcessor": (".processors", "DiminishingCriterionProcessor"),
    "LogitSatiationProcessor": (".processors", "LogitSatiationProcessor"),
    "NoWaitProcessor": (".processors", "NoWaitProcessor"),
    "StaticEntropyEarlyExitProcessor": (".processors", "StaticEntropyEarlyExitProcessor"),
    "compute_shannon_entropy": (".processors", "compute_shannon_entropy"),
    "McNemarResult": (".stats", "McNemarResult"),
    "exact_mcnemar_test": (".stats", "exact_mcnemar_test"),
    "paired_subset_mcnemar": (".stats", "paired_subset_mcnemar"),
    "summarize_completion_subsets": (".stats", "summarize_completion_subsets"),
    "summarize_csv": (".stats", "summarize_csv"),
    "summarize_results_dir": (".stats", "summarize_results_dir"),
}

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
    "normalize_ans",
    "paired_subset_mcnemar",
    "summarize_completion_subsets",
    "summarize_csv",
    "summarize_results_dir",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
