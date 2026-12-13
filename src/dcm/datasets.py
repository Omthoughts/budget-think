"""Dataset loaders for GSM8K and MATH-500 with direct raw-file fallback URLs."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import urllib.request

import pandas as pd
from datasets import DownloadConfig, load_dataset

GSM8K_PARQUET_URL: str = (
    "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
)
MATH500_JSONL_URL: str = (
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
)


def _download_with_retries(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    last_err: Exception | None = None
    for _ in range(retries):
        try:
            urllib.request.urlretrieve(url, dest)
            return dest
        except Exception as exc:  # pragma: no cover - network resilience path
            last_err = exc
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def load_gsm8k(
    limit: int | None = 50,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> list[dict[str, Any]]:
    """Load GSM8K test split via ``datasets``, falling back to direct Parquet download."""
    try:
        dl_cfg = DownloadConfig(local_files_only=local_files_only) if local_files_only else None
        ds = load_dataset("openai/gsm8k", "main", split="test", download_config=dl_cfg)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        return [dict(row) for row in ds]
    except Exception:
        if local_files_only:
            raise
        target = Path(cache_dir or Path.home() / ".cache" / "budget_think") / "gsm8k_test.parquet"
        _download_with_retries(GSM8K_PARQUET_URL, target)
        df = pd.read_parquet(target)
        if limit is not None:
            df = df.iloc[:limit]
        return df.to_dict("records")


def load_math500(
    limit: int | None = 50,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> list[dict[str, Any]]:
    """Load MATH-500 test split via ``datasets``, falling back to direct JSONL download."""
    try:
        dl_cfg = DownloadConfig(local_files_only=local_files_only) if local_files_only else None
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test", download_config=dl_cfg)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        return [dict(row) for row in ds]
    except Exception:
        if local_files_only:
            raise
        target = Path(cache_dir or Path.home() / ".cache" / "budget_think") / "math500_test.jsonl"
        _download_with_retries(MATH500_JSONL_URL, target)
        df = pd.read_json(target, lines=True)
        if limit is not None:
            df = df.iloc[:limit]
        return df.to_dict("records")


def load_benchmark(
    dataset_name: str,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> list[dict[str, Any]]:
    """Load a named benchmark subset (``gsm8k50``, ``gsm8k``, ``math50``, ``math100``, ``math500``)."""
    key = dataset_name.lower().strip()
    if key == "gsm8k50":
        return load_gsm8k(limit=50, cache_dir=cache_dir, local_files_only=local_files_only)
    if key == "gsm8k":
        return load_gsm8k(limit=None, cache_dir=cache_dir, local_files_only=local_files_only)
    if key == "math50":
        return load_math500(limit=50, cache_dir=cache_dir, local_files_only=local_files_only)
    if key == "math100":
        return load_math500(limit=100, cache_dir=cache_dir, local_files_only=local_files_only)
    if key == "math500":
        return load_math500(limit=None, cache_dir=cache_dir, local_files_only=local_files_only)
    raise ValueError(
        f"Unknown dataset '{dataset_name}'. Expected one of: gsm8k50, gsm8k, math50, math100, math500."
    )
