"""Evaluation harness, prompt formatting, answer extraction, and CSV checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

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

DEFAULT_MODEL_ID: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
THINK_START_TOKEN: str = "<think>"
THINK_END_TOKEN: str = "</think>"

REFLECTION_WORDS: list[str] = [
    "Wait",
    "wait",
    " Wait",
    " wait",
    "Alternatively",
    "alternatively",
    " Alternatively",
    "However",
    "however",
    " However",
    "Hmm",
    "hmm",
    " Hmm",
    "Hold",
    " Check",
    "Verify",
    "Wait,",
]


def get_reflection_token_ids(tokenizer: Any) -> list[int]:
    """Resolve the unique first-token IDs for the 16 tracked reflection trigger words."""
    ids: set[int] = set()
    for word in REFLECTION_WORDS:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if encoded:
            ids.add(int(encoded[0]))
    return sorted(ids)


def build_prompt(question: str, tokenizer: Any) -> str:
    """Format a math question using the DeepSeek-R1 chat template and ``\\boxed{}`` cue."""
    messages = [
        {
            "role": "user",
            "content": f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        }
    ]
    return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def clean_gsm8k_gt(ans_str: str) -> str:
    """Extract the canonical numeric answer following ``####`` in GSM8K ground truth."""
    match = re.search(r"####\s*(-?\d[\d,\.]*)", ans_str)
    return match.group(1).replace(",", "").strip() if match else ans_str.strip()


def extract_boxed(text: str) -> str:
    """Extract the final ``\\boxed{...}`` expression (nested-brace safe) or last number."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth, start = 0, idx + 7
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].strip() if nums else ""


def normalize_ans(ans: str) -> str:
    """Strip internal and surrounding whitespace for consistent ``\\boxed{}`` comparisons."""
    return re.sub(r"\s+", "", str(ans))


def answers_match(pred: str, gt: str) -> bool:
    """Compare normalized predicted and ground-truth answers (exact or float ``< 1e-4``)."""
    p_clean = normalize_ans(pred).replace(",", "").replace("$", "")
    g_clean = normalize_ans(gt).replace(",", "").replace("$", "")
    if p_clean == g_clean:
        return True
    try:
        return abs(float(p_clean) - float(g_clean)) < 1e-4
    except ValueError:
        return False


def get_think_bounds(
    token_ids_list: Sequence[int],
    prompt_has_think: bool = True,
    think_start_id: int = THINK_START_ID,
    think_end_id: int = THINK_END_ID,
) -> tuple[int, int, bool]:
    """Return ``(start_idx, end_idx, finished_thinking)`` for generated token IDs."""
    start_idx = 0 if prompt_has_think else -1
    end_idx = len(token_ids_list)
    finished = False
    for i, tid in enumerate(token_ids_list):
        if tid == think_start_id:
            start_idx = i + 1
        elif tid == think_end_id:
            end_idx = i
            finished = True
            break
    return start_idx, end_idx, finished


def build_method_components(
    method: str,
    tokenizer: Any,
    think_end_id: int = THINK_END_ID,
) -> tuple[
    Callable[[int], LogitsProcessorList],
    Callable[[Any, int, LogitsProcessorList], AbstractContextManager[Any]] | None,
]:
    """Create ``(logits_processor_fn, hook_context_fn)`` for a named method."""
    key = method.lower().strip()
    if key == "raw_r1":
        return (lambda _bs: LogitsProcessorList(), None)

    if key == "nowait":
        trigger_ids = get_reflection_token_ids(tokenizer)
        return (
            lambda bs: LogitsProcessorList([NoWaitProcessor(trigger_ids, think_end_id=think_end_id, batch_size=bs)]),
            None,
        )

    if key == "static_entropy_0.3":
        return (
            lambda bs: LogitsProcessorList(
                [StaticEntropyEarlyExitProcessor(think_end_id=think_end_id, tau=0.30, batch_size=bs)]
            ),
            None,
        )

    if key == "dcm_0.15_0.45":
        return (
            lambda bs: LogitsProcessorList(
                [
                    DiminishingCriterionProcessor(
                        think_end_id=think_end_id,
                        tau_start=0.15,
                        tau_end=0.45,
                        horizon=450,
                        batch_size=bs,
                    )
                ]
            ),
            None,
        )

    if key == "dcm_0.10_0.35":
        return (
            lambda bs: LogitsProcessorList(
                [
                    DiminishingCriterionProcessor(
                        think_end_id=think_end_id,
                        tau_start=0.10,
                        tau_end=0.35,
                        horizon=500,
                        batch_size=bs,
                    )
                ]
            ),
            None,
        )

    if key == "logit_satiation_a2.5":
        trigger_ids = get_reflection_token_ids(tokenizer)
        return (
            lambda bs: LogitsProcessorList(
                [
                    LogitSatiationProcessor(
                        trigger_ids,
                        think_end_id=think_end_id,
                        alpha=2.5,
                        batch_size=bs,
                    )
                ]
            ),
            None,
        )

    if key.startswith("asli_fast_g"):
        gamma = float(key.removeprefix("asli_fast_g"))
        trigger_ids = get_reflection_token_ids(tokenizer)

        def _lp_fn(bs: int) -> LogitsProcessorList:
            return LogitsProcessorList([ASLIStateTracker(think_end_id=think_end_id, batch_size=bs)])

        def _hook_fn(model: Any, bs: int, lp: LogitsProcessorList) -> AbstractContextManager[Any]:
            tracker = lp[0]
            assert isinstance(tracker, ASLIStateTracker)
            return ASLIFastEmbeddingHook(
                trigger_ids=trigger_ids,
                gamma=gamma,
                tracker=tracker,
                think_end_id=think_end_id,
            ).attach(model, batch_size=bs)

        return _lp_fn, _hook_fn

    raise ValueError(
        f"Unknown method '{method}'. Expected one of: raw_r1, nowait, static_entropy_0.3, "
        "dcm_0.15_0.45, dcm_0.10_0.35, logit_satiation_a2.5, asli_fast_g0.5, asli_fast_g0.7, asli_fast_g0.85."
    )


def evaluate_dataset(
    model: Any,
    tokenizer: Any,
    dataset: Sequence[dict[str, Any]],
    dataset_name: str,
    method_name: str,
    output_dir: str | Path = "results",
    logits_processor_fn: Callable[[int], LogitsProcessorList] | None = None,
    hook_context_fn: Callable[[Any, int, LogitsProcessorList], AbstractContextManager[Any]] | None = None,
    batch_size: int = 4,
    max_new_tokens: int = 1024,
    device: str | None = None,
) -> pd.DataFrame:
    """Run batched greedy evaluation with entropy logging and resumable CSV checkpointing."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{dataset_name}_{method_name}.csv"

    n_total = len(dataset)
    results: list[dict[str, Any]] = []
    start_row = 0
    if save_path.exists():
        existing = pd.read_csv(save_path)
        if len(existing) >= n_total:
            return existing
        results = existing.to_dict("records")
        start_row = len(existing)

    if device is None:
        try:
            first_device: torch.device | str = next(model.parameters()).device
        except StopIteration:
            first_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        first_device = device

    think_start_ids = tokenizer.encode(THINK_START_TOKEN, add_special_tokens=False)
    think_end_ids = tokenizer.encode(THINK_END_TOKEN, add_special_tokens=False)
    think_start_id = think_start_ids[0] if think_start_ids else THINK_START_ID
    think_end_id = think_end_ids[0] if think_end_ids else THINK_END_ID

    if logits_processor_fn is None and hook_context_fn is None:
        logits_processor_fn, hook_context_fn = build_method_components(
            method_name, tokenizer, think_end_id=think_end_id
        )

    for b_start in tqdm(range(start_row, n_total, batch_size), desc=f"{dataset_name} | {method_name}"):
        batch = [dataset[i] for i in range(b_start, min(b_start + batch_size, n_total))]
        cur_bs = len(batch)
        questions = [x["question"] if "question" in x else x["problem"] for x in batch]
        gts = [
            clean_gsm8k_gt(x["answer"])
            if "question" in x
            else (str(x["answer"]).strip() if "answer" in x else extract_boxed(x["solution"]))
            for x in batch
        ]
        prompts = [build_prompt(q, tokenizer) for q in questions]
        has_think_flags = [THINK_START_TOKEN in p for p in prompts]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(first_device)
        input_len = inputs["input_ids"].shape[1]
        lp = logits_processor_fn(cur_bs) if logits_processor_fn else LogitsProcessorList()
        ctx = hook_context_fn(model, cur_bs, lp) if hook_context_fn else nullcontext()

        with ctx:
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.eos_token_id,
                    logits_processor=lp,
                )

        gen_seqs = out.sequences[:, input_len:]
        t_gen = len(out.scores)
        step_ent = np.zeros((cur_bs, t_gen), dtype=np.float32)
        for t in range(t_gen):
            step_ent[:, t] = compute_shannon_entropy(out.scores[t]).cpu().numpy()

        for i in range(cur_bs):
            ids_list = gen_seqs[i].tolist()
            if tokenizer.eos_token_id in ids_list:
                ids_list = ids_list[: ids_list.index(tokenizer.eos_token_id) + 1]

            s_idx, e_idx, finished = get_think_bounds(
                ids_list,
                prompt_has_think=has_think_flags[i],
                think_start_id=think_start_id,
                think_end_id=think_end_id,
            )
            think_cnt = max(0, e_idx - s_idx)
            valid_ent = (
                step_ent[i, s_idx : min(e_idx, t_gen)].tolist()
                if (s_idx != -1 and s_idx < e_idx)
                else []
            )
            full_text = tokenizer.decode(ids_list, skip_special_tokens=False)
            ans_part = full_text.split(THINK_END_TOKEN)[-1] if THINK_END_TOKEN in full_text else full_text
            pred = extract_boxed(ans_part)

            results.append(
                {
                    "idx": b_start + i,
                    "dataset": dataset_name,
                    "method": method_name,
                    "ground_truth": gts[i],
                    "model_answer": pred,
                    "is_correct": int(answers_match(pred, gts[i])),
                    "think_token_count": think_cnt,
                    "total_token_count": len(ids_list),
                    "finished_thinking": int(finished),
                    "mean_think_entropy": float(np.mean(valid_ent)) if valid_ent else 0.0,
                }
            )

        pd.DataFrame(results).to_csv(save_path, index=False)
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(results)


def load_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
) -> tuple[Any, Any]:
    """Load the model and left-padded tokenizer in float16 (CUDA) or float32 (CPU)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto" if device.startswith("cuda") else None,
    )
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()
    return model, tokenizer
