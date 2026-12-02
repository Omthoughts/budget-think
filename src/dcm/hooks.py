"""PyTorch forward hooks for reproducing the ASLI embedding-layer RMSNorm negative result."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor

from .processors import THINK_END_ID, compute_shannon_entropy


class ASLIStateTracker(LogitsProcessor):
    """Tracks per-sequence ``<think>`` boundaries and entropy spikes for embedding hooks."""

    def __init__(
        self,
        think_end_id: int = THINK_END_ID,
        ema_alpha: float = 0.2,
        spike_delta: float = 0.6,
        batch_size: int | None = None,
    ) -> None:
        self.think_end_id = int(think_end_id)
        self.ema_alpha = float(ema_alpha)
        self.spike_delta = float(spike_delta)
        self.in_think: list[bool] | None = None
        self.ema_ent: list[float | None] = []
        self.recent_spike: list[bool] = []
        if batch_size is not None:
            self.reset(batch_size)

    def reset(self, batch_size: int) -> None:
        """Reset per-sequence EMA entropy and spike flags for a new batch."""
        self.in_think = [True] * batch_size
        self.ema_ent = [None] * batch_size
        self.recent_spike = [False] * batch_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.in_think is None or len(self.in_think) != input_ids.shape[0]:
            self.reset(input_ids.shape[0])
        assert self.in_think is not None

        ent = compute_shannon_entropy(scores)
        for b in range(input_ids.shape[0]):
            if self.in_think[b] and input_ids[b, -1].item() == self.think_end_id:
                self.in_think[b] = False

            e = float(ent[b].item())
            if self.ema_ent[b] is None:
                self.ema_ent[b] = e
                self.recent_spike[b] = False
            else:
                prev_ema = self.ema_ent[b]
                assert prev_ema is not None
                self.recent_spike[b] = (e - prev_ema) > self.spike_delta
                self.ema_ent[b] = self.ema_alpha * e + (1.0 - self.ema_alpha) * prev_ema
        return scores


class ASLIFastEmbeddingHook:
    """Embedding-layer semantic satiation hook (reproduces RMSNorm scale-invariance).

    Attaches a forward hook to ``model.model.embed_tokens`` that scales repeated
    reflection-trigger embeddings by ``gamma ** (count - 1)`` when entropy is flat.
    Because Qwen2/Transformer blocks immediately apply Layer-0 RMSNorm, positive
    scalar attenuation is erased before self-attention (see ``NOTES.md``).
    """

    def __init__(
        self,
        trigger_ids: Sequence[int],
        gamma: float = 0.7,
        tracker: ASLIStateTracker | None = None,
        think_end_id: int = THINK_END_ID,
    ) -> None:
        self.trigger_set = set(trigger_ids)
        self.gamma = float(gamma)
        self.tracker = tracker if tracker is not None else ASLIStateTracker(think_end_id=think_end_id)

    @contextmanager
    def attach(self, model: torch.nn.Module, batch_size: int) -> Iterator[ASLIFastEmbeddingHook]:
        """Context manager attaching the forward hook to ``model.model.embed_tokens``."""
        self.tracker.reset(batch_size)
        counts = [0] * batch_size

        def hook_fn(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            input_ids = inputs[0]
            if input_ids.shape[1] != 1:
                return output

            modified: torch.Tensor | None = None
            assert self.tracker.in_think is not None
            for b in range(input_ids.shape[0]):
                if b >= len(self.tracker.in_think) or not self.tracker.in_think[b]:
                    continue
                tid = int(input_ids[b, 0].item())
                if tid in self.trigger_set:
                    if self.tracker.recent_spike[b]:
                        counts[b] = 1
                    else:
                        counts[b] += 1
                    if counts[b] >= 2:
                        scale = self.gamma ** (counts[b] - 1)
                        if modified is None:
                            modified = output.clone()
                        modified[b, 0, :] = modified[b, 0, :] * scale
            return modified if modified is not None else output

        embed_layer = model.model.embed_tokens
        handle = embed_layer.register_forward_hook(hook_fn)
        try:
            yield self
        finally:
            handle.remove()
