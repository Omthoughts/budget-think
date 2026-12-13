"""Logits processors for adaptive early-exit and reflection control in reasoning LLMs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from transformers import LogitsProcessor

THINK_START_ID: int = 151648
THINK_END_ID: int = 151649


def compute_shannon_entropy(scores: torch.Tensor) -> torch.Tensor:
    """Compute per-sequence Shannon entropy (in nats) from next-token logits in float32."""
    probs = torch.softmax(scores.float(), dim=-1)
    return (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1))


class DiminishingCriterionProcessor(LogitsProcessor):
    """Bio-inspired Diminishing Criterion Model (DCM) adaptive entropy early-exit processor.

    Starts with a strict entropy threshold ``tau_start`` so hard problems are not cut off
    prematurely, then relaxes linearly toward ``tau_end`` over ``horizon`` steps after
    ``min_think`` tokens (Ackerman, 2014). Once the rolling mean entropy stays below
    ``tau(t)`` for ``streak`` consecutive steps, forces ``</think>`` (``think_end_id``).
    """

    def __init__(
        self,
        think_end_id: int = THINK_END_ID,
        tau_start: float = 0.10,
        tau_end: float = 0.35,
        horizon: int = 500,
        window: int = 8,
        streak: int = 5,
        min_think: int = 48,
        batch_size: int | None = None,
        ban_reopen_think: bool = False,
        think_start_token_id: int = THINK_START_ID,
    ) -> None:
        self.think_end_id = int(think_end_id)
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.horizon = int(horizon)
        self.window = int(window)
        self.streak = int(streak)
        self.min_think = int(min_think)
        self.ban_reopen_think = bool(ban_reopen_think)
        self.think_start_token_id = int(think_start_token_id)

        self.in_think: list[bool] | None = None
        self.step: int = 0
        self.ent_hist: list[list[float]] = []
        self.low_streak: list[int] = []

        if batch_size is not None:
            self.reset(batch_size)

    def reset(self, batch_size: int) -> None:
        """Reset per-sequence tracking state for a new batch."""
        self.in_think = [True] * batch_size
        self.step = 0
        self.ent_hist = [[] for _ in range(batch_size)]
        self.low_streak = [0] * batch_size

    def current_tau(self, step: int | None = None) -> float:
        """Return the active entropy threshold ``tau(t)`` at step ``t``."""
        t = self.step if step is None else step
        progress = min(1.0, max(0.0, (t - self.min_think) / max(1, self.horizon)))
        return self.tau_start + (self.tau_end - self.tau_start) * progress

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.in_think is None or len(self.in_think) != input_ids.shape[0]:
            self.reset(input_ids.shape[0])
        assert self.in_think is not None

        self.step += 1
        ent = compute_shannon_entropy(scores)
        tau_t = self.current_tau(self.step)

        for b in range(input_ids.shape[0]):
            if self.in_think[b] and input_ids[b, -1].item() == self.think_end_id:
                self.in_think[b] = False
            if not self.in_think[b]:
                if self.ban_reopen_think:
                    scores[b, self.think_start_token_id] = float("-inf")
                continue

            self.ent_hist[b].append(float(ent[b].item()))
            if len(self.ent_hist[b]) > self.window:
                self.ent_hist[b].pop(0)

            if self.step >= self.min_think and len(self.ent_hist[b]) == self.window:
                if float(np.mean(self.ent_hist[b])) < tau_t:
                    self.low_streak[b] += 1
                else:
                    self.low_streak[b] = 0

                if self.low_streak[b] >= self.streak:
                    scores[b, :] = -1e9
                    scores[b, self.think_end_id] = 0.0
                    self.in_think[b] = False

        return scores


class StaticEntropyEarlyExitProcessor(DiminishingCriterionProcessor):
    """Fixed-threshold entropy early-exit baseline (``tau_start == tau_end == tau``)."""

    def __init__(
        self,
        think_end_id: int = THINK_END_ID,
        tau: float = 0.30,
        window: int = 8,
        streak: int = 5,
        min_think: int = 32,
        batch_size: int | None = None,
    ) -> None:
        self.tau = float(tau)
        super().__init__(
            think_end_id=think_end_id,
            tau_start=tau,
            tau_end=tau,
            horizon=1,
            window=window,
            streak=streak,
            min_think=min_think,
            batch_size=batch_size,
        )


class NoWaitProcessor(LogitsProcessor):
    """Published baseline (Wang et al., 2025): hard-ban reflection triggers inside ``<think>``."""

    def __init__(
        self,
        trigger_ids: Sequence[int],
        think_end_id: int = THINK_END_ID,
        batch_size: int | None = None,
    ) -> None:
        self.trigger_ids = list(trigger_ids)
        self.think_end_id = int(think_end_id)
        self.in_think: list[bool] | None = None
        if batch_size is not None:
            self.reset(batch_size)

    def reset(self, batch_size: int) -> None:
        """Reset per-sequence ``<think>`` tracking state for a new batch."""
        self.in_think = [True] * batch_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.in_think is None or len(self.in_think) != input_ids.shape[0]:
            self.reset(input_ids.shape[0])
        assert self.in_think is not None

        for b in range(input_ids.shape[0]):
            if self.in_think[b] and input_ids[b, -1].item() == self.think_end_id:
                self.in_think[b] = False
            if self.in_think[b] and self.trigger_ids:
                scores[b, self.trigger_ids] = -1e9
        return scores


class LogitSatiationProcessor(LogitsProcessor):
    """Entropy-gated progressive logit penalty on reflection trigger tokens.

    Preserves the first reflection trigger at full strength (``count == 0``), adds
    ``-alpha * count`` after each repeated trigger while entropy remains flat, and resets
    the fatigue counter to ``0`` on genuine uncertainty spikes (``H_t - ema_H > spike_delta``).
    """

    def __init__(
        self,
        trigger_ids: Sequence[int],
        think_end_id: int = THINK_END_ID,
        alpha: float = 2.5,
        ema_alpha: float = 0.2,
        spike_delta: float = 0.6,
        batch_size: int | None = None,
    ) -> None:
        self.trigger_ids = list(trigger_ids)
        self.trigger_set = set(self.trigger_ids)
        self.think_end_id = int(think_end_id)
        self.alpha = float(alpha)
        self.ema_alpha = float(ema_alpha)
        self.spike_delta = float(spike_delta)

        self.in_think: list[bool] | None = None
        self.counts: list[int] = []
        self.ema_ent: list[float | None] = []
        if batch_size is not None:
            self.reset(batch_size)

    def reset(self, batch_size: int) -> None:
        """Reset per-sequence trigger counts and entropy EMA for a new batch."""
        self.in_think = [True] * batch_size
        self.counts = [0] * batch_size
        self.ema_ent = [None] * batch_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.in_think is None or len(self.in_think) != input_ids.shape[0]:
            self.reset(input_ids.shape[0])
        assert self.in_think is not None

        ent = compute_shannon_entropy(scores)

        for b in range(input_ids.shape[0]):
            last_tid = int(input_ids[b, -1].item())
            if self.in_think[b] and last_tid == self.think_end_id:
                self.in_think[b] = False
            if not self.in_think[b]:
                continue

            e = float(ent[b].item())
            spike = False
            if self.ema_ent[b] is None:
                self.ema_ent[b] = e
            else:
                prev_ema = self.ema_ent[b]
                assert prev_ema is not None
                spike = (e - prev_ema) > self.spike_delta
                self.ema_ent[b] = self.ema_alpha * e + (1.0 - self.ema_alpha) * prev_ema

            if spike:
                self.counts[b] = 0
            elif last_tid in self.trigger_set:
                self.counts[b] += 1

            if self.counts[b] >= 1 and self.trigger_ids:
                scores[b, self.trigger_ids] -= self.alpha * self.counts[b]

        return scores
