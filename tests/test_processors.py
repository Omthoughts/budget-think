"""CPU-only unit tests for DCM, StaticEntropy, NoWait, and LogitSatiation processors."""

from __future__ import annotations

import math

import pytest
import torch

from dcm.processors import (
    THINK_END_ID,
    THINK_START_ID,
    DiminishingCriterionProcessor,
    LogitSatiationProcessor,
    NoWaitProcessor,
    StaticEntropyEarlyExitProcessor,
)


def _peaked_scores(vocab_size: int = 32, target_id: int = 5, peak: float = 40.0) -> torch.Tensor:
    """Create near-zero-entropy logits peaked at ``target_id``."""
    scores = torch.full((1, vocab_size), -peak, dtype=torch.float32)
    scores[0, target_id] = peak
    return scores


def _uniform_scores(vocab_size: int = 32) -> torch.Tensor:
    """Create maximum-entropy uniform logits (H = log(vocab_size))."""
    return torch.zeros((1, vocab_size), dtype=torch.float32)


def test_dcm_linear_tau_schedule() -> None:
    proc = DiminishingCriterionProcessor(
        think_end_id=THINK_END_ID,
        tau_start=0.10,
        tau_end=0.35,
        horizon=500,
        min_think=48,
    )
    assert proc.current_tau(1) == pytest.approx(0.10)
    assert proc.current_tau(48) == pytest.approx(0.10)
    assert proc.current_tau(48 + 250) == pytest.approx(0.225)
    assert proc.current_tau(48 + 500) == pytest.approx(0.35)
    assert proc.current_tau(2000) == pytest.approx(0.35)


def test_dcm_min_think_guard_and_streak_trigger_and_reset() -> None:
    vocab_size = 151660
    proc = DiminishingCriterionProcessor(
        think_end_id=THINK_END_ID,
        tau_start=0.10,
        tau_end=0.35,
        horizon=500,
        window=4,
        streak=3,
        min_think=10,
        batch_size=1,
    )
    input_ids = torch.tensor([[100]], dtype=torch.long)

    # Low-entropy steps BEFORE min_think must NOT trigger early exit
    for step in range(1, 10):
        out = proc(input_ids, _peaked_scores(vocab_size))
        assert out[0, THINK_END_ID].item() < 0.0
        assert proc.in_think == [True]
        assert proc.low_streak == [0]

    # At step 10, 11 (streak 1, 2) -> still not exited
    for expected_streak in (1, 2):
        out = proc(input_ids, _peaked_scores(vocab_size))
        assert proc.low_streak == [expected_streak]
        assert proc.in_think == [True]
        assert out[0, THINK_END_ID].item() < 0.0

    # At step 12 (streak == 3) -> forces THINK_END_ID (151649)
    out = proc(input_ids, _peaked_scores(vocab_size))
    assert proc.low_streak == [3]
    assert proc.in_think == [False]
    assert out[0, THINK_END_ID].item() == pytest.approx(0.0)
    assert out[0, 5].item() == pytest.approx(-1e9)
    assert torch.argmax(out[0]).item() == THINK_END_ID

    # Subsequent calls after exit must leave logits unmodified
    post_scores = _peaked_scores(vocab_size, target_id=7)
    post_out = proc(torch.tensor([[THINK_END_ID]], dtype=torch.long), post_scores.clone())
    assert torch.equal(post_out, post_scores)

    # reset() clears all per-sequence state cleanly
    proc.reset(batch_size=2)
    assert proc.step == 0
    assert proc.in_think == [True, True]
    assert proc.low_streak == [0, 0]
    assert proc.ent_hist == [[], []]


def test_static_entropy_processor_triggers_after_min_think() -> None:
    vocab_size = 151660
    proc = StaticEntropyEarlyExitProcessor(
        think_end_id=THINK_END_ID,
        tau=0.30,
        window=3,
        streak=2,
        min_think=5,
        batch_size=1,
    )
    input_ids = torch.tensor([[42]], dtype=torch.long)
    for _ in range(5):
        out = proc(input_ids, _peaked_scores(vocab_size))
    assert proc.low_streak == [1]
    assert proc.in_think == [True]

    out = proc(input_ids, _peaked_scores(vocab_size))
    assert proc.low_streak == [2]
    assert proc.in_think == [False]
    assert torch.argmax(out[0]).item() == THINK_END_ID


def test_nowait_processor_masks_only_inside_think() -> None:
    vocab_size = 151660
    triggers = [10, 20, 30]
    proc = NoWaitProcessor(trigger_ids=triggers, think_end_id=THINK_END_ID, batch_size=2)

    scores = torch.ones((2, vocab_size), dtype=torch.float32)
    input_ids = torch.tensor([[1], [THINK_END_ID]], dtype=torch.long)

    out = proc(input_ids, scores)
    # Seq 0 still in <think> -> trigger IDs masked to -1e9
    for tid in triggers:
        assert out[0, tid].item() == pytest.approx(-1e9)
        assert out[1, tid].item() == pytest.approx(1.0)
    assert out[0, 11].item() == pytest.approx(1.0)


def test_logit_satiation_progressive_penalty_and_spike_reset() -> None:
    vocab_size = 151660
    triggers = [10, 20]
    proc = LogitSatiationProcessor(
        trigger_ids=triggers,
        think_end_id=THINK_END_ID,
        alpha=2.5,
        ema_alpha=0.2,
        spike_delta=0.6,
        batch_size=1,
    )

    # Step 1: initial low-entropy step (non-trigger) sets EMA ~ 0
    out1 = proc(torch.tensor([[1]]), _peaked_scores(vocab_size))
    assert proc.counts == [0]
    assert out1[0, 10].item() == pytest.approx(-40.0)

    # Step 2: first reflection trigger -> count=1, penalty = -2.5
    s2 = torch.zeros((1, vocab_size), dtype=torch.float32)
    s2[0, 5] = 40.0
    out2 = proc(torch.tensor([[10]]), s2)
    assert proc.counts == [1]
    assert out2[0, 10].item() == pytest.approx(-2.5)
    assert out2[0, 20].item() == pytest.approx(-2.5)

    # Step 3: repeated reflection trigger under flat entropy -> count=2, penalty = -5.0
    s3 = torch.zeros((1, vocab_size), dtype=torch.float32)
    s3[0, 5] = 40.0
    out3 = proc(torch.tensor([[20]]), s3)
    assert proc.counts == [2]
    assert out3[0, 10].item() == pytest.approx(-5.0)

    # Step 4: genuine high-entropy spike (uniform logits -> H = log(151660) >> 0.6) resets count to 0
    uniform = _uniform_scores(vocab_size)
    assert math.log(vocab_size) > 10.0
    out4 = proc(torch.tensor([[10]]), uniform)
    assert proc.counts == [0]
    assert out4[0, 10].item() == pytest.approx(0.0)


def test_dcm_v2_ban_reopen_think_default_disabled() -> None:
    vocab_size = 151660
    proc = DiminishingCriterionProcessor(
        think_end_id=THINK_END_ID,
        tau_start=0.10,
        tau_end=0.35,
        horizon=500,
        window=3,
        streak=2,
        min_think=5,
        batch_size=1,
    )
    assert proc.ban_reopen_think is False
    assert proc.think_start_token_id == THINK_START_ID

    # Natural </think> exit leaves post-exit scores (including THINK_START_ID) untouched
    post_scores = _peaked_scores(vocab_size, target_id=THINK_START_ID)
    out = proc(torch.tensor([[THINK_END_ID]], dtype=torch.long), post_scores.clone())
    assert proc.in_think == [False]
    assert torch.equal(out, post_scores)


def test_dcm_v2_ban_reopen_think_masks_only_after_exit() -> None:
    vocab_size = 151660
    proc = DiminishingCriterionProcessor(
        think_end_id=THINK_END_ID,
        tau_start=0.10,
        tau_end=0.35,
        horizon=500,
        window=3,
        streak=2,
        min_think=5,
        batch_size=2,
        ban_reopen_think=True,
    )
    assert proc.ban_reopen_think is True

    # Before </think>: seq 0 still inside <think>, seq 1 exits naturally via THINK_END_ID
    s1 = _uniform_scores(vocab_size).repeat(2, 1)
    s1[0, THINK_START_ID] = 3.5
    s1[1, THINK_START_ID] = 3.5
    out1 = proc(torch.tensor([[42], [THINK_END_ID]], dtype=torch.long), s1)

    assert proc.in_think == [True, False]
    assert out1[0, THINK_START_ID].item() == pytest.approx(3.5)
    assert out1[1, THINK_START_ID].item() == float("-inf")
    assert out1[1, 5].item() == pytest.approx(0.0)

    # Next steps before seq 0 exits: seq 0 remains unmasked, seq 1 remains masked
    for _ in range(3):
        s_loop = _peaked_scores(vocab_size, target_id=7).repeat(2, 1)
        s_loop[:, THINK_START_ID] = 2.0
        out_loop = proc(torch.tensor([[42], [99]], dtype=torch.long), s_loop)
        assert out_loop[0, THINK_START_ID].item() == pytest.approx(2.0)
        assert out_loop[1, THINK_START_ID].item() == float("-inf")

    # Step 5 & 6: seq 0 triggers DCM forced </think> on step 6
    s_trig1 = _peaked_scores(vocab_size, target_id=7).repeat(2, 1)
    s_trig1[:, THINK_START_ID] = 2.0
    out_trig1 = proc(torch.tensor([[42], [99]], dtype=torch.long), s_trig1)
    assert proc.in_think == [True, False]
    assert out_trig1[0, THINK_START_ID].item() == pytest.approx(2.0)

    s_trig2 = _peaked_scores(vocab_size, target_id=7).repeat(2, 1)
    out_trig2 = proc(torch.tensor([[42], [99]], dtype=torch.long), s_trig2)
    assert proc.in_think == [False, False]
    assert torch.argmax(out_trig2[0]).item() == THINK_END_ID

    # Subsequent decode step after DCM-forced </think>: both sequences mask THINK_START_ID to -inf
    s_post = _peaked_scores(vocab_size, target_id=7).repeat(2, 1)
    s_post[:, THINK_START_ID] = 5.0
    out_post = proc(torch.tensor([[THINK_END_ID], [100]], dtype=torch.long), s_post)
    assert out_post[0, THINK_START_ID].item() == float("-inf")
    assert out_post[1, THINK_START_ID].item() == float("-inf")
    assert out_post[0, 7].item() == pytest.approx(40.0)
