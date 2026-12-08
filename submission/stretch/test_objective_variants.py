"""Tests verifying hand-worked examples for Bonus S4 objective variants."""

import math

import pytest

from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_loss,
    sequence_level_is_loss,
)


def test_dr_grpo_advantages_hand_worked():
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    adv, zero_frac = dr_grpo_advantages(rewards, G=4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0], abs=1e-12)
    assert zero_frac == pytest.approx(0.5, abs=1e-12)


def test_dr_grpo_loss_hand_worked():
    ratios = [[1.25], [1.0, 1.0, 1.0]]
    advantages = [1.0, -1.0]
    mask = [[1], [1, 1, 1]]
    loss = dr_grpo_loss(
        ratios, advantages, mask, max_completion_length=4, eps_low=0.2, eps_high=0.2
    )
    # (-1.2 + 3 * 1.0) / (2 * 4) = 1.8 / 8 = 0.225
    assert loss == pytest.approx(0.225, abs=1e-12)


def test_dr_grpo_loss_respects_mask_and_clip_higher():
    ratios = [[1.25, 99.0], [0.75, 1.0]]
    advantages = [1.0, -1.0]
    mask = [[1, 0], [1, 1]]
    # seq 0 (masked token ignored): -min(1.25, 1.28) = -1.25
    # seq 1: clipped(0.75)->0.8; -min(0.75*-1, 0.8*-1) = 0.8; token 2: 1.0
    # sum = -1.25 + 0.8 + 1.0 = 0.55; denom = 2 * 4 = 8 -> 0.06875
    loss = dr_grpo_loss(
        ratios, advantages, mask, max_completion_length=4, eps_low=0.2, eps_high=0.28
    )
    assert loss == pytest.approx(0.55 / 8, abs=1e-12)


def test_sequence_level_is_loss_hand_worked():
    ratios = [[1.44, 1.0], [0.81, 1.0]]
    advantages = [1.0, -1.0]
    mask = [[1, 1], [1, 1]]
    loss = sequence_level_is_loss(ratios, advantages, mask, eps_low=0.2, eps_high=0.2)
    # seq 0: sqrt(1.44) = 1.2 -> -1.2; seq 1: sqrt(0.81) = 0.9 -> +0.9; mean = -0.15
    assert loss == pytest.approx(-0.15, abs=1e-12)


def test_sequence_level_is_clipping_and_empty_mask():
    ratios = [[2.0, 2.0, 0.5], [1.5, 1.5]]
    advantages = [1.0, -1.0]
    mask = [[1, 1, 0], [0, 0]]
    # seq 0: active ratios [2.0, 2.0] -> geom mean 2.0, clipped to 1.2 -> -1.2
    # seq 1: zero active mask -> 0.0
    # mean = -0.6
    loss = sequence_level_is_loss(ratios, advantages, mask, eps_low=0.2, eps_high=0.2)
    assert loss == pytest.approx(-0.6, abs=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        dr_grpo_advantages([1.0, 2.0], G=3)
    with pytest.raises(ValueError):
        dr_grpo_loss([[0.0]], [1.0], [[1]], max_completion_length=4)
    with pytest.raises(ValueError):
        sequence_level_is_loss([[1.0]], [math.nan], [[1]])
