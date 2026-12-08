"""Bonus S4: Alternative RLVR objectives (Dr. GRPO & Sequence-level IS)."""

import math
import statistics

from rlvr.objectives import clipped_token_loss


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_token_batch(
    ratios: list[list[float]],
    advantages: list[float],
    mask: list[list[int]],
) -> None:
    if (
        not isinstance(ratios, list)
        or not isinstance(advantages, list)
        or not isinstance(mask, list)
        or not (len(ratios) == len(advantages) == len(mask))
    ):
        raise ValueError("Batch dimensions must match across ratios, advantages, and mask.")
    for row_r, adv, row_m in zip(ratios, advantages, mask):
        if not _is_finite_number(adv):
            raise ValueError("Advantages must be finite numbers (not bool).")
        if (
            not isinstance(row_r, list)
            or not isinstance(row_m, list)
            or len(row_r) != len(row_m)
        ):
            raise ValueError("Per-sequence ratio and mask lengths must match.")
        if any(not _is_finite_number(r) or r <= 0 for r in row_r):
            raise ValueError("Importance ratios must be strictly positive finite numbers.")
        if any(type(m) is not int or m not in (0, 1) for m in row_m):
            raise ValueError("Mask entries must be int 0 or 1.")


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO group advantages without std normalization.

    Dr. GRPO (Liu et al., 2025) removes the group std denominator to eliminate
    difficulty-level scaling bias: A_i = r_i - mean(group).
    Returns (advantages, zero_std_fraction).

    Hand-worked example:
        rewards = [1.0, 0.0, 0.0, 1.0], G = 4
        mean = 0.5 -> advantages = [0.5, -0.5, -0.5, 0.5], zero_std_frac = 0.0.
    """
    if (
        not isinstance(rewards, list)
        or any(not _is_finite_number(r) for r in rewards)
        or type(G) is not int
        or G < 1
        or len(rewards) % G != 0
    ):
        raise ValueError("Invalid Dr. GRPO advantage inputs.")
    if not rewards:
        return [], 0.0
    advantages: list[float] = []
    zero_groups = 0
    for start in range(0, len(rewards), G):
        group = rewards[start : start + G]
        avg = statistics.mean(group)
        std = statistics.stdev(group) if G > 1 else 0.0
        zero_groups += int(std <= 1e-8)
        advantages.extend(r - avg for r in group)
    return advantages, zero_groups / (len(rewards) // G)


def dr_grpo_loss(
    ratios: list[list[float]],
    advantages: list[float],
    mask: list[list[int]],
    max_completion_length: int,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> float:
    """Compute Dr. GRPO batch loss normalized by fixed constant B * max_completion_length.

    Unlike GRPO (which divides each sequence by its own active length |y_i|, creating
    response-length bias), Dr. GRPO divides the sum of masked per-token clipped losses
    across all B completions by the constant B * L_max:
        L = (1 / (B * L_max)) * sum_i sum_{t: m_{i,t}=1} clipped_token_loss(r_{i,t}, A_i)

    Hand-worked example:
        ratios = [[1.25], [1.0, 1.0, 1.0]], advantages = [1.0, -1.0], mask = [[1], [1, 1, 1]],
        max_completion_length = 4, eps_low = 0.2, eps_high = 0.2:
        - seq 0 (A=1.0, r=1.25 -> clipped to 1.2): token loss = -1.2
        - seq 1 (A=-1.0, r=1.0): 3 tokens each with loss = 1.0 -> sum = 3.0
        - total sum = -1.2 + 3.0 = 1.8; denominator = 2 * 4 = 8 -> 1.8 / 8 = 0.225.
    """
    _validate_token_batch(ratios, advantages, mask)
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive int.")
    if not ratios:
        return 0.0
    total = 0.0
    for row_r, adv, row_m in zip(ratios, advantages, mask):
        for r, m in zip(row_r, row_m):
            if m:
                total += clipped_token_loss(r, adv, eps_low=eps_low, eps_high=eps_high)
    return total / (len(ratios) * max_completion_length)


def sequence_level_is_loss(
    ratios: list[list[float]],
    advantages: list[float],
    mask: list[list[int]],
    eps_low: float = 0.2,
    eps_high: float = 0.2,
) -> float:
    """Compute sequence-level importance sampling clipped loss (GSPO-style).

    For each sequence i with active token count |y_i| = sum_t m_{i,t} > 0, computes the
    length-normalized sequence importance ratio (geometric mean of per-token ratios):
        s_i = exp( (1 / |y_i|) * sum_{t: m_{i,t}=1} log(r_{i,t}) )
    and applies PPO clipping at the sequence level:
        L_i = -min(s_i * A_i, clip(s_i, 1 - eps_low, 1 + eps_high) * A_i)
    Sequences with zero active mask tokens contribute 0.0. Returns mean over B sequences.

    Hand-worked example:
        ratios = [[1.44, 1.0], [0.81, 1.0]], advantages = [1.0, -1.0], mask = [[1, 1], [1, 1]],
        eps_low = 0.2, eps_high = 0.2:
        - seq 0: s_0 = sqrt(1.44 * 1.0) = 1.20; A_0 = 1.0 -> L_0 = -1.20
        - seq 1: s_1 = sqrt(0.81 * 1.0) = 0.90; A_1 = -1.0 -> L_1 = -min(-0.90, -0.90) = 0.90
        - batch mean = (-1.20 + 0.90) / 2 = -0.15.
    """
    _validate_token_batch(ratios, advantages, mask)
    if not ratios:
        return 0.0
    seq_losses: list[float] = []
    for row_r, adv, row_m in zip(ratios, advantages, mask):
        active_logs = [math.log(r) for r, m in zip(row_r, row_m) if m]
        if not active_logs:
            seq_losses.append(0.0)
            continue
        seq_ratio = math.exp(sum(active_logs) / len(active_logs))
        seq_losses.append(clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high))
    return sum(seq_losses) / len(seq_losses)
