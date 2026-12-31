import logging
import math
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)


def dict_add_prefix(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{k}": v for k, v in d.items()}


def compute_pass_rate(
    flat_rewards: list[float],
    group_size: int,
    num_groups: int | None = None,
    *,
    include_full_group: bool = False,
):
    if group_size == 1 and not include_full_group:
        return {}

    if num_groups is None:
        num_groups = len(flat_rewards) // group_size

    pass_rate_name_list = [2**i for i in range(int(math.log2(group_size)) + 1)]
    if include_full_group and pass_rate_name_list[-1] != group_size:
        pass_rate_name_list.append(group_size)

    assert len(flat_rewards) == num_groups * group_size, f"{len(flat_rewards)=} {num_groups=} {group_size=}"
    rewards_of_group = np.array(flat_rewards).reshape(num_groups, group_size)

    log_dict = {}
    for k in pass_rate_name_list:
        num_correct = np.sum(rewards_of_group == 1, axis=1)
        num_samples = np.full(num_groups, group_size)

        pass_k_estimates = _estimate_pass_at_k(num_samples, num_correct, k)

        pass_k = np.mean(pass_k_estimates)
        log_dict[f"pass@{k}"] = pass_k

    return log_dict


def training_pass_rates(groups, group_size, *, selected=None):
    """One verdict per attempt, equally weighted prompt slots, independent of row order."""
    counts = []
    missing = partial = 0
    for attempts in groups.values():
        rows = [a for a in attempts if selected is None or a.positions[0] in selected]
        if not rows:
            continue
        valid = [a.outcome for a in rows if a.outcome is not None]
        missing += len(rows) - len(valid)
        partial += sum(0 < value < 1 for value in valid)
        counts.append((len(valid), valid.count(1.0), rows[0].question))
    sizes = [n for n, _, _ in counts]
    result = {
        "slots": len(counts),
        "scored_attempts": sum(sizes),
        "missing_verdicts": missing,
        "partial_scores": partial,
        "min_scored_per_slot": min(sizes, default=0),
    }
    ks = {2**i for i in range(group_size.bit_length())} | {group_size}
    for k in sorted(ks):
        eligible = [(n, c, q) for n, c, q in counts if n >= k]
        result[f"coverage@{k}"] = len(eligible) / len(counts) if counts else 0.0
        if not eligible:
            continue
        n, c, questions = zip(*eligible, strict=True)
        values = _estimate_pass_at_k(n, c, k)
        result[f"pass@{k}"] = float(values.mean())
        if all(isinstance(q, (str, int)) for q in questions):
            by_question = {}
            for q, value in zip(questions, values, strict=True):
                by_question.setdefault(q, []).append(value)
            result[f"question_pass@{k}"] = float(np.mean([np.mean(v) for v in by_question.values()]))
    return result


def scheduled_attempt_metrics(data, partitions):
    """Aggregate admitted rows globally before a trajectory can straddle DP ranks.

    Each rank receives the same small summary. Sum lengths across segments,
    count a truncation anywhere, and take the shared outcome exactly once.
    """
    ids = data["rollout_ids"]
    selected = {i for part in partitions for i in part}
    rows = {}
    for i, rid in enumerate(ids):
        if i in selected:
            rows.setdefault(rid, []).append(i)
    if not rows:
        return {}
    result = {}
    for key in ("raw_reward", "rewards", "truncated", "response_lengths"):
        if key not in data:
            continue
        values = data[key]
        if key == "response_lengths":
            total = sum(values[i] for i in selected)
        elif key == "truncated":
            total = sum(any(values[i] for i in group) for group in rows.values())
        else:
            total = sum(values[group[0]] for group in rows.values())
        result[key] = float(total) / len(rows)
    return result


def _estimate_pass_at_k(num_samples, num_correct, k):
    """
    Estimates pass@k of each problem and returns them in an array.
    """

    def estimator(n, c, k):
        """
        Calculates 1 - comb(n - c, k) / comb(n, k).
        """
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples, num_correct, strict=False)])


def compute_statistics(values: list[float]) -> dict[str, float]:
    values = np.array(values)
    return {
        "mean": np.mean(values).item(),
        "median": np.median(values).item(),
        "max": np.max(values).item(),
        "min": np.min(values).item(),
    }


def compression_ratio(
    data: str | bytes,
    *,
    encoding: str = "utf-8",
    algorithm: Literal["zlib", "gzip", "bz2", "lzma"] = "zlib",
    level: int = 9,
) -> tuple[float, float]:
    if isinstance(data, str):
        raw = data.encode(encoding)
    else:
        raw = data

    original = len(raw)
    if original == 0:
        return float("inf"), 0.0

    if algorithm == "zlib":
        import zlib

        compressed = zlib.compress(raw, level)
    elif algorithm == "gzip":
        import gzip

        compressed = gzip.compress(raw, compresslevel=level)
    elif algorithm == "bz2":
        import bz2

        compressed = bz2.compress(raw, compresslevel=level)
    elif algorithm == "lzma":
        import lzma

        compressed = lzma.compress(raw, preset=level)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    comp_len = len(compressed)
    if comp_len == 0:
        return float("inf"), 100.0

    ratio = original / comp_len
    savings_pct = 100.0 * (1.0 - comp_len / original)
    return ratio, savings_pct


def has_repetition(text: str):
    if len(text) > 10000 and compression_ratio(text[-10000:])[0] > 10:
        return True
    else:
        return False


def compute_rollout_step(args, rollout_id):
    if args.wandb_always_use_train_step:
        return rollout_id * args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size
    return rollout_id
