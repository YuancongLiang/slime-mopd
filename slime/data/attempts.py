"""Admission of training attempts before any reward transformation or DP split."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

import numpy as np

from slime.utils.types import Sample


@dataclass
class Attempt:
    group: int
    positions: list[int] = field(default_factory=list)
    outcome: float | None = None
    question: str | int | None = None


def attempt_key(sample, position):
    """Match admission identity without coalescing anonymous or repeated question IDs."""
    rid = getattr(sample, "rollout_id", None)
    if rid is None:
        rid = getattr(sample, "index", None)
    return ("rollout", rid) if rid is not None else ("position", position)


def group_attempts(samples):
    """Collect even interleaved segments in first-seen order, scoped to their prompt slot."""
    groups = {}
    for i, sample in enumerate(samples):
        key = (getattr(sample, "group_index", None), attempt_key(sample, i))
        groups.setdefault(key, []).append(sample)
    return list(groups.values())


def record_segment_count(result):
    """Capture the producer's count before a filter can lose an entire suffix."""
    if isinstance(result, list) and any("generation_segment" in (s.metadata or {}) for s in result):
        for sample in result:
            sample.metadata = dict(sample.metadata or {})
            sample.metadata.setdefault("episode_segments", len(result))


def _check_segment(sample, rid, count, require_probs):
    meta = sample.metadata or {}
    index = meta.get("generation_segment")
    size = meta.get("episode_segments")
    if type(size) is not int or size != count or type(index) is not int or not 0 <= index < size:
        raise ValueError(f"Incomplete rollout {rid}: segment {index!r}, declared {size!r}, received {count}")
    if sample.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED):
        raise ValueError(f"Nonterminal segment {index} of rollout {rid}")
    length = sample.response_length
    if length <= 0 or length >= len(sample.tokens):
        raise ValueError(f"Invalid response length for rollout {rid} segment {index}")
    if sample.loss_mask is not None:
        mask = np.asarray(sample.loss_mask)
        if mask.shape != (length,) or not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"Invalid loss mask for rollout {rid} segment {index}")
    if require_probs or sample.rollout_log_probs is not None:
        probs = np.asarray(sample.rollout_log_probs)
        if probs.shape != (length,) or probs.dtype.kind not in "fiu" or not np.isfinite(probs).all():
            raise ValueError(f"Invalid action logprobs for rollout {rid} segment {index}")
    return index


def _score(sample, args, rid):
    meta = sample.metadata or {}
    key = getattr(args, "reward_key", None)
    value = sample.reward
    if key:
        value = value.get(key) if isinstance(value, dict) else None
    diagnostic = getattr(args, "opd_objective", None) == "full_vocab_reverse_kl"
    if meta.get("reward_valid", True) is not True:
        if diagnostic:
            return None
        raise ValueError(f"Invalid verdict for rollout {rid}")
    if value is None:
        if diagnostic or getattr(args, "loss_type", None) == "sft_loss":
            return None
        raise ValueError(f"Missing reward for rollout {rid}")
    # A custom reward hook may consume a vector/dict of task-specific scores.
    if (
        isinstance(value, dict)
        and not key
        and (
            getattr(args, "custom_reward_post_process_path", None)
            or getattr(args, "custom_convert_samples_to_train_data_path", None)
        )
    ):
        return None
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Invalid reward for rollout {rid}")
    raw = meta.get("raw_reward", meta.get("environment_reward", value) if diagnostic else value)
    if isinstance(raw, dict) and key:
        raw = raw.get(key)
    if not isinstance(raw, Real) or not isfinite(raw):
        if diagnostic and raw is None:
            return None
        raise ValueError(f"Invalid raw reward for rollout {rid}")
    return float(raw)


def _verify_receipts(meta, rid, group, outcome):
    """Optional out-of-order judge receipts. Identical retransmissions are idempotent."""
    if "score_receipts" not in meta:
        return
    receipts = meta["score_receipts"]
    if not isinstance(receipts, list) or not receipts or outcome is None:
        raise ValueError(f"Missing score receipt for rollout {rid}")
    identity = {"rollout_id": rid, "slot": group}
    for key in ("run_id", "sample_id", "attempt", "request_id"):
        if key in meta:
            identity[key] = meta[key]
    for receipt in receipts:
        if not isinstance(receipt, dict) or any(
            k not in receipt or type(receipt[k]) is not type(v) or receipt[k] != v for k, v in identity.items()
        ):
            raise ValueError(f"Misbound score receipt for rollout {rid}")
        if receipt != receipts[0] or receipt.get("valid") is not True or receipt.get("score") != outcome:
            raise ValueError(f"Conflicting or invalid score receipt for rollout {rid}")


def validate_gspo_segments(args, rollout_ids):
    if (
        getattr(args, "opd_objective", None) != "full_vocab_reverse_kl"
        and getattr(args, "advantage_estimator", None) == "gspo"
        and getattr(args, "gspo_ratio_scope", "trajectory") == "trajectory"
        and len(set(rollout_ids)) != len(rollout_ids)
    ):
        raise ValueError(
            "GSPO cannot compute a trajectory ratio across multiple training segments. "
            "Use --gspo-ratio-scope segment for a separate ratio per segment, or emit one row per trajectory."
        )


def admit_attempts(args, samples):
    """Use the batch-scoped trajectory ID for both the loss denominator and pass@k."""
    if not samples:
        raise ValueError("Cannot train on an empty rollout batch")
    ids = [s.rollout_id if s.rollout_id is not None else s.index for s in samples]
    validate_gspo_segments(args, [rid for rid in ids if rid is not None])
    reserved = set(ids)
    next_id = 0
    groups = defaultdict(list)
    positions = defaultdict(list)
    grouped = any(s.group_index is not None for s in samples)
    k = getattr(args, "n_samples_per_prompt", None)
    require_probs = getattr(args, "use_rollout_logprobs", False) or any(
        s.rollout_log_probs is not None for s in samples
    )
    declared = False
    for i, sample in enumerate(samples):
        meta = sample.metadata or {}
        segmented = "generation_segment" in meta or "episode_segments" in meta
        declared |= segmented or "slot" in meta
        if grouped and sample.group_index is None:
            raise ValueError("Missing group_index in a grouped rollout batch")
        if ids[i] is None:
            if segmented:
                raise ValueError("Segmented rollout requires rollout_id or index")
            while next_id in reserved:
                next_id += 1
            ids[i] = next_id
            next_id += 1
        positions[ids[i]].append(i)

    draws, tasks = {}, {}
    runs = set()
    for ordinal, (rid, indices) in enumerate(positions.items()):
        first = samples[indices[0]]
        group = first.group_index if grouped else ordinal // (k or len(positions))
        meta = first.metadata or {}
        attempt = Attempt(group, indices, _score(first, args, rid), meta.get("sample_id"))
        groups[group].append(attempt)
        segmented = any(
            "generation_segment" in (samples[i].metadata or {}) or "episode_segments" in (samples[i].metadata or {})
            for i in indices
        )
        seen = set()
        for i in indices:
            s = samples[i]
            m = s.metadata or {}
            if (
                m.get("score_rollout_id", rid) != rid
                or m.get("slot", group) != group
                or s.group_index != first.group_index
            ):
                raise ValueError(f"Misbound score or group for rollout {rid}")
            if any(
                m.get(key) != meta.get(key)
                for key in ("sample_id", "task_id", "run_id", "slot", "attempt", "episode_status", "score_rollout_id")
            ):
                raise ValueError(f"Inconsistent segment identity for rollout {rid}")
            if i != indices[0] and (
                _score(s, args, rid) != attempt.outcome or s.get_reward_value(args) != first.get_reward_value(args)
            ):
                raise ValueError(f"Inconsistent segment reward for rollout {rid}")
            _verify_receipts(m, rid, group, attempt.outcome)
            if segmented:
                if bool(s.weight_versions) != bool(first.weight_versions) or (
                    s.weight_versions and any(v is None or not str(v).strip() for v in s.weight_versions)
                ):
                    raise ValueError(f"Missing segment weight version for rollout {rid}")
                if s.label != first.label:
                    raise ValueError(f"Inconsistent task label for rollout {rid}")
                index = _check_segment(s, rid, len(indices), require_probs)
                if index in seen:
                    raise ValueError(f"Duplicate segment {index} of rollout {rid}")
                seen.add(index)
        if "run_id" in meta:
            runs.add(meta["run_id"])
        if grouped and (segmented or "slot" in meta):
            task = (meta.get("sample_id"), meta.get("task_id"))
            if tasks.setdefault(group, task) != task:
                raise ValueError(f"Mixed tasks in prompt slot {group}")
        if "slot" in meta and "attempt" in meta:
            draw = (group, meta["attempt"])
            if draws.setdefault(draw, rid) != rid:
                raise ValueError(f"Duplicate draw in prompt slot {group}")
    if len(runs) > 1 or (runs and any("run_id" not in (s.metadata or {}) for s in samples)):
        raise ValueError("Mixed run identities in a training batch")
    if k and (grouped or declared) and getattr(args, "opd_objective", None) != "full_vocab_reverse_kl":
        expected = getattr(args, "rollout_batch_size", None)
        if declared and expected and len(groups) != expected:
            raise ValueError(f"Incomplete prompt plan: expected {expected} slots, got {len(groups)}")
        for group, attempts in groups.items():
            if len(attempts) > k or (len(attempts) < k and not getattr(args, "allow_partial_rollout_groups", False)):
                raise ValueError(
                    f"Incomplete or oversized prompt group {group}: expected {k}, got {len(attempts)} attempts"
                )
    return ids, groups
