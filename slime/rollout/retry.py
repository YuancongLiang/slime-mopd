"""Per-batch prompt-group admission and bounded replacement sampling."""

import math
from collections import Counter
from numbers import Real

from slime.utils.types import Sample


def invalid_reason(sample: Sample, reward_key=None):
    """A zero task reward and a normally truncated response are valid outcomes."""
    error = sample.metadata.get("rollout_error") if isinstance(sample.metadata, dict) else None
    if error:
        return str(error)
    if sample.status in (Sample.Status.ABORTED, Sample.Status.FAILED):
        return sample.status.value
    if sample.remove_sample:
        return "removed"
    reward = sample.reward
    if isinstance(reward, dict) and reward_key:
        reward = reward.get(reward_key)
    if isinstance(reward, Real) and not math.isfinite(reward):
        return "non_finite_reward"
    return None


class ResamplingBudget:
    """Count rejected groups, including those discarded by user filters.

    A synchronous initial oversampling batch has a built-in surplus. Further
    draws are capped, even when successes keep resetting the failure streak.
    """

    def __init__(self, args, rollout_id, *, initial_surplus=0):
        self.rollout_id = rollout_id
        self.max_consecutive = getattr(args, "rollout_max_consecutive_failures", 32)
        self.max_extra = getattr(args, "rollout_max_resample_groups", None)
        if self.max_extra is None:
            self.max_extra = max(64, 8 * args.rollout_batch_size)
        if self.max_consecutive <= 0 or self.max_extra < 0:
            raise ValueError("rollout_max_consecutive_failures must be positive and rollout_max_resample_groups >= 0")
        self.max_drops = initial_surplus + self.max_extra
        self.consecutive = self.dropped = 0
        self.reasons = Counter()
        self.evidence = {}

    def accept(self):
        self.consecutive = 0

    def reject(self, verdict):
        self.consecutive += 1
        self.dropped += 1
        for reason, path in verdict.failures or [(verdict.reason or "dynamic_filter", None)]:
            self.reasons[reason] += 1
            if path:
                self.evidence[reason] = path
        if self.consecutive >= self.max_consecutive:
            self.exhausted("consecutive failures")
        if self.dropped > self.max_drops:
            self.exhausted("total resampling")

    def exhausted(self, limit):
        raise RuntimeError(
            f"Rollout {self.rollout_id} resampling budget exhausted ({limit}): "
            f"consecutive={self.consecutive}/{self.max_consecutive}, dropped={self.dropped}, "
            f"max_resample_groups={self.max_extra}, reasons={dict(self.reasons)}, evidence={self.evidence}"
        )
