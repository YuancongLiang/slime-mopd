"""Bounded fully-async admission, independent of the service failure budget."""

from __future__ import annotations

import asyncio
import copy
from collections import Counter

from slime.data.rewind import fresh_samples
from slime.data.transport import discard_rollout_group, release_rollout_publications
from slime.rollout.base_types import iter_samples, should_requeue_interrupted_group
from slime.utils.http_utils import current_generation
from slime.utils.staleness import (
    check_version_floor,
    group_staleness,
    oldest_group_version,
    published_version,
    require_version,
    staleness_enabled,
)
from slime.utils.types import Sample


def generated_tokens(group):
    # Exclude environment/tool observations. A partial retry masks old policy
    # tokens for training, but those tokens still cost generation compute.
    return sum(
        s._generated_tokens if hasattr(s, "_generated_tokens") else s.effective_response_length
        for s in iter_samples(group)
    )


def prompt_snapshot(group):
    """Capture before user hooks mutate the prompt or fan it out into segments."""
    first = next(iter_samples(group))
    if hasattr(first, "_queue_original_input"):
        return None  # Straw already owns a durable, immutable copy.
    original = vars(first).pop("_staleness_prompt", None)
    if original is not None:
        return original
    if all(
        s.status == Sample.Status.PENDING and not s.response_length and not s.weight_versions
        for s in iter_samples(group)
    ):
        return copy.deepcopy(group)
    # Legacy flat partials only retained the input fields on the Sample.
    return fresh_samples([next(iter_samples(attempt)) for attempt in group])


def return_stale_group(args, source, group, *, original=None, early=False, observed=0):
    """Discard a whole generation, preserving only prompt identity and queue ownership.

    For an active Straw lease, add_samples yields a fresh input atomically. For
    a committed result it creates a delivery linked to the immutable receipt.
    The old result will be acknowledged along with its replacement.
    """
    discarded = max(generated_tokens(group), observed)
    saved = 0
    if early:
        limit = getattr(args, "rollout_max_response_len", None) or 0
        unfinished = [
            a
            for a in group
            if any(s.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for s in iter_samples(a))
        ]
        finished_tokens = generated_tokens(group) - generated_tokens(unfinished)
        saved = max(0, len(unfinished) * limit - (discarded - finished_tokens))
    if getattr(args, "stale_rollout_action", "requeue") == "drop":
        discard_rollout_group(group, args, "stale", controller=getattr(source, "controller", None))
    else:
        first = next(iter_samples(group))
        reference = getattr(first, "_queue_original_input", None)
        if reference is not None:
            original = reference.load()
        elif original is None:
            original = prompt_snapshot(group)
        if len(original) != args.n_samples_per_prompt:
            raise ValueError("Cannot reconstruct the original stale prompt group")
        for prompt in original:
            if not isinstance(prompt, Sample) or prompt.response_length or prompt.weight_versions:
                raise ValueError("Stale prompt snapshot contains generated state")
            for key in ("_queue_lease", "_queue_receipt", "_queue_source_positions", "_queue_original_input"):
                vars(prompt).pop(key, None)
                if hasattr(first, key):
                    setattr(prompt, key, getattr(first, key))
        release_rollout_publications(group, args)
        # An explicitly discarded draw can start a fresh isolated episode.
        # A transport retry or a restored lease must retain its original key.
        getattr(source, "add_stale_samples", source.add_samples)([original])
    # Plain scalars survive both the local ready queue and Straw's explicit codec.
    return {"discarded_tokens": discarded, "early_abort_groups": int(early), "estimated_saved_tokens": saved}


def accepted_age_counts(groups, version, limit):
    """Bucket the samples actually kept by the dynamic or batch filter."""
    counts = {f"rollout/staleness/accepted_age_{age}": 0 for age in (0, 1, 2, "3_plus")}
    for sample in iter_samples(groups):
        age = group_staleness(sample, version)
        if age > limit:
            raise ValueError(f"Filter returned stale sample {sample.index}")
        counts[f"rollout/staleness/accepted_age_{age if age < 3 else '3_plus'}"] += 1
    return counts


class StalenessBudget:
    def __init__(self, args, rollout_id):
        self.version = published_version(args)
        self.limit = args.max_rollout_staleness
        self.maximum = getattr(args, "max_stale_rollout_groups", None)
        if self.maximum is None:
            self.maximum = max(64, 8 * args.rollout_batch_size)
        self.rollout_id = rollout_id
        self.counts = Counter(rejected_groups=0, discarded_tokens=0, early_abort_groups=0, estimated_saved_tokens=0)
        self.accepted = Counter()

    def stale(self, group):
        return group_staleness(group, self.version) > self.limit

    def reject(self, event):
        self.counts.update(event)
        self.counts["rejected_groups"] += 1
        if self.counts["rejected_groups"] > self.maximum:
            raise RuntimeError(
                f"Rollout {self.rollout_id} stale group budget exhausted: rejected={self.counts['rejected_groups']}, "
                f"--max-stale-rollout-groups={self.maximum}, --max-rollout-staleness={self.limit}, "
                f"serving_version={self.version}, early_aborts={self.counts['early_abort_groups']}"
            )

    def accept(self, group):
        self.accepted.update(accepted_age_counts(group, self.version, self.limit))

    def metrics(self, other_groups):
        rejected = self.counts["rejected_groups"]
        metrics = {f"rollout/staleness/{key}": value for key, value in self.counts.items()}
        metrics.update(self.accepted)
        metrics["rollout/staleness/rejected_ratio"] = rejected / max(1, rejected + other_groups)
        return metrics


class GroupProgress:
    def __init__(self, guard, group):
        self.guard = guard
        self.group = list(group)
        self.loop = asyncio.get_running_loop()
        self.task = None
        self.cancelled = False
        self.oldest = None
        self.tokens = generated_tokens(group)
        self.error = None

    def is_student_endpoint(self, url):
        # Do not attribute requests sent to a reward model or teacher to
        # the policy which is being updated.
        args = self.guard.args
        if not hasattr(args, "sglang_router_ip"):
            return True
        return url == f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    def observe(self, version, tokens):
        """Report newly generated tokens. Callers on adapter threads post back to the owner loop."""
        if self.task is None:
            return
        if asyncio.get_running_loop() is not self.loop:
            self.loop.call_soon_threadsafe(self.observe, version, tokens)
            return
        try:
            version = require_version(version, source="in-flight")
        except ValueError as error:
            self.error = error
            self.task.cancel()
            return
        self.tokens += tokens
        self.oldest = version if self.oldest is None else min(version, self.oldest)
        self.check()

    def completed(self, index, task):
        # A fan-out generator can return new Samples, leaving the original
        # input empty while the other attempts are still running.
        if not task.cancelled() and task.exception() is None:
            self.group[index] = task.result()

    def check(self):
        if self.cancelled or self.task is None or self.task.done() or not self.guard.early:
            return
        oldest = oldest_group_version(self.group, partial=True)
        if self.oldest is not None:
            oldest = self.oldest if oldest is None else min(oldest, self.oldest)
        if oldest is not None and self.guard.version - oldest > self.guard.limit:
            self.cancelled = True
            self.task.cancel()


class GenerationGuard:
    """Owned by the generation event loop. Never cancel a whole worker slot."""

    def __init__(self, args, source):
        self.args = args
        self.source = source
        self.version = published_version(args)
        self.limit = args.max_rollout_staleness
        self.early = getattr(args, "stale_rollout_early_abort", True)
        self.active = set()

    async def publish(self, version):
        self.version = check_version_floor(version, self.version)
        self.args.rollout_weight_version = self.version
        for progress in self.active:
            progress.check()

    async def generate(self, group, generate):
        # A returned partial can age in the buffer even with early abort off.
        age = group_staleness(group, self.version, partial=True)
        if age is not None and age > self.limit:
            return await asyncio.to_thread(return_stale_group, self.args, self.source, group)
        original = (
            prompt_snapshot(group) if getattr(self.args, "stale_rollout_action", "requeue") == "requeue" else None
        )
        progress = GroupProgress(self, group)
        token = current_generation.set(progress)
        try:
            progress.task = asyncio.create_task(generate())
        finally:
            current_generation.reset(token)
        self.active.add(progress)
        try:
            result = await progress.task
        except asyncio.CancelledError:
            if progress.error:
                raise progress.error from None
            if not progress.cancelled or getattr(asyncio.current_task(), "cancelling", lambda: False)():
                raise
            result = progress.group
        finally:
            self.active.remove(progress)
            # A completed task retains its ContextVars, including progress.
            progress.task = None
        if progress.error:
            raise progress.error
        if not isinstance(result, list):
            raise TypeError(f"generate_and_rm_group returned {type(result).__name__}, expected list")
        # An interruption on a group already too old for continuation must
        # not consume the service failure budget, even with early abort off.
        if not progress.cancelled and should_requeue_interrupted_group(result):
            age = group_staleness(result, self.version, partial=True)
        else:
            age = None
        if progress.cancelled or (age is not None and age > self.limit):
            return await asyncio.to_thread(
                return_stale_group,
                self.args,
                self.source,
                result,
                original=original,
                early=progress.cancelled,
                observed=progress.tokens,
            )
        if original is not None:
            next(iter_samples(result))._staleness_prompt = original
        return result


def generation_guard(args, source):
    return GenerationGuard(args, source) if staleness_enabled(args) else None


def check_restored_version(state, args):
    if not staleness_enabled(args):
        return
    if "weight_version" not in state:
        raise ValueError("Restored fully-async queue lacks a saved weight version. Cannot compare rollout ages")
    check_version_floor(published_version(args), state["weight_version"])
