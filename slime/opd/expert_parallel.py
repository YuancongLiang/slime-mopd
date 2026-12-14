"""Overlap MOPD target I/O with EP work, without routing vocabulary tensors through experts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Event

import torch.distributed as dist

from slime.observability.opd_metrics import get_collector

from .megatron import Targets, head_weight, unwrap


def _reports(value, control):
    reports = [None] * dist.get_world_size(control)
    dist.all_gather_object(reports, value, group=control)
    return reports


def share_frozen_heads(runtime, targets, weight, tp_rank, dp_group, control):
    """Download each new TP shard once, then copy it to its dense DP peers.

    Run at a rollout boundary, never inside a per-teacher branch on one rank.
    With PP=CP=1, only ranks in the same attention DP group own identical
    output shards. Expert groups may contain different vocabulary shards.
    """
    registry = runtime.cfg["teachers"]
    if len(registry) * weight.numel() * weight.element_size() > runtime.cfg["head_cache_bytes"]:
        # An LRU working set differs per rank. Keep individual demand loading
        # when warming the complete registry could trigger eviction.
        return
    warmed = getattr(runtime, "shared_heads", set())
    if len(warmed) == len(registry):
        return
    requested, error = {}, None
    try:
        for target in targets:
            name = target["teacher_id"]
            if target["version"] != registry[name]["version"]:
                raise ValueError(f"Queued target teacher version changed for {name}")
            if name not in warmed:
                requested.setdefault(name, target)
    except (TypeError, KeyError, ValueError) as exc:
        error = repr(exc)

    # All ranks must leave the protocol together, even if only one rank
    # received a stale descriptor. Skip teachers unused by this rollout.
    needed = {}
    for peer_error, requests in _reports((error, requested), control):
        if peer_error:
            raise ValueError(f"Invalid EP teacher target: {peer_error}")
        needed.update(requests)
    if not needed:
        return

    leader = dist.get_rank(dp_group) == 0
    shards, hashes, error = {}, {}, None
    try:
        for name in sorted(needed):
            target = needed[name]
            if leader:
                shards[name] = runtime.head(target, weight, tp_rank)
                hashes[name] = runtime.teacher_hashes[name, target["version"]]
            else:
                shards[name] = weight.new_empty(weight.shape)
                pinned = runtime.teacher_hashes.get((name, target["version"]))
                if pinned is not None:
                    hashes[name] = pinned
    except Exception as exc:
        error = repr(exc)

    # Do not enter a NCCL broadcast if any download/allocation failed. All
    # source TP ranks must agree on the hash of the complete frozen head.
    statuses = _reports((error, hashes), control)
    if errors := [err for err, _ in statuses if err]:
        raise RuntimeError(f"EP teacher head preparation failed: {errors}")
    hashes = {}
    for _, mapping in statuses:
        for name, value in mapping.items():
            if hashes.setdefault(name, value) != value:
                raise ValueError("Inconsistent teacher head hashes across TP shards or resume state")
    collector = get_collector()
    for name, shard in shards.items():
        version = needed[name]["version"]
        with collector.time("head_dp_broadcast", gpu=weight.is_cuda):
            dist.broadcast(shard, src=dist.get_global_rank(dp_group, 0), group=dp_group)
        if not leader:
            runtime.teacher_hashes[name, version] = hashes[name]
            runtime.heads[name, version, hashes[name], tp_rank, weight.shape[0]] = shard
            collector.add("head_dp_received_bytes", shard.nbytes)
    runtime.shared_heads = warmed | set(needed)


class HiddenLookahead:
    """One CPU microbatch in flight per TP group, in Megatron iterator order."""

    def __init__(self, runtime, data):
        self.runtime = runtime
        self.data = data
        self.schedule = iter(data["micro_batch_indices"])
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opd-hidden")
        self.future = None
        self.cancelled = Event()

    def _read(self, indices):
        results = []
        for i in indices:
            target = self.data["opd_targets"][i]
            tokens, _ = self.data["_opd_cpu_inputs"][i]
            length = self.data["response_lengths"][i]
            hidden = self.runtime.hidden(target, tokens.tolist(), length, cancelled=self.cancelled)
            results.append((target["request_id"], hidden))
        return results

    def advance(self):
        indices = next(self.schedule, None)
        if indices is not None:
            self.future = self.pool.submit(self._read, indices)

    def consume(self, targets):
        future, self.future = self.future, None
        if future is None:
            raise RuntimeError("MOPD lookahead exhausted before the training schedule")
        with get_collector().time("target_wait"):
            results = future.result()
        if [key for key, _ in results] != [t["request_id"] for t in targets]:
            raise ValueError("MOPD lookahead order differs from the training schedule")
        get_collector().add("hidden_prefetched_samples", len(results))
        return [hidden for _, hidden in results]

    def close(self):
        self.cancelled.set()
        self.pool.shutdown(wait=True, cancel_futures=True)


def _track_load(module, data, stack):
    """Record logical input lengths and local expert GEMM rows, without GPU reads."""
    collector = get_collector()
    if not collector.profile_gpu:
        return
    from megatron.core import mpu
    from megatron.core.transformer.moe.moe_layer import MoELayer

    group = mpu.get_expert_model_parallel_group()
    routed = []
    collector.ep_load = {
        "group": dist.get_global_rank(group, 0),
        "size": dist.get_world_size(group),
        "input": [sum(data["total_lengths"][i] for i in mb) for mb in data["micro_batch_indices"]],
        "routed": routed,
    }

    def record(_module, inputs):
        routed.append(inputs[0].shape[0])

    for layer in module.modules():
        if isinstance(layer, MoELayer):
            stack.callback(layer.experts.register_forward_pre_hook(record).remove)


@contextmanager
def ep_targets(args, model, data):
    """Scope CPU work to one train() call, including its exception path."""
    from megatron.core import mpu

    from slime.utils.distributed_utils import get_gloo_group

    module = unwrap(model)
    if not hasattr(module, "_opd_targets"):
        module._opd_targets = Targets(args)
    runtime = module._opd_targets
    tp_rank = mpu.get_tensor_model_parallel_rank()
    if runtime.cfg["ep_share_heads"] and mpu.get_data_parallel_world_size() > 1:
        share_frozen_heads(
            runtime,
            data.get("opd_targets"),
            head_weight(module),
            tp_rank,
            mpu.get_data_parallel_group(),
            get_gloo_group(),
        )
    with ExitStack() as stack:
        _track_load(module, data, stack)
        # Custom postprocessors may change tokens. Only prefetch when the
        # original CPU inputs are also the final training inputs.
        if (
            tp_rank == 0
            and runtime.cfg["ep_prefetch_hidden"]
            and "_opd_cpu_inputs" in data
            and len(data["micro_batch_indices"]) > 1
        ):
            runtime.lookahead = HiddenLookahead(runtime, data)
            stack.callback(runtime.lookahead.close)
            stack.callback(delattr, runtime, "lookahead")
            runtime.lookahead.advance()
        yield
