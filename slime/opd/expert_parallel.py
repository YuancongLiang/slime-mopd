"""Overlap MOPD target I/O with EP work, without routing vocabulary tensors through experts."""

from contextlib import ExitStack, contextmanager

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
    if getattr(runtime, "head_sharing_disabled", False):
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

    # Heterogeneous heads use the teacher's width on every DP receiver.
    # Agree on shapes and admission before allocating or broadcasting.
    widths, error = {}, None
    try:
        for name, target in needed.items():
            widths[name] = runtime.info(target)["hidden_size"]
    except Exception as exc:
        error = repr(exc)
    required = sum(widths.values()) * weight.shape[0] * weight.element_size()
    used = sum(shard.nbytes for shard in runtime.heads.values())
    reports = _reports((error, widths, required + used > runtime.cfg["head_cache_bytes"]), control)
    if errors := [err for err, _, _ in reports if err]:
        raise ValueError(f"Inconsistent teacher head hashes or invalid teacher info: {errors}")
    if any(peer != widths for _, peer, _ in reports):
        raise ValueError("Inconsistent teacher widths across EP peers")
    if any(over for _, _, over in reports):
        # Once the union stops fitting, each rank can evict different heads.
        # Never rely on the previous shared set after entering LRU mode.
        runtime.head_sharing_disabled = True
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
                shards[name] = weight.new_empty(weight.shape[0], widths[name])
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
    hp = getattr(runtime, "head_parallel", None)
    replica_group = hp.replicas if hp is not None else mpu.get_data_parallel_group()
    if runtime.cfg["ep_share_heads"] and replica_group is not None and dist.get_world_size(replica_group) > 1:
        weight = head_weight(module)
        if hp is not None:
            # Only use the view for its shard shape, dtype and device. The
            # student parameter stays whole for Megatron DDP and tying.
            weight = weight[:hp.shard_size(runtime.identity["vocab_size"])]
        share_frozen_heads(
            runtime,
            data.get("opd_targets"),
            weight,
            hp.rank if hp is not None else mpu.get_tensor_model_parallel_rank(),
            replica_group,
            get_gloo_group(),
        )
    with ExitStack() as stack:
        if mpu.get_expert_model_parallel_world_size() > 1:
            _track_load(module, data, stack)
            # A local target failure already reaches TP or head peers. When
            # more ranks enter MoE collectives, propagate it before the
            # backbone. PP=CP=1 and dp_schedule aligns microbatches globally.
            local_size = hp.size if hp is not None else mpu.get_tensor_model_parallel_world_size()
            if dist.get_world_size() > local_size:
                runtime.ep_target_control = get_gloo_group()
                stack.callback(delattr, runtime, "ep_target_control")
        yield
