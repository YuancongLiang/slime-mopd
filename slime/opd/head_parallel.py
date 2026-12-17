"""Intra-node vocabulary sharding over dense DP ranks for full-vocabulary MOPD."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from slime.observability.opd_metrics import get_collector


def _exchange(value, group):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def _layout(size, participants):
    """Each participant reports its physical node, dense DP and weight reduction ranks."""
    nodes = defaultdict(list)
    for rank, (node, dp, _) in enumerate(participants):
        if len(dp) % size:
            raise ValueError(f"head_parallel_size={size} must divide DP size {len(dp)}")
        nodes[node, tuple(dp)].append(rank)
    groups = []
    for ranks in nodes.values():
        if len(ranks) % size:
            raise ValueError(f"Cannot form node-local MOPD head groups of size {size} from ranks {ranks}")
        for start in range(0, len(ranks), size):
            group = ranks[start : start + size]
            for rank in group:
                _, dp, reduction = participants[rank]
                if not set(group).issubset(dp) or not set(group).issubset(reduction):
                    raise ValueError(
                        f"Head group {group} must be a subset of the head parameter DP reduction group"
                    )
            groups.append(group)
    return groups


def _reduction_group(model, weight):
    # Megatron chooses different bucket groups for dense weights, experts
    # and distributed optimizer instances. Inspect the actual parameter.
    while not hasattr(model, "param_to_bucket_group") and hasattr(model, "module"):
        model = model.module
    bucket = getattr(model, "param_to_bucket_group", {}).get(weight)
    group = getattr(bucket, "intra_distributed_optimizer_instance_group", None)
    if group is None:
        group = getattr(bucket, "data_parallel_group", None)
    if group is None or not getattr(weight, "allreduce", True):
        raise ValueError("Cannot establish the Megatron head parameter DP reduction group")
    return group


@dataclass(frozen=True)
class HeadParallel:
    group: object
    control: object
    replicas: object
    rank: int
    size: int

    def shard_size(self, vocab_size):
        return (vocab_size + self.size - 1) // self.size

    def check_schedule(self, data):
        batches = len(data["micro_batch_indices"])
        steps = tuple(data.get("num_microbatches", [batches]))
        schedules = _exchange((batches, steps), self.control)
        if sum(steps) != batches or any(item != schedules[0] for item in schedules):
            raise ValueError(f"Mismatched head-parallel microbatch schedules: {schedules}")

    def teachers(self, targets):
        local, error = {}, None
        try:
            for t in targets:
                name = t["teacher_id"]
                local.setdefault(name, {k: t[k] for k in ("teacher_id", "version", "endpoint", "request_id")})
        except Exception as exc:
            error = repr(exc)
        union = {}
        for message, mapping in _exchange((error, local), self.control):
            if message:
                raise ValueError(f"Invalid head-parallel teacher descriptor: {message}")
            for name, target in mapping.items():
                if union.setdefault(name, target)["version"] != target["version"]:
                    raise ValueError(f"Inconsistent head-parallel teacher version for {name}")
        return {name: local.get(name, union[name]) for name in sorted(union)}

    def align(self, error, signature, counts):
        reports = _exchange((error, signature, counts), self.control)
        for message, _, _ in reports:
            if message:
                raise RuntimeError(f"Head-parallel target loading failed: {message}")
        if any(other != signature for _, other, _ in reports):
            raise ValueError("Inconsistent head-parallel teacher identity, width or head hash")
        collector = get_collector()
        totals = [sum(peer) for _, _, peer in reports]
        collector.observe("head_local_rows", totals[self.rank])
        collector.observe(f"head_rank_{dist.get_rank()}_rows", totals[self.rank])
        collector.observe("head_group_max_rows", max(totals))
        collector.observe("head_group_rows", sum(totals))
        return [HeadRows(self, tuple(peer[i] for _, _, peer in reports)) for i in range(len(counts))]


def initialize_head_parallel(args, model):
    """Called collectively after Megatron DDP has constructed its gradient buckets."""
    from megatron.core import mpu
    from slime.utils.distributed_utils import get_gloo_group
    from .megatron import Targets, head_weight, unwrap

    cfg = args.opd_resolved
    size = cfg.get("head_parallel_size", 1)
    if size == 1:
        return
    if mpu.get_tensor_model_parallel_world_size() != 1:
        raise ValueError("MOPD head_parallel_size > 1 requires TP=1")
    module = unwrap(model)
    weight = head_weight(module)
    error = participant = None
    try:
        if not hasattr(module, "_opd_targets"):
            module._opd_targets = Targets(args)
        runtime = module._opd_targets
        if weight.shape[0] < runtime.identity["vocab_size"]:
            raise ValueError("Student LM head is smaller than the effective vocabulary")
        # All Ray workers on a Linux host share its kernel boot ID, including
        # workers with different container hostnames or visible GPU indices.
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        dp = dist.get_process_group_ranks(mpu.get_data_parallel_group())
        reduction = dist.get_process_group_ranks(_reduction_group(model, weight))
        participant = node, dp, reduction
    except Exception as exc:
        error = repr(exc)
    reports = _exchange((error, participant, size), get_gloo_group())
    if errors := [e for e, _, _ in reports if e]:
        raise ValueError(f"MOPD head-parallel initialization failed: {errors}")
    if any(g != size for _, _, g in reports):
        raise ValueError("Inconsistent MOPD head_parallel_size")
    groups = _layout(size, [p for _, p, _ in reports])
    # TP=PP=CP=1. Iterate in identical global order, including non-members.
    me = dist.get_rank()
    for ranks in groups:
        comm = dist.new_group(ranks)
        cpu = dist.new_group(ranks, backend="gloo")
        if me in ranks:
            group, control, rank = comm, cpu, ranks.index(me)
    replicas = None
    if len(groups) > 1 and cfg["ep_share_heads"]:
        for column in zip(*groups, strict=True):
            comm = dist.new_group(sorted(column))
            if me in column:
                replicas = comm
    runtime.head_parallel = HeadParallel(group, control, replicas, rank, size)


@dataclass(frozen=True)
class HeadRows:
    """Rank-major compact rows. Padding exists only at collective boundaries."""

    parallel: HeadParallel
    counts: tuple

    @property
    def local(self):
        rank = self.parallel.rank
        offset = sum(self.counts[:rank])
        return slice(offset, offset + self.counts[rank])

    def gather(self, x):
        maximum = max(self.counts)
        if maximum == 0:
            return x
        collector = get_collector()
        with collector.time("head_all_gather", gpu=x.is_cuda):
            if x.shape[0] < maximum:
                padded = x.new_zeros((maximum, *x.shape[1:]))
                padded[: len(x)].copy_(x)
            else:
                padded = x.contiguous()
            output = x.new_empty((len(self.counts) * maximum, *x.shape[1:]))
            dist.all_gather_into_tensor(output, padded, group=self.parallel.group)
            # Per-rank bytes sent to peers, including padding. Exclude local copies.
            collector.add("head_all_gather_bytes", (len(self.counts) - 1) * padded.nbytes)
            if min(self.counts) == maximum:
                return output
            return torch.cat([block[:n] for block, n in zip(output.split(maximum), self.counts, strict=True)])

    def reduce_scatter(self, dh, dtype):
        maximum = max(self.counts)
        if maximum == 0:
            return dh.to(dtype)
        collector = get_collector()
        with collector.time("head_reduce_scatter", gpu=dh.is_cuda):
            if min(self.counts) == maximum:
                padded = dh
            else:
                padded = dh.new_zeros(len(self.counts) * maximum, dh.shape[1])
                for block, rows in zip(padded.split(maximum), dh.split(self.counts), strict=True):
                    block[: len(rows)].copy_(rows)
            local = dh.new_empty(maximum, dh.shape[1])
            dist.reduce_scatter_tensor(local, padded, group=self.parallel.group)
            collector.add("head_reduce_scatter_bytes", (len(self.counts) - 1) * local.nbytes)
            return local[: self.counts[self.parallel.rank]].to(dtype)
