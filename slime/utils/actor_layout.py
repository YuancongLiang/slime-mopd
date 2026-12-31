"""Explicit per-node learner layout in rank order. Ray GPU IDs are node-local."""

from collections import Counter
from ipaddress import ip_address
from itertools import accumulate


def parse_actor_layout(text):
    layout = {}
    for item in text.split(","):
        address, count = item.strip().rsplit("=", 1)
        ip, n = str(ip_address(address)), int(count)
        if ip in layout or n < 1:
            raise ValueError("Actor layout requires distinct IPs and positive GPU counts")
        layout[ip] = n
    return layout


def actor_world_size(args):
    layout = getattr(args, "actor_node_gpus", None)
    return sum(layout.values()) if layout else args.actor_num_nodes * args.actor_num_gpus_per_node


def validate_layout(args):
    layout = getattr(args, "actor_node_gpus", None)
    if not layout:
        return
    if args.debug_rollout_only or args.use_critic or getattr(args, "opd_resolved", {}).get("placement"):
        raise ValueError("Explicit actor topology conflicts with rollout-only, critic or OPD placement")
    if args.colocate and (
        args.rollout_num_gpus != actor_world_size(args)
        or args.rollout_external
        or getattr(args, "sglang_config", None)
        or any(n % args.rollout_num_gpus_per_engine for n in layout.values())
    ):
        raise ValueError("Heterogeneous colocation needs one homogeneous engine layout covering each node exactly")


def rank_layout(layout, gpu_ids, engine_width=1):
    if Counter(ip for ip, _ in gpu_ids) != Counter(layout) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"Ray GPU assignment {gpu_ids} does not match actor layout {layout}")
    order = {ip: i for i, ip in enumerate(layout)}
    ranked = sorted(((i, ip, int(gpu)) for i, (ip, gpu) in enumerate(gpu_ids)), key=lambda x: (order[x[1]], x[2]))
    for start in range(0, len(ranked), engine_width):
        _, ip, first = ranked[start]
        if [(node, gpu) for _, node, gpu in ranked[start : start + engine_width]] != [
            (ip, first + offset) for offset in range(engine_width)
        ]:
            raise ValueError("A colocated IPC group must use contiguous GPUs within a single node")
    return ranked


def writer_layout(layout, world_size, rank):
    offsets = list(accumulate(layout.values(), initial=0))
    if offsets[-1] != world_size:
        raise ValueError("Actor topology and checkpoint world size disagree")
    node = next(i for i, end in enumerate(offsets[1:]) if rank < end)
    return len(layout), node, rank == offsets[node], offsets[:-1]
