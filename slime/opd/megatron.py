"""Instance-scoped head adapter and direct teacher-to-learner target loading."""

import hashlib
import time
from collections import OrderedDict
from contextlib import contextmanager
from types import MethodType

import torch
import torch.distributed as dist

from slime.observability.opd_metrics import get_collector

from .linear_kl import Workspace, fused_linear_reverse_kl
from .protocol import download_metrics, model_identity, read_tensor_response, resolve_selection, verify_info


def unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def head_weight(model):
    model = unwrap(model)
    if model.share_embeddings_and_output_weights:
        return model.shared_embedding_or_output_weight()
    return model.output_layer.weight


@contextmanager
def head_forward(model, forward):
    layer = unwrap(model).output_layer
    previous = layer.__dict__.get("forward")
    layer.forward = MethodType(forward, layer)
    try:
        yield
    finally:
        if previous is None:
            del layer.forward
        else:
            layer.forward = previous


def gather_hidden(layer, hidden):
    if layer.sequence_parallel:
        from megatron.core.tensor_parallel import gather_from_sequence_parallel_region

        hidden = gather_from_sequence_parallel_region(hidden, tensor_parallel_output_grad=False)
    return hidden


def validate_policy_versions(versions, published_steps, current_step, maximum_lag):
    if versions is None:
        raise ValueError("Missing student policy versions in MOPD batch")
    for sample_versions in versions:
        unique = {str(v) for v in sample_versions}
        if len(unique) != 1:
            raise ValueError("Each MOPD trajectory must contain exactly one student weight version")
        version = next(iter(unique))
        if version not in published_steps:
            raise ValueError(f"Unknown or expired student policy version {version}")
        age = current_step - published_steps[version]
        if not 0 <= age <= maximum_lag:
            raise ValueError(f"Student policy is {age} optimizer steps old; limit is {maximum_lag}")
        get_collector().observe("policy_lag_steps", age)


class Targets:
    def __init__(self, args):
        import httpx

        self.cfg = args.opd_resolved
        self.identity = model_identity(args.hf_checkpoint)
        self.client = httpx.Client(timeout=self.cfg["timeout_seconds"], trust_env=False)
        self.infos = {}
        self.teacher_widths = {}
        self.head_parallel = None
        self.teacher_hashes = {
            (name, item["version"]): item["hash"] for name, item in getattr(args, "_opd_teacher_heads", {}).items()
        }
        self.heads = OrderedDict()
        self.workspace = Workspace()

    def info(self, target, *, transport=None):
        endpoints = [url.rstrip("/") for url in self.cfg["teachers"][target["teacher_id"]]["endpoints"]]
        if target["endpoint"] not in endpoints:
            # A checkpoint may move to new hosts without changing the frozen teacher identity.
            target["endpoint"] = endpoints[int(target["request_id"][:8], 16) % len(endpoints)]
        endpoint = target["endpoint"]
        if endpoint not in self.infos:
            if transport is not None:
                self.infos[endpoint] = transport.control("info", endpoint)
            else:
                response = self.client.get(endpoint + "/info")
                response.raise_for_status()
                self.infos[endpoint] = response.json()
        info = self.infos[endpoint]
        verify_info(info, target["teacher_id"], self.cfg["teachers"][target["teacher_id"]], self.identity)
        if target["version"] != info["version"]:
            raise ValueError("Queued target teacher version changed")
        key = (target["teacher_id"], target["version"])
        if self.teacher_widths.setdefault(key, info["hidden_size"]) != info["hidden_size"]:
            raise ValueError("Teacher replicas disagree on hidden width")
        if self.teacher_hashes.setdefault(key, info["head_hash"]) != info["head_hash"]:
            raise ValueError("Teacher replicas advertise different heads for the same immutable version")
        return info

    def _shard(self, info, start, count):
        if start < 0 or count < 1:
            raise ValueError("Invalid learner head shard")
        if count * info["hidden_size"] * 2 > self.cfg["head_cache_bytes"]:
            raise ValueError("One frozen head shard exceeds head_cache_bytes")
        # Old servers promise only real rows. A learner may have more padding
        # than its teacher, or even an entirely padded TP rank.
        limit = info.get("padded_vocab_size", info["vocab_size"])
        return max(0, min(count, limit - start))

    @staticmethod
    def _check_response(response, info, start, count):
        response.raise_for_status()
        if response.headers.get("X-OPD-Head") != info["head_hash"]:
            raise ValueError("Teacher head changed during loading")
        if "head_shard_v1" in info.get("features", ()):
            for key, expected in (
                ("Version", info["version"]), ("Start", start), ("Rows", count),
                ("Width", info["hidden_size"]), ("Dtype", "BF16"),
            ):
                if response.headers.get("X-OPD-" + key) != str(expected):
                    raise ValueError(f"Teacher head shard {key} mismatch")

    def preflight(self, weight, rank, size):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("MOPD needs a 2D BF16 learner head")
        if weight.shape[1] != self.identity["hidden_size"]:
            raise ValueError("Learner head width disagrees with its model identity")
        count = weight.shape[0]
        if not 0 <= rank < size or count * size < self.identity["vocab_size"]:
            raise ValueError("Learner head partition cannot cover the valid vocabulary")
        start = rank * count
        for name, teacher in self.cfg["teachers"].items():
            for url in teacher["endpoints"]:
                endpoint = url.rstrip("/")
                target = dict(teacher_id=name, version=teacher["version"], endpoint=endpoint)
                info = self.info(target)
                if self.cfg.get("row_selection") == "required" and "row_selection" not in info.get("features", ()):
                    raise ValueError("Teacher lacks required row_selection support")
                take = self._shard(info, start, count)
                if not take:
                    continue
                if "head_shard_v1" in info.get("features", ()):
                    response = self.client.head(endpoint + "/head", params={"start": start, "count": take})
                    self._check_response(response, info, start, take)
                else:
                    # Legacy aiohttp HEAD handlers may build the entire payload.
                    # Check the last requested row, including its actual tensor schema.
                    last = start + take - 1
                    with self.client.stream("GET", endpoint + "/head", params={"start": last, "count": 1}) as r:
                        self._check_response(r, info, last, 1)
                        read_tensor_response(r, "head", (1, info["hidden_size"]), 2 * info["hidden_size"] + 65536)

    def head(self, target, weight, rank, *, reserved_bytes=0):
        collector = get_collector()
        info = self.info(target)
        count, width = weight.shape[0], info["hidden_size"]
        required = count * width * 2
        start = rank * count
        take = self._shard(info, start, count)
        if reserved_bytes + required > self.cfg["head_cache_bytes"]:
            raise ValueError("Microbatch frozen heads exceed head_cache_bytes; increase budget or reduce packing")
        key = (target["teacher_id"], info["version"], info["head_hash"], rank, weight.shape[0])
        if key in self.heads:
            collector.add("head_cache_hits", 1)
            self.heads.move_to_end(key)
            return self.heads[key]
        collector.add("head_cache_misses", 1)
        started = time.perf_counter()
        if take:
            with self.client.stream(
                "GET", target["endpoint"] + "/head", params={"start": start, "count": take}
            ) as r:
                self._check_response(r, info, start, take)
                head = read_tensor_response(r, "head", (take, width), take * width * 2 + 65536)
                collector.add("head_download_bytes", int(r.headers["content-length"]))
            if take != count:
                head = torch.nn.functional.pad(head, (0, 0, 0, count - take))
        else:
            head = torch.zeros((count, width), dtype=torch.bfloat16, device="cpu")
        elapsed = time.perf_counter() - started
        collector.add("head_download_s", elapsed)
        collector.observe("head_download_latency_s", elapsed)
        # Evicted tensors remain alive when referenced by an in-flight autograd context.
        # PP=1 sequential forward/backward is required so this cache limit remains a memory bound.
        while (
            self.heads
            and sum(x.numel() * x.element_size() for x in self.heads.values()) + required
            > self.cfg["head_cache_bytes"]
        ):
            _, evicted = self.heads.popitem(last=False)
            collector.add("head_cache_evictions", 1)
            collector.add("head_cache_evicted_bytes", evicted.numel() * evicted.element_size())
            del evicted
        with collector.time("head_h2d", gpu=weight.is_cuda):
            head = head.to(device=weight.device, dtype=weight.dtype)
        self.heads[key] = head
        return head

    def hidden(self, target, tokens, response_length, *, mask=None, cancelled=None):
        """Return teacher rows for ``mask`` (0/1 bytes), or every submitted row."""
        collector = get_collector()
        info = self.info(target)
        selection = resolve_selection(target, tokens, response_length, mask)
        request = selection.request
        key = request["request_id"]
        endpoint = request["endpoint"]
        if selection.stale is not None:
            self._release(endpoint, selection.stale)
        if not selection.needed:
            if selection.returned:
                self._release(endpoint, key)
            collector.add("hidden_skipped_samples", 1)
            return torch.empty(0, info["hidden_size"], dtype=torch.bfloat16)
        deadline = time.monotonic() + self.cfg["timeout_seconds"]
        started = time.perf_counter()
        polls = 0
        delay = 0.005
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("MOPD hidden prefetch cancelled")
            with self.client.stream("GET", endpoint + "/result/" + key) as response:
                polls += 1
                if response.status_code == 200:
                    if response.headers.get("X-OPD-Head") != info["head_hash"]:
                        raise ValueError("Teacher hidden/head version mismatch")
                    if response.headers.get("X-OPD-Request-Id", key) != key:
                        raise ValueError("Teacher result request_id mismatch")
                    shape = (selection.returned, info["hidden_size"])
                    counters, measurements = download_metrics(
                        response.headers, target["teacher_id"], time.perf_counter() - started, polls, len(tokens),
                        response_length, selection,
                    )
                    with collector.time("hidden_download"):
                        result = read_tensor_response(
                            response, "hidden", shape, shape[0] * shape[1] * 2 + 65536, selection.read
                        )
                    for name, value in counters.items():
                        collector.add(name, value)
                    for name, value in measurements.items():
                        collector.observe(name, value)
                    self.client.delete(endpoint + "/result/" + key).raise_for_status()
                    collector.observe("target_wait_latency_s", time.perf_counter() - started)
                    return result
                if response.status_code == 404:
                    collector.add("hidden_resubmits", 1)
                    retry = self.client.post(
                        endpoint + "/submit",
                        json=request | {"tokens": tokens, "response_length": response_length, "learner_request": True},
                    )
                    if retry.status_code != 429:
                        retry.raise_for_status()
                        if retry.json().get("request_id") != key:
                            raise ValueError("Teacher submit request_id mismatch")
                    else:
                        collector.add("teacher_capacity_rejections", 1)
                elif response.status_code == 429:
                    collector.add("teacher_capacity_rejections", 1)
                elif response.status_code != 202:
                    response.raise_for_status()
            time.sleep(delay)
            delay = min(0.2, delay * 2)
        raise TimeoutError(f"Timed out waiting for teacher {target['teacher_id']}")

    def _release(self, endpoint, key):
        # Best effort: a running entry answers 409 and the teacher TTL frees it.
        try:
            status = self.client.delete(endpoint + "/result/" + key).status_code
        except Exception:
            status = None
        if status not in (200, 204, 404):
            get_collector().add("hidden_delete_failures", 1)


def _cat(parts):
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def _load_targets(runtime, batch, weight, group, rank):
    control = getattr(runtime, "ep_target_control", None)
    if control is None:
        return _load_local_targets(runtime, batch, weight, group, rank)
    error = None
    try:
        groups = _load_local_targets(runtime, batch, weight, group, rank)
    except Exception as exc:
        error = repr(exc)
    # A TP-local abort alone would leave other DP ranks waiting for MoE's
    # all-to-all. Only exchange strings on failure. Keep the flag on CPU.
    failed = torch.tensor([int(error is not None)], device="cpu", dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=control)
    if failed.item():
        errors = [None] * dist.get_world_size(control)
        dist.all_gather_object(errors, error, group=control)
        raise RuntimeError(f"EP target loading failed before MoE forward: {errors}")
    return groups


def _load_local_targets(runtime, batch, weight, group, rank):
    """Consume teacher-major rows with a single TP broadcast, even for mixed widths."""
    from megatron.core import mpu

    collector = get_collector()
    size = dist.get_world_size(group)
    offsets, grouped, heads = 0, {}, {}
    reserved_bytes = 0
    signatures = []
    error = None
    loader = getattr(runtime, "prefetch", None)
    masks = []
    hp = getattr(runtime, "head_parallel", None)
    if runtime.cfg.get("head_parallel_size", 1) > 1 and hp is None:
        raise RuntimeError("MOPD head parallelism was not initialized")
    if hp is not None:
        # Local hidden stays in the original prefetch packing order. Fetch
        # all shards (including remote-only teachers) in a common order.
        union = hp.teachers(batch.get("opd_targets"))
        counts_by_name = []
    try:
        targets = batch.get("opd_targets")
        if targets is None:
            raise ValueError("Missing teacher target descriptors")
        if any(not isinstance(t, dict) or t.get("teacher_id") not in runtime.cfg["teachers"] for t in targets):
            raise ValueError("Invalid teacher target descriptor")
        if hp is not None:
            shard = weight[:hp.shard_size(runtime.identity["vocab_size"])]
            for name, target in union.items():
                heads[name] = runtime.head(target, shard, hp.rank, reserved_bytes=reserved_bytes)
                reserved_bytes += heads[name].nbytes
                signatures.append((name, heads[name].shape[1], runtime.teacher_hashes[name, target["version"]]))
        inputs = batch.get("_opd_cpu_inputs")
        if inputs is None:
            inputs = zip(batch["unconcat_tokens"], batch["loss_masks"], strict=True)
        for target, (tokens, mask), total, length in zip(
            targets, inputs, batch["total_lengths"], batch["response_lengths"], strict=True
        ):
            if length <= 0 or total <= length or len(mask) != length or len(tokens) != total:
                raise ValueError(
                    f"Invalid MOPD alignment: total_length={total}, response_length={length}, mask_length={len(mask)}"
                )
            name = target["teacher_id"]
            selected = mask.cpu().nonzero(as_tuple=True)[0]
            if size > 1:
                signatures.append(
                    (
                        name,
                        target["version"],
                        target["request_id"],
                        total,
                        length,
                        hashlib.sha256(selected.numpy()).digest(),
                    )
                )
            rows, parts = grouped.setdefault(name, ([], []))
            rows.append(selected + (offsets + total - length - 1))
            offsets += total
            if name not in heads:
                heads[name] = runtime.head(target, weight, rank, reserved_bytes=reserved_bytes)
                reserved_bytes += heads[name].nbytes
                if size > 1:
                    signatures.append((name, heads[name].shape[1], runtime.teacher_hashes[name, target["version"]]))
            if rank == 0:
                if loader is not None:
                    masks.append(mask)
                else:
                    flags = mask.cpu().ne(0).numpy().tobytes()
                    with collector.time("target_wait"):
                        hidden = runtime.hidden(target, tokens.cpu().tolist(), length, mask=flags)
                    if hidden.shape[0] != len(selected):
                        raise ValueError("Teacher hidden rows differ from the training mask")
                    parts.append(hidden)
        indices = [_cat(rows) for rows, _ in grouped.values()]
        counts = [len(index) for index in indices]
        row_groups = _cat(indices).to(weight.device, non_blocking=True).split(counts) if indices else []
        widths = {name: head.shape[1] for name, head in heads.items()}
        sizes = [n * widths[name] for n, name in zip(counts, grouped, strict=True)]
        if rank == 0 and loader is not None:
            packed = loader.consume(batch["opd_targets"], masks, widths)
        elif rank == 0 and grouped:
            packed = _cat([part.reshape(-1) for _, parts in grouped.values() for part in parts])
            with collector.time("hidden_h2d", gpu=weight.is_cuda):
                packed = packed.to(weight.device, non_blocking=True)
        else:
            packed = weight.new_empty(sum(sizes))
        if packed.numel() != sum(sizes):
            raise ValueError("Invalid packed teacher hidden size")
        if hp is not None:
            local = dict(zip(grouped, zip(row_groups, packed.split(sizes), strict=True), strict=True))
            aligned = []
            for name, head in heads.items():
                if name in local:
                    rows, values = local[name]
                else:
                    rows = torch.empty(0, dtype=torch.long, device=weight.device)
                    values = packed[:0]
                counts_by_name.append(len(rows))
                aligned.append((rows, values.view(len(rows), head.shape[1]), head))
    except Exception as exc:
        if hp is None and size == 1:
            raise
        error = repr(exc)
    if hp is not None:
        partitions = hp.align(error, signatures, counts_by_name)
        collector.add("masked_head_rows_skipped", sum(batch["response_lengths"]) - sum(counts))
        return [(*item, partition) for item, partition in zip(aligned, partitions, strict=True)]
    if size > 1:
        # Every rank must agree on both teacher order and selected rows before
        # entering collectives. Propagate download failures to all peers once.
        reports = [None] * size
        dist.all_gather_object(reports, (error, signatures), group=group)
        if errors := [err for err, _ in reports if err]:
            raise RuntimeError(f"MOPD target loading failed: {errors}")
        if any(signature != signatures for _, signature in reports):
            raise ValueError("Mismatched teacher requests or masks within the learner TP group")

    if size > 1 and packed.numel():
        with collector.time("hidden_tp_broadcast", gpu=weight.is_cuda):
            dist.broadcast(packed, src=mpu.get_tensor_model_parallel_src_rank(), group=group)
    collector.add("masked_head_rows_skipped", sum(batch["response_lengths"]) - sum(counts))
    return [
        (rows, part.view(len(rows), head.shape[1]), head)
        for rows, part, head in zip(row_groups, packed.split(sizes), heads.values(), strict=True)
    ]


def _response_slices(batch):
    offset = 0
    for total, response, mask in zip(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], strict=True
    ):
        if response <= 0 or total <= response or len(mask) != response:
            raise ValueError(
                f"Invalid MOPD alignment: total_length={total}, response_length={response}, mask_length={len(mask)}"
            )
        yield slice(offset + total - response - 1, offset + total - 1)
        offset += total


@torch.no_grad()
def _row_weights(args, batch, output, num_microbatches, step_global_batch_size, grad_scale_func):
    """Derivative of the scheduled loss with respect to packed FP32 KL rows (CP=1)."""
    from megatron.core import mpu

    scale = output.new_ones(())
    if grad_scale_func is not None:
        scale = grad_scale_func(scale).reshape(())
    if step_global_batch_size is not None:
        # Mirror the reverse order of Megatron forward_step_calc_loss and
        # Slime loss_function, including rounding before the factors cancel.
        scale = scale / num_microbatches
        scale = scale * mpu.get_data_parallel_world_size(with_context_parallel=True)
        scale = scale / step_global_batch_size * num_microbatches
    scale = scale * args.opd_resolved["coefficient"]
    # A rollout may have sibling fragments in other microbatches. Use the
    # same step-wide denominators as get_sum_of_sample_mean.
    denoms = batch.get("rollout_mask_sums")
    if denoms is None:
        denoms = [mask.sum() for mask in batch["loss_masks"]]
    if not isinstance(denoms, torch.Tensor):
        denoms = torch.stack(denoms)
    scales = scale / denoms.clamp_min(1)
    weights = torch.zeros_like(output)
    for rows, mask, factor in zip(_response_slices(batch), batch["loss_masks"], scales.unbind(), strict=True):
        torch.mul(mask, factor.view(1), out=weights[rows])
    return weights


@contextmanager
def distillation_head(args, model, batch, *, num_microbatches=1, step_global_batch_size=None, grad_scale_func=None):
    from megatron.core import mpu

    if hasattr(args, "_opd_version_steps") and not getattr(args, "debug_train_only", False):
        validate_policy_versions(
            batch.get("weight_versions"),
            args._opd_version_steps,
            args._opd_optimizer_steps,
            args.opd_resolved["max_policy_lag_optimizer_steps"],
        )
    collector = get_collector()
    prepare_started = time.perf_counter()
    module = unwrap(model)
    if not hasattr(module, "_opd_targets"):
        module._opd_targets = Targets(args)
    runtime = module._opd_targets
    group = mpu.get_tensor_model_parallel_group()
    rank = mpu.get_tensor_model_parallel_rank()
    weight = head_weight(module)
    if module.output_layer.bias is not None:
        raise ValueError("Full-vocabulary OPD currently requires a bias-free LM head")
    if any(x is not None for x in (batch.get("multimodal_train_inputs"),)):
        raise ValueError("MOPD is text-only")
    groups = _load_targets(runtime, batch, weight, group, rank)
    hp = getattr(runtime, "head_parallel", None)
    if hp is None:
        groups = [(*item, None) for item in groups]
    collector.add("target_prepare_s", time.perf_counter() - prepare_started)
    collector.observe("head_cache_bytes", sum(t.numel() * t.element_size() for t in runtime.heads.values()))

    def forward(layer, input_, weight=None, **kwargs):
        hidden = gather_hidden(layer, input_).squeeze(1)
        output = hidden.new_zeros(hidden.shape[0], dtype=torch.float32)
        weights = None
        if runtime.cfg.get("fused_backward", True) and torch.is_grad_enabled() and hidden.requires_grad:
            weights = _row_weights(args, batch, output, num_microbatches, step_global_batch_size, grad_scale_func)
        # Keep zero-row groups in the graph for DDP's LM-head hook, even
        # when the entire microbatch was masked out.
        # Autograd visits the index_copy chain in reverse. Preserve that
        # FP32 main_grad accumulation order when moving dW into forward.
        batch.pop("_opd_entropy", None)
        step = getattr(args, "_opd_train_step", 0)
        keys = [
            key for key in ("student", "teacher")
            if (interval := runtime.cfg.get(f"{key}_entropy_interval", 0)) and step % interval == 0
        ]
        if keys:
            metrics = {f"opd_{key}_entropy_sum": output.new_zeros(()) for key in keys}
            metrics["opd_entropy_tokens"] = output.new_zeros(())
            batch["_opd_entropy"] = metrics
        ordered = reversed(groups) if weights is not None and hp is None else groups
        for rows, teacher_hidden, teacher_head, partition in ordered:
            entropy = dict.fromkeys(keys) if keys else None
            values = fused_linear_reverse_kl(
                hidden.index_select(0, rows),
                weight if weight is not None else layer.weight,
                teacher_hidden,
                teacher_head,
                vocab_size=runtime.identity["vocab_size"],
                tp_group=group if hp is None else None,
                head_rows=partition,
                entropy=entropy,
                chunk_tokens=runtime.cfg["chunk_tokens"],
                student_temperature=runtime.cfg["student_temperature"],
                teacher_temperature=runtime.cfg["teacher_temperature"],
                backend=runtime.cfg["backend"],
                workspace=runtime.workspace,
                accumulate_main_grad=True,
                row_weights=weights.index_select(0, rows) if weights is not None else None,
            )
            if entropy:
                # rows contains only selected, non-padding positions on this DP rank.
                metrics["opd_entropy_tokens"] += rows.numel()
                for key, values_per_row in entropy.items():
                    metrics[f"opd_{key}_entropy_sum"] += values_per_row.sum()
            output = output.index_copy(0, rows, values)
        return output[:, None, None], None

    with head_forward(model, forward):
        yield
    collector.observe(
        "workspace_bytes",
        sum(t.numel() * t.element_size() for buffers in runtime.workspace.buffers.values() for t in buffers.values()),
    )


def loss(args, batch, output, sum_of_sample_mean):
    parts = [output[0, rows, 0] for rows in _response_slices(batch)]
    if sum(part.numel() for part in parts) != sum(batch["response_lengths"]):
        raise ValueError("MOPD response logits are not aligned with response_lengths")
    collector = get_collector()
    if collector.enabled:
        for part, mask, target in zip(parts, batch["loss_masks"], batch["opd_targets"], strict=True):
            kl_sum = (part.detach() * mask).sum()
            count = mask.sum()
            domain = target.get("domain", "unknown")
            for prefix in ("full_vocab_", f"domain/{domain}/"):
                collector.add(prefix + "kl_token_sum", kl_sum)
                collector.add(prefix + "kl_token_count", count)
                collector.add(prefix + "kl_sample_sum", kl_sum / count.clamp_min(1))
                collector.add(prefix + "kl_sample_count", count > 0)
    value = sum_of_sample_mean(torch.cat(parts))
    return value * args.opd_resolved["coefficient"], {"opd_reverse_kl": value.detach(), **batch.get("_opd_entropy", {})}


def preflight_heads(args, model):
    """Check real learner shards after resume and before any generation."""
    from megatron.core import mpu
    from slime.utils.distributed_utils import get_gloo_group

    error = signature = None
    try:
        module = unwrap(model)
        if not hasattr(module, "_opd_targets"):
            module._opd_targets = Targets(args)
        runtime = module._opd_targets
        weight = head_weight(module)
        if module.output_layer.bias is not None:
            raise ValueError("MOPD requires a bias-free head")
        tp = mpu.get_tensor_model_parallel_world_size()
        if weight.shape[0] * tp != args.padded_vocab_size:
            raise ValueError("Learner TP partition disagrees with padded_vocab_size")
        if hp := runtime.head_parallel:
            weight = weight[:hp.shard_size(runtime.identity["vocab_size"])]
            rank, size = hp.rank, hp.size
        else:
            rank, size = mpu.get_tensor_model_parallel_rank(), mpu.get_tensor_model_parallel_world_size()
        runtime.preflight(weight, rank, size)
        signature = (weight.shape[0], size, runtime.teacher_widths, runtime.teacher_hashes)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    control = get_gloo_group()
    reports = [None] * dist.get_world_size(control)
    dist.all_gather_object(reports, (error, signature), group=control)
    if errors := [message for message, _ in reports if message]:
        raise RuntimeError(f"MOPD head preflight failed: {errors[0]}")
    if any(candidate != signature for _, candidate in reports):
        raise RuntimeError("MOPD head preflight found inconsistent replica metadata or weight partitions")
