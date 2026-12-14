"""Frozen, optimizer-free Megatron hidden server, one torchrun TP group per replica.

Launch with the model's normal Slime/Megatron arguments plus --debug-train-only.
The HTTP thread owns metadata/CPU tensors; only the main thread enters CUDA/NCCL.
"""

import hashlib
import threading
import time
from collections import OrderedDict, defaultdict, deque

from .protocol import request_id


class CapacityError(Exception):
    pass


class TargetStore:
    def __init__(self, info, max_bytes, max_requests, max_context, ttl):
        self.info = info
        self.max_bytes, self.max_requests, self.max_context, self.ttl = max_bytes, max_requests, max_context, ttl
        self.entries = {}
        self.reserved = 0
        self.lock = threading.Lock()
        self.ready = threading.Condition(self.lock)
        self.pending = OrderedDict()  # FIFO with O(1) cancellation and promotion.
        self.counters = defaultdict(int)
        self.timings = {}

    def _prune(self):
        now = time.monotonic()
        for key, value in list(self.entries.items()):
            if value["state"] != "running" and now - value["created"] > self.ttl:
                self.counters["expired_requests"] += 1
                self._remove(key)

    def _remove(self, key):
        self.pending.pop(key, None)
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.reserved -= entry["bytes"]

    def _make_room(self, required):
        # DP scheduling may consume targets in a different order than rollout.
        # On a learner miss reclaim speculative work, never a running forward
        # or an outstanding learner request. Only evict if the new job can fit.
        needed = self.reserved + required - self.max_bytes
        victims = []
        for state in ("queued", "ready"):
            for key, entry in reversed(self.entries.items()):
                if entry["state"] != state or entry["demand"]:
                    continue
                victims.append(key)
                needed -= entry["bytes"]
                if needed <= 0:
                    for victim in victims:
                        self._remove(victim)
                    self.counters["speculative_evictions"] += len(victims)
                    return

    def _promote(self, key):
        self.entries[key]["demand"] = True
        if key in self.pending:
            self.pending.move_to_end(key, last=False)

    def submit(self, payload):
        info = self.info
        if payload.get("teacher_id") != info["teacher_id"] or payload.get("version") != info["version"]:
            raise ValueError("Teacher id/version mismatch")
        tokens, length = payload.get("tokens"), payload.get("response_length")
        if not isinstance(tokens, list) or not 2 <= len(tokens) <= self.max_context:
            raise ValueError("Invalid trajectory length")
        if any(type(t) is not int or not 0 <= t < info["vocab_size"] for t in tokens):
            raise ValueError("Invalid token id")
        if type(length) is not int or not 0 < length < len(tokens):
            raise ValueError("Response must have a nonempty prefix and at least one token")
        key = request_id(info["teacher_id"], info["version"], tokens, length)
        if payload.get("request_id") != key:
            raise ValueError("Request digest mismatch")
        required = length * info["hidden_size"] * 2 + len(tokens) * 40 + 65536
        if required > self.max_bytes:
            raise ValueError("A single target exceeds the server byte budget")
        with self.lock:
            self._prune()
            demand = payload.get("learner_request") is True
            if key in self.entries:
                if demand:
                    self._promote(key)
                self.counters["duplicate_submissions"] += 1
                return key
            if demand and (len(self.entries) >= self.max_requests or self.reserved + required > self.max_bytes):
                self._make_room(required)
            if len(self.entries) >= self.max_requests or self.reserved + required > self.max_bytes:
                self.counters["capacity_rejections"] += 1
                raise CapacityError("Teacher queue/cache is full; defer target until learner consumption")
            canonical = {"tokens": tokens, "response_length": length}
            self.entries[key] = {
                "payload": canonical,
                "demand": demand,
                "state": "queued",
                "bytes": required,
                "created": time.monotonic(),
                "result": None,
                "metrics": {},
            }
            self.counters["submitted_requests"] += 1
            self.reserved += required
            self.pending[key] = None
            if demand:
                self._promote(key)
            self.ready.notify()
        return key

    def next(self):
        return self.next_batch(0)[0]

    def next_batch(self, token_budget):
        """Wait for one job, then pack already queued trajectories without a batching delay."""
        batch, used = [], 0
        with self.ready:
            self.ready.wait_for(lambda: self.pending)
            while self.pending:
                key = next(iter(self.pending))
                entry = self.entries[key]
                length = len(entry["payload"]["tokens"])
                # An oversized request that fits max_context runs on its own.
                if batch and used + length > token_budget:
                    break
                del self.pending[key]
                used += length
                entry["state"] = "running"
                entry["metrics"]["queue_s"] = time.monotonic() - entry["created"]
                batch.append((key, entry["payload"]))
            self.counters["prefill_batches"] += 1
        return batch

    def finish(self, key, result=None, error=None, metrics=None):
        with self.lock:
            entry = self.entries[key]
            entry["metrics"].update(metrics or {})
            for name, value in entry["metrics"].items():
                stat = self.timings.setdefault(name, {"sum": 0.0, "count": 0, "recent": deque(maxlen=256)})
                stat["sum"] += value
                stat["count"] += 1
                stat["recent"].append(value)
            self.counters["failed_requests" if error else "completed_requests"] += 1
            if not error:
                self.counters["input_tokens"] += len(entry["payload"]["tokens"])
                self.counters["response_tokens"] += entry["payload"]["response_length"]
                self.counters["result_bytes"] += len(result)
            entry.update(state="error" if error else "ready", result=result, error=error, created=time.monotonic())
            # The request token list is no longer needed once its digest identifies the result.
            entry["payload"] = None

    def get(self, key, *, demand=False):
        with self.lock:
            self._prune()
            entry = self.entries.get(key)
            if demand and entry is not None and not entry["demand"]:
                self._promote(key)
            return dict(entry) if entry is not None else None

    def release(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None and entry["state"] == "running":
                raise ValueError("Cannot release a target while its CUDA computation is running")
            self._remove(key)

    def stats(self):
        with self.lock:
            self._prune()
            states = {state: 0 for state in ("queued", "running", "ready", "error")}
            for entry in self.entries.values():
                states[entry["state"]] += 1
            timings = {
                name: {"sum": stat["sum"], "count": stat["count"], "recent": list(stat["recent"])}
                for name, stat in self.timings.items()
            }
            return states | {
                "reserved_bytes": self.reserved,
                "max_bytes": self.max_bytes,
                "counters": dict(self.counters),
                "timings": timings,
            }


def build_app(store, head):
    import torch
    from aiohttp import web
    from safetensors.torch import save

    app = web.Application(client_max_size=16 * 1024**2)

    async def info(request):
        return web.json_response(store.info)

    async def loads(request):
        return web.json_response(store.stats())

    async def submit(request):
        try:
            key = store.submit(await request.json())
            return web.json_response({"request_id": key}, status=202)
        except CapacityError as exc:
            return web.json_response({"error": str(exc)}, status=429)
        except (ValueError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def result(request):
        entry = store.get(request.match_info["key"], demand=True)
        if entry is None:
            return web.Response(status=404)
        if entry["state"] == "error":
            return web.json_response({"error": entry["error"]}, status=500)
        if entry["state"] != "ready":
            return web.Response(status=202)
        return web.Response(
            body=entry["result"],
            content_type="application/octet-stream",
            headers={"X-OPD-Head": store.info["head_hash"]}
            | {f"X-OPD-{name.replace('_', '-')}": str(value) for name, value in entry["metrics"].items()},
        )

    async def release(request):
        try:
            store.release(request.match_info["key"])
            return web.Response(status=204)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=409)

    async def get_head(request):
        try:
            start, count = int(request.query["start"]), int(request.query["count"])
            if start < 0 or count <= 0 or count > head.shape[0] or start > head.shape[0] + count:
                raise ValueError("Invalid head shard")
            shard = head[start : start + count]
            if shard.shape[0] < count:
                shard = torch.nn.functional.pad(shard, (0, 0, 0, count - shard.shape[0]))
            return web.Response(
                body=save({"head": shard}),
                content_type="application/octet-stream",
                headers={"X-OPD-Head": store.info["head_hash"]},
            )
        except (ValueError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app.router.add_get("/info", info)
    app.router.add_get("/loads", loads)
    app.router.add_post("/submit", submit)
    app.router.add_get("/result/{key}", result)
    app.router.add_delete("/result/{key}", release)
    app.router.add_get("/head", get_head)
    return app


def _response_hidden(hidden, totals, lengths):
    """Select the prediction positions in each independent packed sequence."""
    import torch

    offset, pieces = 0, []
    for total, length in zip(totals, lengths, strict=True):
        if not 0 < length < total or offset + total > hidden.shape[1]:
            raise ValueError("Invalid hidden server response alignment")
        offset += total
        pieces.append(hidden[0, offset - length - 1 : offset - 1])
    selected = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return selected.to(device="cpu", dtype=torch.bfloat16).contiguous().split(lengths)


def add_arguments(parser):
    parser.add_argument("--opd-server-id", required=True)
    parser.add_argument("--opd-server-version", required=True)
    parser.add_argument("--opd-server-host", default="0.0.0.0")
    parser.add_argument("--opd-server-port", type=int, default=7999)
    parser.add_argument("--opd-server-max-bytes", type=int, default=8 * 1024**3)
    parser.add_argument(
        "--opd-server-batch-tokens",
        type=int,
        default=0,
        help="Pack queued teacher requests up to this input token budget. Zero keeps one per forward.",
    )
    parser.add_argument("--opd-server-max-requests", type=int, default=1024)
    parser.add_argument("--opd-server-max-context", type=int, default=32768)
    parser.add_argument("--opd-server-ttl", type=float, default=3600)
    return parser


def main():
    import os
    import torch
    import torch.distributed as dist
    from megatron.core.enums import ModelType
    from megatron.training.training import get_model
    from safetensors.torch import save

    from slime.agent.aiohttp_threaded import run_app_in_thread
    from slime.backends.megatron_utils.checkpoint import load_checkpoint
    from slime.backends.megatron_utils.data import DataIterator, get_batch
    from slime.backends.megatron_utils.initialize import init
    from slime.backends.megatron_utils.model_provider import get_model_provider_func
    from slime.opd.megatron import gather_hidden, head_forward, head_weight, unwrap
    from slime.opd.protocol import model_identity
    from slime.utils.arguments import parse_args
    from slime.utils.distributed_utils import init_gloo_group

    args = parse_args(add_custom_arguments=add_arguments)
    if (
        not args.debug_train_only
        or args.use_opd
        or args.pipeline_model_parallel_size != 1
        or args.context_parallel_size != 1
    ):
        raise ValueError("Hidden server requires --debug-train-only, OPD disabled, PP=CP=1")
    if args.expert_model_parallel_size != 1 or int(os.environ["WORLD_SIZE"]) != args.tensor_model_parallel_size:
        raise ValueError("Launch one TP group per server replica: WORLD_SIZE=TP, EP=1")
    if not args.bf16 or args.enable_mtp_training:
        raise ValueError("Hidden server requires BF16 and MTP disabled")
    if (
        min(args.opd_server_max_bytes, args.opd_server_max_requests, args.opd_server_max_context, args.opd_server_ttl)
        <= 0
    ):
        raise ValueError("Teacher server limits must be positive")
    if args.opd_server_batch_tokens < 0:
        raise ValueError("--opd-server-batch-tokens must be nonnegative")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    init_gloo_group()
    args.rank, args.world_size = dist.get_rank(), dist.get_world_size()
    args.no_load_optim = args.no_load_rng = True
    args.finetune = True
    init(args)
    models = get_model(get_model_provider_func(args, "actor"), ModelType.encoder_or_decoder, wrap_with_ddp=False)
    for model in models:
        model.requires_grad_(False)
        model.eval()
    load_checkpoint(models, None, None, {})
    model = models[0]
    module = unwrap(model)
    if module.output_layer.bias is not None:
        raise ValueError("Hidden server requires a bias-free head")
    local_head = head_weight(module).detach().contiguous()
    identity = model_identity(args.hf_checkpoint)
    # Avoid allocating a second full vocabulary on rank 0 just for concatenation.
    if args.world_size == 1:
        full_head = local_head
    else:
        full_head = (
            local_head.new_empty(local_head.shape[0] * args.world_size, local_head.shape[1])
            if args.rank == 0
            else None
        )
        dist.gather(local_head, list(full_head.chunk(args.world_size)) if args.rank == 0 else None, dst=0)
    store, handle = None, None
    if args.rank == 0:
        head = full_head[: identity["vocab_size"]].to(device="cpu", dtype=torch.bfloat16).contiguous()
        del full_head
        head_hash = hashlib.sha256(memoryview(head.view(torch.uint8).numpy())).hexdigest()
        info = identity | {
            "protocol": 1,
            "teacher_id": args.opd_server_id,
            "version": args.opd_server_version,
            "head_hash": head_hash,
        }
        store = TargetStore(
            info,
            args.opd_server_max_bytes,
            args.opd_server_max_requests,
            args.opd_server_max_context,
            args.opd_server_ttl,
        )
        handle = run_app_in_thread(build_app(store, head), host=args.opd_server_host, port=args.opd_server_port)

    def hidden_forward(layer, input_, **kwargs):
        return gather_hidden(layer, input_), None

    try:
        while True:
            request = [store.next_batch(args.opd_server_batch_tokens) if args.rank == 0 else None]
            if args.world_size > 1:
                dist.broadcast_object_list(request, src=0)
            jobs = request[0]
            service_started = time.perf_counter()
            totals = [len(payload["tokens"]) for _, payload in jobs]
            lengths = [payload["response_length"] for _, payload in jobs]
            tokens = torch.tensor(
                [token for _, payload in jobs for token in payload["tokens"]], device="cuda", dtype=torch.long
            )
            data = {
                "tokens": tokens.split(totals),
                "total_lengths": totals,
                "response_lengths": lengths,
                "loss_masks": torch.ones(sum(lengths), device="cuda", dtype=torch.int).split(lengths),
            }
            batch = get_batch(DataIterator(data, [list(range(len(jobs)))]), list(data), args.data_pad_size_multiplier)
            if args.rank == 0:
                torch.cuda.reset_peak_memory_stats()
                prefill_start, prefill_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                prefill_start.record()
            # Captures the final normalized prediction-head input, without executing the head GEMM.
            with torch.inference_mode(), head_forward(model, hidden_forward):
                hidden = model(
                    input_ids=batch["tokens"],
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=batch["packed_seq_params"],
                    loss_mask=batch["full_loss_masks"],
                )
            if args.rank == 0:
                prefill_end.record()
                copy_started = time.perf_counter()
                responses = _response_hidden(hidden, totals, lengths)
                # Report the latency experienced by each job; prefill is shared.
                metrics = {
                    "prefill_s": prefill_start.elapsed_time(prefill_end) / 1000,
                    "d2h_wait_s": time.perf_counter() - copy_started,
                    "rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                }
                for (key, _), response in zip(jobs, responses, strict=True):
                    serialize_started = time.perf_counter()
                    result = save({"hidden": response})
                    metrics["serialize_s"] = time.perf_counter() - serialize_started
                    metrics["service_s"] = time.perf_counter() - service_started
                    store.finish(key, result, metrics=metrics)
                del responses, response, result
            del hidden
    finally:
        if handle is not None:
            handle.stop()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
