"""Opt-in admission for dedicated synchronous SGLang text engines."""

import asyncio
import math
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import httpx

from slime.utils.staleness import generation_versions, require_version


def validate_pool(args):
    delay = getattr(args, "rollout_backup_delay_s", None)
    repetitions = getattr(args, "rollout_repeat_count", 0)
    if not getattr(args, "rollout_length_pools", False):
        if delay is not None or repetitions or getattr(args, "rollout_pool_reserve_tokens", 0):
            raise ValueError("Streaming request controls require --rollout-length-pools")
        return
    if (
        not args.sync_policy_binding
        or args.use_rollout_routing_replay
        or args.use_opd
        or args.rollout_top_p != 1
        or args.use_score_centering
        or args.sglang_dp_size not in (None, 1)
        or args.rollout_function_path != "slime.rollout.sglang_rollout.generate_rollout"
    ):
        raise ValueError("Length pools require synchronous token-ID text generation, DP=1 engines and plain logprobs")
    if args.rollout_pool_reserve_tokens < 0 or repetitions < 0 or repetitions == 1 or args.rollout_repeat_period < 1:
        raise ValueError("Invalid length pool reserve or repetition thresholds")
    if delay is not None and (
        not args.allow_static_rollout_race or args.custom_generate_function_path or not 0 < delay < math.inf
    ):
        raise ValueError("Backup sampling requires a positive delay and --allow-static-rollout-race")


@dataclass
class Engine:
    url: str
    context: int
    capacity: int
    slots: int
    active: int = 0
    reserved: int = 0

    def fits(self, size):
        return size <= min(self.context, self.capacity)

    @property
    def pressure(self):
        return max(self.active / self.slots, self.reserved / self.capacity)


class Repetition:
    """Detect adjacent equal raw token blocks, including across SSE frames."""

    def __init__(self, count, max_period):
        self.count = count
        self.history = deque(maxlen=max_period + 1)
        self.runs = [0] * (max_period + 1)

    def feed(self, tokens):
        if not self.count:
            return False
        for token in tokens:
            for period in range(1, min(len(self.history) + 1, len(self.runs))):
                self.runs[period] = self.runs[period] + 1 if self.history[-period] == token else 0
                if self.runs[period] >= (self.count - 1) * period:
                    return True
            self.history.append(token)
        return False


class Request:
    def __init__(self, args):
        self.guard = SimpleNamespace(args=args)
        self.version = require_version(args.rollout_weight_version)
        self.detector = Repetition(args.rollout_repeat_count, args.rollout_repeat_period)
        self.rid = uuid.uuid4().hex
        self.tokens = 0
        self.engine = None
        self.wait = 0

    def observe(self, version, count):
        if require_version(version) != self.version:
            raise ValueError("Streaming generation crossed a publication boundary")
        self.tokens += count

    def stop(self, pairs):
        return self.detector.feed(pair[1] for pair in pairs)


class GenerationPool:
    def __init__(self, args, engines):
        self.args = args
        self.engines = engines
        self.condition = asyncio.Condition()
        self.metrics = Counter()
        self.waiting = 0

    @classmethod
    async def discover(cls, args):
        from slime.utils.http_utils import get

        async def load(url):
            base = url.removesuffix("/generate")
            info, status = await asyncio.gather(
                get(base + "/server_info", timeout=10), get(base + "/v1/loads?include=core", timeout=10)
            )
            if len(status["loads"]) != 1:
                raise ValueError("Length pools require one scheduler per endpoint")
            load = status["loads"][0]
            engine = Engine(
                url, int(info["context_length"]), int(load["max_total_num_tokens"]), int(load["max_running_requests"])
            )
            if min(engine.context, engine.capacity, engine.slots) <= 0:
                raise ValueError(f"Missing engine capacity at {url}")
            return engine

        urls = args.sync_student_urls
        if not urls or len(set(urls)) != len(urls):
            raise ValueError("No unique published synchronous engines")
        return cls(args, await asyncio.gather(*(load(url) for url in urls)))

    @asynccontextmanager
    async def reserve(self, request, size, avoid=None):
        candidates = [e for e in self.engines if e.fits(size) and (avoid is None or e.context == avoid.context)]
        if not candidates:
            raise ValueError(f"No published engine fits {size} tokens including reserve")
        start = time.monotonic()
        async with self.condition:
            self.waiting += 1
            try:
                while True:
                    free = [e for e in candidates if e.active < e.slots and e.reserved + size <= e.capacity]
                    if free:
                        break
                    self.metrics["peak_queue"] = max(self.waiting, self.metrics["peak_queue"])
                    await self.condition.wait()
                engine = min(free, key=lambda e: (e is avoid, e.context, e.pressure, e.url))
                request.engine = engine
                request.wait = time.monotonic() - start
                engine.reserved += size
                engine.active += 1
                self.metrics["queue_s"] += request.wait
                self.metrics["requests"] += 1
                self.metrics["peak_slots"] = max(self.metrics["peak_slots"], engine.active)
                self.metrics["peak_reserved_tokens"] = max(self.metrics["peak_reserved_tokens"], engine.reserved)
            finally:
                self.waiting -= 1
        try:
            yield engine
        finally:
            async with self.condition:
                engine.reserved -= size
                engine.active -= 1
                self.condition.notify_all()

    async def _send(self, engine, payload, request):
        from slime.utils.http_utils import _http_client, _post

        return await _post(_http_client, engine.url, payload, max_retries=1, progress=request)

    async def _abort(self, engine, rid):
        from slime.utils.http_utils import _http_client

        response = await _http_client.post(
            engine.url.removesuffix("/generate") + "/abort_request", json={"rid": rid}, timeout=5
        )
        response.raise_for_status()

    async def _run(self, request, payload, size, avoid):
        async with self.reserve(request, size, avoid) as engine:
            interval = 16
            if not getattr(self.args, "sglang_incremental_streaming_output", False):
                interval = max(interval, payload["sampling_params"]["max_new_tokens"] // 64)
            params = dict(payload["sampling_params"], stream_interval=interval)
            if avoid is not None and "sampling_seed" in params:
                params["sampling_seed"] = (params["sampling_seed"] + 1_000_003) % (2**31)
            terminal = False
            try:
                reply = await self._send(
                    engine, dict(payload, stream=True, rid=request.rid, sampling_params=params), request
                )
                meta = reply["meta_info"]
                reason = meta["finish_reason"]["type"]
                terminal = reason != "repetition"
                if reason not in ("stop", "length", "repetition") or not 0 < request.tokens <= params["max_new_tokens"]:
                    raise ValueError(f"Invalid generation completion {reason}, {request.tokens} tokens")
                if any(int(v) != request.version for v in generation_versions(meta, request.tokens)):
                    raise ValueError("Generation version spans differ from the published policy")
                pairs = meta["output_token_logprobs"]
                if (
                    len(pairs) != request.tokens
                    or any(type(pair[1]) is not int or pair[1] < 0 or not math.isfinite(pair[0]) for pair in pairs)
                    or reply.get("output_ids") is not None
                    and reply["output_ids"] != [pair[1] for pair in pairs]
                ):
                    raise ValueError("Corrupt token IDs or log probabilities in generation")
                if reason == "repetition":
                    # Slime treats controlled early cuts as truncations. Keep the actual cause separately.
                    meta["finish_reason"] = {"type": "length"}
                return reply, reason
            finally:
                if not terminal:
                    await self._abort(engine, request.rid)
                    self.metrics["aborts"] += 1

    async def generate(self, payload):
        params = payload["sampling_params"]
        if (
            "input_ids" not in payload
            or not payload.get("return_logprob")
            or payload.get("stream")
            or params.get("top_p", 1.0) != 1.0
            or params.get("n", 1) != 1
            or params["max_new_tokens"] <= 0
        ):
            raise ValueError("Length pools require one token-ID request with plain logprobs")
        size = len(payload["input_ids"]) + params["max_new_tokens"] + self.args.rollout_pool_reserve_tokens
        primary = Request(self.args)
        tasks = {}
        completed = asyncio.Queue()

        def start(request, avoid=None):
            task = asyncio.create_task(self._run(request, payload, size, avoid))
            task.add_done_callback(completed.put_nowait)
            tasks[task] = request

        start(primary)
        winner = None
        try:
            delay = self.args.rollout_backup_delay_s
            if delay is not None:
                done, _ = await asyncio.wait(tasks, timeout=delay)
                if (
                    not done
                    and primary.engine is not None
                    and any(
                        e.context == primary.engine.context and e.active < e.slots and e.reserved + size <= e.capacity
                        for e in self.engines
                    )
                ):
                    start(Request(self.args), primary.engine)
                    self.metrics["backups"] += 1
            # Only a valid terminal response wins. A low reward never launches a second request.
            for _ in range(len(tasks)):
                task = await completed.get()
                try:
                    output, cause = task.result()
                except (OSError, httpx.TransportError):
                    self.metrics["transport_failures"] += 1
                    continue
                winner = tasks[task]
                break
            if winner is None:
                raise RuntimeError("All generation requests failed")
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            extra = sum(r.tokens for r in tasks.values() if r is not winner)
            self.metrics["discarded_observed_tokens"] += extra
            for result in results:
                if isinstance(result, Exception) and not isinstance(result, (OSError, httpx.TransportError)):
                    raise result
        if winner is not primary:
            self.metrics["backup_wins"] += 1
        self.metrics["accepted_tokens"] += winner.tokens
        self.metrics["finish_" + cause] += 1
        return output, dict(
            endpoint=winner.engine.url,
            context=winner.engine.context,
            version=winner.version,
            stop=cause,
            backup_won=winner is not primary,
            requests=len(tasks),
            queue_s=winner.wait,
            tokens=winner.tokens,
            discarded_observed_tokens=extra,
        )
