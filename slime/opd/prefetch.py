"""Learner-side hidden transport. Only the side-stream coordinator touches CUDA."""

import ctypes
import mmap
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from multiprocessing.connection import Connection

import torch
import torch.distributed as dist

from slime.observability.opd_metrics import get_collector


def _shutdown(process, pipe, fd):
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    finally:
        pipe.close()
        os.close(fd)


class HiddenTransport:
    """One reusable subprocess per TP leader. The anonymous file dies with its last fd."""

    def __init__(self, cfg, device):
        self.device = torch.device(device)
        self.budget = cfg["hidden_prefetch_bytes"]
        self.timeout = cfg["timeout_seconds"]
        self.stream = torch.cuda.Stream(device=device) if self.device.type == "cuda" else None
        self.region = self.host = None
        self.capacity = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opd-h2d")
        self.fd = os.memfd_create("opd-hidden")
        parent, child = socket.socketpair()
        try:
            os.ftruncate(self.fd, self.budget)
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "slime.opd.hidden_worker",
                    str(child.fileno()),
                    str(self.fd),
                    str(cfg["hidden_prefetch_per_endpoint"]),
                    str(self.timeout),
                ],
                pass_fds=(child.fileno(), self.fd),
            )
            self.pipe = Connection(parent.detach())
        except BaseException:
            os.close(self.fd)
            raise
        finally:
            parent.close()
            child.close()
        self._finalize = weakref.finalize(self, _shutdown, self.process, self.pipe, self.fd)

    def reserve(self, size):
        size = min(self.budget, size)
        if size <= self.capacity:
            return
        self._unmap()
        self.region = mmap.mmap(self.fd, size)
        if self.stream is not None:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.region))
            torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(ptr, size, 0))
            self.ptr = ptr
        self.host = torch.frombuffer(self.region, dtype=torch.bfloat16, count=size // 2)
        self.capacity = size

    def _unmap(self):
        if self.region is not None:
            if self.stream is not None:
                self.stream.synchronize()
            self.host = None
            if hasattr(self, "ptr"):
                torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.ptr))
                del self.ptr
            self.region.close()
            self.region = None
            self.capacity = 0

    def receive(self):
        if not self.pipe.poll(self.timeout + 5):
            raise TimeoutError("No response from MOPD hidden worker")
        number, value, error = self.pipe.recv()
        if error:
            raise RuntimeError(f"MOPD hidden worker request {number} failed: {error}")
        return number, value

    def control(self, command, value=None):
        self.pipe.send((command, value))
        name, result = self.receive()
        if name != command:
            raise RuntimeError("MOPD hidden worker responses out of order")
        return result

    def close(self, *, cancel=False):
        if not self._finalize.alive:
            return
        if not cancel:
            try:
                self.pipe.send(("stop", None))
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            self._finalize()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self._unmap()


@dataclass
class _Sample:
    target: dict
    tokens: torch.Tensor
    mask: bytes
    width: int
    head_hash: str
    destination: int

    @property
    def size(self):
        return self.mask.count(1) * self.width * 2


def _plan(runtime, data, transport):
    """Issue requests in iterator order, writing to teacher-major GPU offsets."""
    batches = []
    for indices in data["micro_batch_indices"]:
        samples, sizes = [], {}
        for i in indices:
            target = data["opd_targets"][i]
            tokens, mask = data["_opd_cpu_inputs"][i]
            n = data["response_lengths"][i]
            if n <= 0 or len(tokens) <= n or len(mask) != n or len(tokens) != data["total_lengths"][i]:
                raise ValueError("Invalid MOPD prefetch token/mask alignment")
            info = runtime.info(target, transport=transport)
            name = target["teacher_id"]
            selected = mask.ne(0).numpy().tobytes()
            sample = _Sample(
                target.copy(), tokens, selected, info["hidden_size"], info["head_hash"], sizes.get(name, 0)
            )
            if sample.size > transport.budget:
                raise ValueError(f"One supervised hidden needs {sample.size} bytes; increase hidden_prefetch_bytes")
            sizes[name] = sample.destination + sample.size
            samples.append(sample)
        offset = 0
        for name, size in sizes.items():
            sizes[name] = offset
            offset += size
        for sample in samples:
            sample.destination += sizes[sample.target["teacher_id"]]
        batches.append(samples)
    return batches


class HiddenPrefetch:
    """One ordered rollout, independent of optimizer-step and replay boundaries."""

    def __init__(self, runtime, data, transport):
        self.transport = transport
        self.batches = _plan(runtime, data, transport)
        if "num_microbatches" in data and sum(data["num_microbatches"]) != len(self.batches):
            raise ValueError("MOPD hidden prefetch schedule differs from optimizer steps")
        self.offset = 0
        self.pending = [Future() for _ in self.batches]
        self.cancelled = threading.Event()
        # At most one future microbatch is resident on the GPU.
        self.stage = threading.Semaphore(1)
        transport.reserve(sum(s.size for b in self.batches for s in b))
        self.task = transport.executor.submit(self._run)

    def _run(self):
        try:
            stream = self.transport.stream
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                self._transfer()
        except BaseException as exc:
            for future in self.pending:
                if future is not None and not future.done():
                    future.set_exception(exc)
            raise

    def _transfer(self):
        io = self.transport
        jobs = [s for batch in self.batches for s in batch]
        active, completed = deque(), {}
        issued = cursor = safe = 0
        capacity = io.capacity

        # The absolute producer cursor wraps in the same mapping. A released
        # range can only be overwritten after DMA has finished reading it.
        def fill():
            nonlocal issued, cursor, safe
            while issued < len(jobs) and len(active) < 32 and not self.cancelled.is_set():
                sample = jobs[issued]
                size = sample.size
                start = cursor
                if capacity and start % capacity + size > capacity:
                    start += capacity - start % capacity
                if active and start + size > active[0][1] + capacity:
                    break
                if start + size > safe + capacity:
                    if io.stream is not None:
                        io.stream.synchronize()
                    safe = active[0][1] if active else start
                offset = start % capacity if capacity else 0
                args = (
                    sample.target,
                    sample.tokens.long().numpy().tobytes(),
                    sample.mask,
                    sample.width,
                    sample.head_hash,
                    offset,
                )
                io.pipe.send((issued, args))
                active.append((issued, start))
                cursor = start + size
                issued += 1

        if io.stream is not None:
            # A completed rollout can return before its last DMA event fires.
            io.stream.synchronize()
        fill()
        for i, batch in enumerate(self.batches):
            self.stage.acquire()
            if self.cancelled.is_set():
                return
            packed = torch.empty(sum(s.size for s in batch) // 2, device=io.device, dtype=torch.bfloat16)
            metrics = []
            for sample in batch:
                if self.cancelled.is_set():
                    return
                number, start = active[0]
                while number not in completed:
                    job, result = io.receive()
                    completed[job] = result
                counters, observations, ready = completed.pop(number)
                observations.update(
                    hidden_prefetch_queue_depth=len(active), hidden_prefetch_inflight_bytes=cursor - start
                )
                metrics.append((counters, observations, ready))
                if sample.size:
                    src = start % capacity // 2
                    dst = sample.destination // 2
                    n = sample.size // 2
                    with get_collector().time("hidden_h2d", gpu=io.stream is not None):
                        packed[dst : dst + n].copy_(io.host[src : src + n], non_blocking=True)
                active.popleft()
                fill()
            event = io.stream.record_event() if io.stream is not None else None
            self.pending[i].set_result((packed, event, metrics))
            del packed

    def consume(self, targets, masks, widths):
        if self.offset >= len(self.batches):
            raise ValueError("MOPD prefetch order exhausted before the training schedule")
        batch = self.batches[self.offset]
        if len(batch) != len(targets):
            raise ValueError("MOPD prefetch order differs from training schedule")
        for sample, target, mask in zip(batch, targets, masks, strict=True):
            if (
                any(sample.target[k] != target[k] for k in ("teacher_id", "version", "request_id"))
                or sample.mask != mask.ne(0).numpy().tobytes()
                or sample.width != widths[target["teacher_id"]]
            ):
                raise ValueError("MOPD prefetch order, mask or width differs from training schedule")
        collector = get_collector()
        with collector.time("target_wait"):
            packed, event, metrics = self.pending[self.offset].result()
        self.pending[self.offset] = None
        self.offset += 1
        self.stage.release()
        if event is not None:
            stream = torch.cuda.current_stream(packed.device)
            stream.wait_event(event)
            packed.record_stream(stream)
        now = time.monotonic()
        collector.add("hidden_prefetched_samples", len(batch))
        for counters, observations, ready in metrics:
            collector.observe("hidden_prefetch_lead_s", now - ready)
            for key, value in counters.items():
                collector.add(key, value)
            for key, value in observations.items():
                collector.observe(key, value)
        return packed

    def finish(self):
        if self.offset != len(self.batches):
            raise ValueError("MOPD prefetch order has unconsumed microbatches")
        self.task.result()
        get_collector().add("hidden_delete_failures", self.transport.control("stats"))

    def cancel(self):
        self.cancelled.set()
        self.stage.release()
        try:
            self.transport.close(cancel=True)
        finally:
            # The coordinator may have exited between batches without
            # publishing a result. Wake any consumer waiting at that boundary.
            for future in self.pending:
                if future is not None:
                    future.cancel()


def close_transport(runtime, *, cancel=False):
    io = getattr(runtime, "transport", None)
    if io is not None:
        del runtime.transport
        io.close(cancel=cancel)


@contextmanager
def prefetch_targets(args, model, data, *, last=False):
    """Start as soon as the ordered CPU rollout is available, before student routing."""
    from megatron.core import mpu

    from .megatron import Targets, head_weight, unwrap

    module = unwrap(model)
    if not hasattr(module, "_opd_targets"):
        module._opd_targets = Targets(args)
    runtime = module._opd_targets
    leader = mpu.get_tensor_model_parallel_rank() == 0
    enabled = runtime.cfg.get("hidden_prefetch", True)
    parallel = runtime.cfg.get("head_parallel_size", 1) > 1
    if not enabled and not parallel:
        yield
        return
    loader = None
    try:
        error = None
        if parallel:
            try:
                runtime.head_parallel.check_schedule(data)
            except Exception as exc:
                error = repr(exc)
        if leader and enabled and not error:
            if data.get("_opd_cpu_inputs") is None:
                get_collector().add("hidden_prefetch_fallbacks", 1)
            else:
                try:
                    if not hasattr(runtime, "transport"):
                        runtime.transport = HiddenTransport(runtime.cfg, head_weight(module).device)
                    loader = HiddenPrefetch(runtime, data, runtime.transport)
                    runtime.prefetch = loader
                    get_collector().add("hidden_prefetch_fallbacks", 0)
                    get_collector().observe("hidden_prefetch_pinned_bytes", runtime.transport.capacity)
                except Exception as exc:
                    error = repr(exc)

        # Propagate startup errors before any EP head broadcast or model
        # collective. Runtime transfer failures use _load_targets' TP handshake.
        if dist.get_world_size() > 1:
            from slime.utils.distributed_utils import get_gloo_group

            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error, group=get_gloo_group())
            error = next((e for e in errors if e), None)
        if error:
            raise RuntimeError(f"MOPD hidden prefetch startup failed: {error}")
        yield
        if loader is not None:
            loader.finish()
    except BaseException:
        if loader is not None:
            loader.cancel()
        close_transport(runtime, cancel=True)
        raise
    finally:
        if loader is not None:
            del runtime.prefetch
        if last:
            close_transport(runtime)
