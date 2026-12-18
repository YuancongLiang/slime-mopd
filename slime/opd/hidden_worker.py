"""CPU-only HTTP consumer. No imports of Torch, Ray or the training runtime."""

import asyncio
import http.client
import json
import mmap
import os
import sys
import threading
import time
from array import array
from multiprocessing.connection import Connection
from urllib.parse import urlsplit

from .protocol import download_metrics, read_bf16, resolve_selection


class HTTP:
    """Keep connections local to each I/O thread, including TLS state."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.local = threading.local()

    def request(self, endpoint, path, method="GET", payload=None, reader=None):
        url = urlsplit(endpoint)
        cache = self.local.__dict__
        reused = endpoint in cache
        if endpoint not in cache:
            cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            cache[endpoint] = cls(url.hostname, url.port, timeout=self.timeout)
        conn = cache[endpoint]
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request(method, url.path.rstrip("/") + path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if reader is not None and response.status == 200:
                    return response.status, reader(response)
                data = response.read(65537)
                if len(data) > 65536:
                    raise ValueError("Oversized teacher control response")
                if response.status >= 300 and response.status not in (404, 429):
                    raise RuntimeError(f"Teacher {method} {path} HTTP {response.status}: {data[:256]!r}")
                return response.status, data
        except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
            cache.pop(endpoint).close()
            # A keep-alive connection can expire between rollouts. Only
            # replay an idempotent request, once, on a fresh connection.
            if reused and method in ("GET", "DELETE"):
                return self.request(endpoint, path, method, payload, reader)
            raise
        except BaseException:
            cache.pop(endpoint).close()
            raise


class Worker:
    def __init__(self, pipe, region, concurrency, timeout):
        self.pipe, self.region = pipe, region
        self.timeout = timeout
        self.http = HTTP(timeout)
        self.limit = concurrency
        self.endpoints = {}
        self.global_limit = asyncio.Semaphore(16)
        self.tasks = set()
        self.deletes = {}
        self.release_batch = []
        self.delete_failures = 0

    async def request(self, endpoint, *args, **kwargs):
        if endpoint not in self.endpoints:
            self.endpoints[endpoint] = asyncio.Semaphore(self.limit)
        async with self.endpoints[endpoint], self.global_limit:
            return await asyncio.to_thread(self.http.request, endpoint, *args, **kwargs)

    async def release(self, key):
        # The wire protocol exposes one DELETE per id. Coalesce completions
        # over a short interval, then drain the batch with bounded fan-out.
        # Skipped and superseded requests also enqueue DELETEs, even when
        # their selected rows occupy zero bytes in the shared-memory window.
        while key not in self.deletes and len(self.deletes) >= 64:
            await asyncio.wait(list(self.deletes.values()), return_when=asyncio.FIRST_COMPLETED)
        if key in self.deletes:
            return
        loop = asyncio.get_running_loop()
        self.deletes[key] = loop.create_future()
        self.release_batch.append(key)
        if len(self.release_batch) == 1:
            loop.call_later(0.002, self.flush)
        if len(self.release_batch) >= 16:
            self.flush()

    def flush(self):
        for key in self.release_batch:
            task = asyncio.create_task(self.delete(key))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        self.release_batch.clear()

    async def delete(self, key):
        try:
            status, _ = await self.request(*key, method="DELETE")
            if status not in (200, 204, 404):
                raise RuntimeError(f"DELETE HTTP {status}")
        except Exception:
            # The tensor was already delivered. Do not discard good data
            # because release failed; the teacher also has a TTL.
            self.delete_failures += 1
        finally:
            self.deletes.pop(key).set_result(None)

    async def fetch(self, target, tokens, mask, width, head_hash, offset):
        length = len(mask)
        tokens = array("q", tokens).tolist()
        selection = resolve_selection(target, tokens, length, mask)
        request = selection.request
        key = request["request_id"]
        endpoint = request["endpoint"]
        path = "/result/" + key
        release = (endpoint, path)
        if selection.stale is not None:
            # The submitted rows do not cover the final mask. Free the old
            # cache entry and request exactly the rows used for training.
            await self.release((endpoint, "/result/" + selection.stale))
        if not selection.needed:
            # Nothing to read. Still free a submitted entry, but skip the GET.
            if selection.returned:
                await self.release(release)
            return {"hidden_skipped_samples": 1}, {}, time.monotonic()
        if release in self.deletes:
            await asyncio.shield(self.deletes[release])
        started = time.monotonic()
        delay = 0.005
        polls = resubmits = rejections = 0

        def read(response):
            if response.getheader("X-OPD-Head") != head_hash:
                raise ValueError("Teacher hidden/head version mismatch")
            if response.getheader("X-OPD-Request-Id", key) != key:
                raise ValueError("Teacher result request_id mismatch")
            before = time.monotonic()
            counters, observations = download_metrics(
                response.headers, target["teacher_id"], before - started, polls, len(tokens), length, selection
            )
            with memoryview(self.region)[offset : offset + selection.needed * width * 2] as dest:
                read_bf16(
                    response.readinto,
                    response.getheader("Content-Length"),
                    "hidden",
                    (selection.returned, width),
                    selection.returned * width * 2 + 65536,
                    dest,
                    selection.read,
                )
            now = time.monotonic()
            counters.update(
                hidden_download_s=now - before, hidden_resubmits=resubmits, teacher_capacity_rejections=rejections
            )
            observations["target_wait_latency_s"] = now - started
            return counters, observations, now

        while True:
            polls += 1
            status, result = await self.request(endpoint, path, reader=read)
            if status == 200:
                await self.release(release)
                return result
            if status == 404:
                resubmits += 1
                status, body = await self.request(
                    endpoint,
                    "/submit",
                    "POST",
                    request | {"tokens": tokens, "response_length": length, "learner_request": True},
                )
                if status in (200, 202):
                    if json.loads(body).get("request_id") != key:
                        raise ValueError("Teacher submit request_id mismatch")
                elif status != 429:
                    raise RuntimeError(f"Teacher submit HTTP {status}")
            elif status not in (202, 429):
                raise RuntimeError(f"Teacher result HTTP {status}")
            rejections += int(status == 429)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.2)

    async def dispatch(self, number, args):
        try:
            if number == "info":
                status, body = await self.request(args, "/info")
                if status != 200:
                    raise RuntimeError(f"Teacher info HTTP {status}")
                result = json.loads(body)
            else:
                # A deadline covers the complete poll and resubmission loop.
                result = await asyncio.wait_for(self.fetch(*args), self.timeout)
            self.pipe.send((number, result, None))
        except Exception as exc:
            self.pipe.send((number, None, repr(exc)))

    async def run(self):
        while True:
            try:
                number, args = await asyncio.to_thread(self.pipe.recv)
            except (EOFError, OSError):
                # A Ray actor can be killed mid-request. Close all sockets
                # and mappings even when a blocking read has a long timeout.
                os._exit(0)
            if number == "stop":
                self.flush()
                if self.deletes:
                    await asyncio.gather(*self.deletes.values())
                return
            elif number == "stats":
                self.pipe.send((number, self.delete_failures, None))
                self.delete_failures = 0
            else:
                task = asyncio.create_task(self.dispatch(number, args))
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)


if __name__ == "__main__":
    channel, fd, concurrency, timeout = sys.argv[1:]
    with Connection(int(channel)) as pipe, mmap.mmap(int(fd), 0) as region:
        asyncio.run(Worker(pipe, region, int(concurrency), float(timeout)).run())
