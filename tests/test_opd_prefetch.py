"""Loopback HTTP contract for the process-based CPU window and the CUDA staging path."""

import asyncio
import threading
import time
from argparse import Namespace
from collections import Counter
from unittest.mock import patch

import pytest
import torch
from aiohttp import web
from safetensors.torch import save

from slime.agent.aiohttp_threaded import run_app_in_thread
from slime.observability.opd_metrics import get_collector
from slime.opd.megatron import Targets
from slime.opd.prefetch import HiddenPrefetch, HiddenTransport
from slime.opd.protocol import request_id

NUM_GPUS = 0


class Teacher:
    def __init__(self):
        self.info = dict(
            protocol=1,
            teacher_id="a",
            version="1",
            model_hash="c" * 64,
            tokenizer_hash="b" * 64,
            hidden_size=8,
            vocab_size=128,
            head_hash="d" * 64,
        )
        self.active = self.peak = 0
        self.delays = {}
        self.polls = Counter()
        self.order, self.submissions, self.releases = [], [], []
        self.status = {}
        self.headers = {}
        self.started = threading.Event()
        self.delete_gate = threading.Event()
        self.delete_gate.set()
        self.malformed = None
        self.values = {}

    async def handle(self, req):
        if req.path == "/b/info":
            return web.json_response(self.info | dict(teacher_id="b", hidden_size=12, model_hash="e" * 64))
        if req.path == "/info":
            return web.json_response(self.info)
        if req.path == "/submit":
            payload = await req.json()
            self.submissions.append(payload)
            if len(self.submissions) == 1:
                return web.Response(status=429)
            return web.json_response({"request_id": payload["request_id"]}, status=202)
        key = req.path.split("/")[-1]
        if req.method == "DELETE":
            while not self.delete_gate.is_set():
                await asyncio.sleep(0.005)
            self.releases.append(key)
            return web.Response(status=204)
        self.started.set()
        self.active += 1
        self.peak = max(self.active, self.peak)
        self.polls[key] += 1
        try:
            if self.status.get(key):
                return web.Response(status=self.status[key].pop(0))
            await asyncio.sleep(self.delays.get(key, 0))
            self.order.append(key)
            return web.Response(
                body=self.malformed or save({"hidden": self.values[key]}),
                headers={"X-OPD-Head": self.info["head_hash"]} | self.headers,
            )
        finally:
            self.active -= 1


@pytest.fixture
def teacher():
    service = Teacher()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", service.handle)
    handle = run_app_in_thread(app, host="127.0.0.1", port=0)
    endpoint = f"http://127.0.0.1:{handle.port}"
    cfg = dict(
        teachers={"a": dict(endpoints=[endpoint], version="1", model_hash="c" * 64)},
        hidden_prefetch_bytes=4096,
        hidden_prefetch_per_endpoint=2,
        timeout_seconds=10,
    )
    identity = {k: service.info[k] for k in ("model_hash", "tokenizer_hash", "vocab_size", "hidden_size")}
    with patch(
        "slime.opd.megatron.model_identity", return_value=identity | dict(hidden_size=4, model_hash="a" * 64)
    ):
        runtime = Targets(Namespace(opd_resolved=cfg, hf_checkpoint="test"))
    data = dict(
        micro_batch_indices=[[2, 0], [1], [3]],
        opd_targets=[],
        _opd_cpu_inputs=[],
        response_lengths=[4] * 4,
        total_lengths=[7] * 4,
    )
    ids = []
    for i in range(4):
        tokens = torch.arange(7) + i
        key = request_id("a", "1", tokens.tolist(), 4)
        ids.append(key)
        data["opd_targets"].append(dict(teacher_id="a", version="1", endpoint=endpoint, request_id=key))
        data["_opd_cpu_inputs"].append((tokens, torch.tensor([0, 1, 1, 0])))
        service.values[key] = torch.arange(32, dtype=torch.bfloat16).view(4, 8) + i
    collector = get_collector()
    collector.__init__()
    collector.enabled = True
    try:
        yield service, runtime, data, ids
    finally:
        service.delete_gate.set()
        collector.__init__()
        runtime.client.close()
        handle.stop()


def take(loader, data, indices):
    return loader.consume(
        [data["opd_targets"][i] for i in indices], [data["_opd_cpu_inputs"][i][1] for i in indices], {"a": 8}
    )


def test_concurrent_reorder_retry_and_nonblocking_delete(teacher):
    service, runtime, data, ids = teacher
    service.status[ids[2]] = [404, 404, 202, 202]
    service.delays[ids[2]] = 0.08
    service.delays[ids[0]] = 0.01
    io = HiddenTransport(runtime.cfg, "cpu")
    try:
        loader = HiddenPrefetch(runtime, data, io)
        for indices in data["micro_batch_indices"]:
            value = take(loader, data, indices)
            expected = torch.cat([service.values[ids[i]][1:3] for i in indices])
            assert torch.equal(value.view(-1, 8), expected)
        loader.finish()
        assert service.order.index(ids[0]) < service.order.index(ids[2])
        assert service.peak == 2
        assert all(p["learner_request"] for p in service.submissions)
        counters = get_collector().counters
        assert counters["hidden_resubmits"] == 2 and counters["teacher_capacity_rejections"] == 1
        assert counters["hidden_ready_misses"] == 1 and counters["hidden_ready_hits"] == 3
        assert counters["hidden_download_bytes"] > 4 * 64
    finally:
        io.close()
    assert sorted(service.releases) == sorted(ids)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_backpressure_reuse_across_steps_and_rollouts(teacher, device):
    service, runtime, data, ids = teacher
    runtime.cfg["hidden_prefetch_bytes"] = 32
    service.delays[ids[2]] = 0.15
    io = HiddenTransport(runtime.cfg, device)
    try:
        for step in range(2):
            loader = HiddenPrefetch(runtime, data, io)
            assert io.capacity == 32
            if device == "cuda":
                assert io.host.is_pinned()
            if not step:
                assert service.started.wait(2)
                time.sleep(0.02)
                assert list(service.polls) == [ids[2]]
            for indices in data["micro_batch_indices"]:
                expected = torch.cat([service.values[ids[i]][1:3] for i in indices])
                assert torch.equal(take(loader, data, indices).cpu().view(-1, 8), expected)
            loader.finish()
        assert max(get_collector().observations["hidden_prefetch_inflight_bytes"]) == 32
        assert service.peak == 1
    finally:
        io.close()
    assert io.process.poll() is not None and io.region is None


@pytest.mark.parametrize(
    "case,message",
    [
        ("error", "500"),
        ("hash", "hidden/head"),
        ("request", "request_id"),
        ("dtype", "shape/dtype"),
        ("shape", "shape/dtype"),
        ("length", "header|truncated"),
        ("tokens", "trajectory"),
    ],
)
def test_reject_invalid_transfer(teacher, case, message):
    service, runtime, data, ids = teacher
    data["micro_batch_indices"] = [[2]]
    if case == "error":
        service.status[ids[2]] = [500]
    elif case == "hash":
        service.headers["X-OPD-Head"] = "e" * 64
    elif case == "request":
        service.headers["X-OPD-Request-Id"] = "e" * 64
    elif case == "dtype":
        service.malformed = save({"hidden": torch.zeros(4, 8, dtype=torch.float16)})
    elif case == "shape":
        service.malformed = save({"hidden": torch.zeros(8, 4, dtype=torch.bfloat16)})
    elif case == "length":
        service.malformed = save({"hidden": service.values[ids[2]]})[:-1]
    else:
        data["_opd_cpu_inputs"][2][0][0] += 1
    io = HiddenTransport(runtime.cfg, "cpu")
    loader = HiddenPrefetch(runtime, data, io)
    try:
        with pytest.raises(RuntimeError, match=message):
            take(loader, data, [2])
    finally:
        loader.cancel()
    assert not service.releases and io.process.poll() is not None and io.region is None


def test_wrong_order_and_cancel_blocked_worker(teacher):
    service, runtime, data, ids = teacher
    service.delays[ids[2]] = 5
    io = HiddenTransport(runtime.cfg, "cpu")
    loader = HiddenPrefetch(runtime, data, io)
    try:
        assert service.started.wait(3)
        with pytest.raises(ValueError, match="order"):
            take(loader, data, [0, 2])
        with pytest.raises(ValueError, match="unconsumed"):
            loader.finish()
    finally:
        started = time.monotonic()
        loader.cancel()
    assert time.monotonic() - started < 2.5
    assert io.process.poll() is not None and io.region is None
    assert all(f.done() for f in loader.pending)


def test_release_not_on_critical_path(teacher):
    service, runtime, data, ids = teacher
    data["micro_batch_indices"] = [[0]]
    service.delete_gate.clear()
    io = HiddenTransport(runtime.cfg, "cpu")
    try:
        loader = HiddenPrefetch(runtime, data, io)
        assert torch.equal(take(loader, data, [0]).view(-1, 8), service.values[ids[0]][1:3])
        loader.finish()
        assert not service.releases
    finally:
        service.delete_gate.set()
        io.close()
    assert service.releases == [ids[0]]


def test_mixed_teacher_widths_and_masked_rows(teacher):
    service, runtime, data, ids = teacher
    endpoint = runtime.cfg["teachers"]["a"]["endpoints"][0] + "/b"
    runtime.cfg["teachers"]["b"] = dict(endpoints=[endpoint], version="1", model_hash="e" * 64)
    data["micro_batch_indices"] = [[2, 0, 1, 3]]
    data["_opd_cpu_inputs"][3][1].zero_()
    for i in (0, 3):
        key = request_id("b", "1", data["_opd_cpu_inputs"][i][0].tolist(), 4)
        data["opd_targets"][i].update(teacher_id="b", endpoint=endpoint, request_id=key)
        service.values[key] = torch.arange(48, dtype=torch.bfloat16).view(4, 12)
    runtime.cfg["hidden_prefetch_bytes"] = 56
    io = HiddenTransport(runtime.cfg, "cpu")
    try:
        loader = HiddenPrefetch(runtime, data, io)
        order = data["micro_batch_indices"][0]
        packed = loader.consume(
            [data["opd_targets"][i] for i in order],
            [data["_opd_cpu_inputs"][i][1] for i in order],
            {"a": 8, "b": 12},
        )
        loader.finish()
        a, b = packed.split([32, 24])
        assert torch.equal(a.view(4, 8), torch.cat([service.values[ids[i]][1:3] for i in (2, 1)]))
        assert torch.equal(b.view(2, 12), torch.arange(12, 36, dtype=torch.bfloat16).view(2, 12))
        assert io.capacity == 56
    finally:
        io.close()


def test_prefetch_missing_cpu_inputs_counts_fallback(teacher, monkeypatch):
    mpu = pytest.importorskip("megatron.core").mpu
    from slime.opd.prefetch import prefetch_targets

    service, runtime, data, ids = teacher
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    tokens, _ = data.pop("_opd_cpu_inputs")[0]
    with prefetch_targets(None, Namespace(_opd_targets=runtime), data, last=True):
        assert not hasattr(runtime, "prefetch") and not hasattr(runtime, "transport")
        got = runtime.hidden(data["opd_targets"][0], tokens.tolist(), 4)
        assert torch.equal(got, service.values[ids[0]])
    assert get_collector().counters["hidden_prefetch_fallbacks"] == 1


def test_all_masked_and_too_small_window(teacher):
    _, runtime, data, _ = teacher
    runtime.cfg["hidden_prefetch_bytes"] = 16
    io = HiddenTransport(runtime.cfg, "cpu")
    try:
        with pytest.raises(ValueError, match="increase hidden_prefetch_bytes"):
            HiddenPrefetch(runtime, data, io)
        for _, mask in data["_opd_cpu_inputs"]:
            mask.zero_()
        loader = HiddenPrefetch(runtime, data, io)
        for indices in data["micro_batch_indices"]:
            assert not take(loader, data, indices).numel()
        loader.finish()
        assert io.capacity == 0
    finally:
        io.close()


def test_prefetch_resume_with_relocated_teacher_and_two_steps(teacher, tmp_path, monkeypatch):
    mpu = pytest.importorskip("megatron.core").mpu
    from slime.opd.prefetch import prefetch_targets
    from slime.opd.state import load_state, save_state

    service, runtime, data, ids = teacher
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    cfg = runtime.cfg | dict(sampling_fingerprint="same", hidden_prefetch=True)
    heads = {"a": dict(version="1", hash=service.info["head_hash"])}
    save_state(tmp_path, 6, cfg, 14, {"1": 14}, 1, heads)
    state = load_state(tmp_path, 6, cfg)
    args = Namespace(opd_resolved=cfg, hf_checkpoint="test", _opd_teacher_heads=state["teacher_heads"])
    model = Namespace(share_embeddings_and_output_weights=False, output_layer=Namespace(weight=torch.empty(1)))
    data["num_microbatches"] = [2, 1]
    for target in data["opd_targets"]:
        target["endpoint"] = "http://old-endpoint"
    with patch("slime.opd.megatron.model_identity", return_value=runtime.identity):
        with prefetch_targets(args, model, data, last=True):
            loader = model._opd_targets.prefetch
            for indices in data["micro_batch_indices"]:
                expected = torch.cat([service.values[ids[i]][1:3] for i in indices])
                assert torch.equal(take(loader, data, indices).view(-1, 8), expected)
    assert loader.transport.process.poll() is not None and loader.transport.region is None
    assert not hasattr(model._opd_targets, "transport")
    assert model._opd_targets.teacher_hashes["a", "1"] == heads["a"]["hash"]
    model._opd_targets.client.close()
