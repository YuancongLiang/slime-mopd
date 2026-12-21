"""A dense DP group warming a real HTTP shard from a heterogeneous teacher."""

from datetime import timedelta
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NUM_GPUS = 0


def _worker(rank, rendezvous, url):
    from slime.opd import megatron
    from slime.opd.expert_parallel import share_frozen_heads

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        teacher = dict(version="v1", model_hash="teacher", endpoints=[url])
        cfg = dict(teachers={"a": teacher}, timeout_seconds=5, head_cache_bytes=1024)
        megatron.model_identity = lambda _: dict(model_hash="student", hidden_size=4, vocab_size=20)
        runtime = megatron.Targets(NS(opd_resolved=cfg, hf_checkpoint="fixture"))
        weight = torch.zeros(32, 4, dtype=torch.bfloat16)
        target = dict(teacher_id="a", version="v1", endpoint=url)
        runtime.preflight(weight, 0, 1)
        for _ in range(2):
            share_frozen_heads(runtime, [target], weight, 0, dist.group.WORLD, dist.group.WORLD)
            shard = runtime.head(target, weight, 0)
            assert torch.equal(shard[:20], torch.arange(160, dtype=torch.bfloat16).view(20, 8))
            assert not shard[20:].count_nonzero()
        runtime.client.close()
    finally:
        dist.destroy_process_group()


def test_dense_head_shared_once(tmp_path):
    from aiohttp import web

    from slime.agent.aiohttp_threaded import run_app_in_thread
    from slime.opd.teacher_server import TargetStore, build_app

    info = dict(
        protocol=1, teacher_id="a", version="v1", model_hash="teacher", hidden_size=8, vocab_size=20, head_hash="a" * 64
    )
    store = TargetStore(info, 1 << 20, 1, 100, 3600)
    app = build_app(store, torch.arange(160, dtype=torch.bfloat16).view(20, 8), padded_vocab_size=24)
    calls = []

    @web.middleware
    async def count(request, handler):
        if request.path == "/head":
            calls.append(request.method)
        return await handler(request)

    app.middlewares.append(count)
    handle = run_app_in_thread(app, host="127.0.0.1", port=0)
    try:
        mp.spawn(_worker, args=("file://" + str(tmp_path / "gloo"), f"http://127.0.0.1:{handle.port}"), nprocs=2)
        assert calls.count("HEAD") == 2
        assert calls.count("GET") == 1
    finally:
        handle.stop()


def test_preflight_remote_failure(monkeypatch):
    from megatron.core import mpu
    from slime.opd import megatron

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr("slime.utils.distributed_utils.get_gloo_group", lambda: object())
    runtime = NS(head_parallel=None, teacher_widths={}, teacher_hashes={}, preflight=lambda *args: None)
    layer = torch.nn.Linear(4, 32, bias=False)
    model = NS(_opd_targets=runtime, output_layer=layer, share_embeddings_and_output_weights=False)

    def failure(reports, local, group):
        assert local[0] is None
        reports[:] = [local, ("HTTP 400", None)]

    monkeypatch.setattr(dist, "all_gather_object", failure)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        megatron.preflight_heads(NS(padded_vocab_size=32), model)
