"""CPU fake-policy tests for the fully-async staleness contract."""

import asyncio
import copy
import json
import sys
import threading
import time
from collections import deque
from types import SimpleNamespace as NS

import pytest

try:
    import sglang_router  # noqa: F401
except ImportError:
    sys.modules["sglang_router"] = NS(__version__="0.3.0")

from slime.rollout import fully_async_rollout as fa
from slime.rollout.base_types import iter_samples
from slime.rollout.staleness import GenerationGuard, StalenessBudget
from slime.utils.staleness import generation_versions, group_staleness
from slime.utils.types import Sample

NUM_GPUS = 0


def settings(**kwargs):
    return NS(
        **{
            "rollout_batch_size": 1,
            "n_samples_per_prompt": 1,
            "rollout_max_response_len": 12,
            "rollout_data_transport": "object-store",
            "rollout_sample_filter_path": None,
            "sglang_server_concurrency": 1,
            "rollout_num_engines": 1,
            "max_rollout_staleness": 1,
            "rollout_weight_version": 11,
            "rollout_max_consecutive_failures": 1,
            "rollout_max_resample_groups": 0,
            "reward_key": None,
            **kwargs,
        }
    )


def leaf(index, *versions, status=Sample.Status.COMPLETED):
    return Sample(
        index=index,
        prompt=f"prompt-{index}",
        tokens=[1, 2, 3],
        response="answer",
        response_length=2,
        reward=1.0,
        status=status,
        weight_versions=list(versions),
    )


class Buffer:
    def __init__(self, *groups):
        self.pending = deque(groups)
        self.consumers = {}
        self.returns = []

    def get_samples(self, n):
        return [self.pending.popleft()] if self.pending else []

    def add_samples(self, groups):
        self.returns.extend(copy.deepcopy(groups))
        self.pending.extend(groups)


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(fa, "GenerateState", lambda args: NS(sampling_params={}))


def wait_for(event):
    deadline = time.monotonic() + 5
    while not event():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_max_across_versions_segments_and_siblings():
    group = [[leaf(0, "10", "9", "11"), leaf(1, 8)], leaf(2, "11")]
    assert group_staleness(group, 11) == 3
    assert not StalenessBudget(settings(max_rollout_staleness=3), 0).stale(group)
    assert StalenessBudget(settings(max_rollout_staleness=2), 0).stale(group)
    assert group_staleness([Sample(), leaf(2, "10")], 11, partial=True) == 1
    assert group_staleness([Sample()], 11, partial=True) is None
    assert group_staleness([leaf(0, 0)], 0) == 0
    assert not StalenessBudget(settings(max_rollout_staleness=0), 0).stale([leaf(2, "11")])


@pytest.mark.parametrize("bad", [[], None, "11", [None], ["10", "x"], [-1], ["²"], [True], [12]])
def test_one_incomparable_leaf_fails_even_when_another_is_stale(bad):
    sample = leaf(0)
    sample.weight_versions = bad
    with pytest.raises(ValueError, match="weight"):
        group_staleness([[leaf(1, 1), sample]], 11)


@pytest.mark.parametrize("bad", [None, -1, 1.0, False, "v2"])
def test_unknown_publication_is_fatal(bad):
    with pytest.raises(ValueError, match="serving"):
        StalenessBudget(settings(rollout_weight_version=bad), 0)


def test_in_place_generation_uses_complete_version_spans():
    meta = {
        "weight_version": "11",
        "finish_reason": {"type": "stop"},
        "weight_versions": [{"start": 0, "end": 1, "version": "8"}, {"start": 1, "end": 2, "version": "11"}],
    }
    for cap, versions in [(None, ["11"]), (1, ["8", "11"])]:
        s = Sample()
        args = settings(max_rollout_staleness=cap)
        s.append_response_tokens(args, tokens=[2, 3], log_probs=[-1.0, -0.1], meta_info=meta)
        assert s.weight_versions == versions
        s.append_response_tokens(args, tokens=[4], trainable=False)
        if cap is not None:
            with pytest.raises(ValueError, match="version"):
                s.append_response_tokens(args, tokens=[5], log_probs=[-1.0], meta_info={})
    for spans in [[], None, [{"start": 1, "end": 2, "version": "11"}], meta["weight_versions"][:1]]:
        with pytest.raises(ValueError, match="version"):
            generation_versions({**meta, "weight_versions": spans}, 2)


def test_stale_filter_order_and_independent_budget(worker, monkeypatch):
    args = settings(
        dynamic_sampling_filter_path="test", stale_rollout_action="drop", max_rollout_staleness=3, rollout_batch_size=2
    )
    source = Buffer()
    queue = source.consumers["fully_async"] = fa.AsyncRolloutWorker(args, source)
    seen = []
    monkeypatch.setattr(fa, "load_function", lambda path: lambda args, samples: not seen.append(samples))
    for i in range(5):
        queue.output_queue.put((i, [[leaf(i, 11), leaf(i, 7)]]))
    accepted = [[[leaf(5, "11"), leaf(5, 9, 11)]], [[leaf(6, 10), leaf(6, 8)]]]
    for i, group in enumerate(accepted):
        queue.output_queue.put((5 + i, group))
    result = asyncio.run(fa._generate_rollout_async(args, 99, source))
    assert result.samples == seen == accepted and not source.returns
    assert result.metrics["rollout/dynamic_filter/dropped_groups"] == 0
    assert result.metrics["rollout/staleness/rejected_groups"] == 5
    assert result.metrics["rollout/staleness/rejected_ratio"] == 5 / 7
    assert result.metrics["rollout/staleness/discarded_tokens"] == 20
    for key in ["0", "1", "2", "3_plus"]:
        assert result.metrics[f"rollout/staleness/accepted_age_{key}"] == 1


def test_stale_budget_exhausted_and_prompt_reset(worker):
    args = settings(max_stale_rollout_groups=1)
    source = Buffer()
    queue = source.consumers["fully_async"] = fa.AsyncRolloutWorker(args, source)
    for i in range(2):
        queue.output_queue.put((i, [leaf(i, 9)]))
    with pytest.raises(RuntimeError, match="stale group budget exhausted.*rejected=2.*--max-stale-rollout-groups=1"):
        asyncio.run(fa._generate_rollout_async(args, 0, source))
    assert queue.paused
    assert all(
        s.status == Sample.Status.PENDING and not s.tokens and not s.weight_versions
        for s in iter_samples(source.returns)
    )


@pytest.mark.parametrize("early", [True, False])
def test_publish_while_generating_regenerates_original_group(worker, monkeypatch, early):
    from slime.ray.rollout import RolloutManager

    args = settings(stale_rollout_early_abort=early, n_samples_per_prompt=2)
    del args.rollout_weight_version
    source = Buffer([Sample(index=i, prompt="original", metadata={"tool": "a"}) for i in range(2)])
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args, manager.data_source = args, source
    engine = NS(version=11)
    manager.get_weight_version = lambda: str(engine.version)
    manager.weights_published()
    calls, started, release, cancelled = [], threading.Event(), threading.Event(), threading.Event()

    async def generate(args, group, **kwargs):
        calls.append(copy.deepcopy(group))
        for sample in group:
            sample.metadata["tool"] = "modified"
            sample.prompt = "mutated"
            sample.tokens = [1, 2, 3]
            sample.weight_versions = [str(engine.version)]
            sample.response_length = 2
        if len(calls) == 1:
            started.set()
            try:
                while not release.is_set():
                    await asyncio.sleep(0.005)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        for s in group:
            s.status = Sample.Status.COMPLETED
        return [[s] for s in group]

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    pool = fa._get_worker(args, source)
    try:
        assert started.wait(3)
        manager.pause_rollout_admission()
        engine.version += 1
        manager.weights_published()
        assert not cancelled.is_set()  # Age exactly K.
        engine.version += 1
        manager.weights_published()
        if early:
            assert cancelled.wait(3)
        else:
            assert not cancelled.is_set()
            release.set()
        wait_for(pool.queue_size)
        result = asyncio.run(asyncio.wait_for(fa._generate_rollout_async(args, 0, source), 5))
        assert len(calls) == 2 and calls[1] == calls[0]
        assert [s.weight_versions for s in iter_samples(result.samples)] == [["13"], ["13"]]
        assert result.metrics["rollout/staleness/rejected_groups"] == 1
        assert result.metrics["rollout/staleness/early_abort_groups"] == int(early)
        assert result.metrics["rollout/staleness/discarded_tokens"] == 4
        assert result.metrics["rollout/staleness/estimated_saved_tokens"] == (20 if early else 0)
        assert result.metrics["rollout/dynamic_filter/dropped_groups"] == 0
        with pytest.raises(ValueError, match="did not advance"):
            manager.weights_published()
    finally:
        release.set()
        pool.close()


def test_stale_partial_never_continues_even_when_abort_is_disabled(worker, monkeypatch):
    args = settings(stale_rollout_early_abort=False)
    source = Buffer([leaf(2, "8", "10", status=Sample.Status.ABORTED)])

    async def generate(args, group, **kwargs):
        assert group[0].prompt == "prompt-2" and not group[0].tokens
        assert not group[0].response_length and group[0].reward is None
        return [leaf(2, 11)]

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    try:
        result = asyncio.run(asyncio.wait_for(fa._generate_rollout_async(args, 5, source), 5))
        assert result.samples[0][0].weight_versions == [11]
        assert result.metrics["rollout/staleness/rejected_groups"] == 1
        assert result.metrics["rollout/staleness/early_abort_groups"] == 0
    finally:
        source.consumers["fully_async"].close()


def test_queue_snapshot_version_floor(worker):
    args = settings()
    pool = fa.AsyncRolloutWorker(args, Buffer())
    pool.admission_paused = True
    pool.output_queue.put((1, [leaf(0, 11)]))
    state = pool.state_dict()
    for version in [11, 12]:
        fa.AsyncRolloutWorker(settings(rollout_weight_version=version), Buffer()).load_state_dict(state)
    with pytest.raises(ValueError, match="regressed"):
        fa.AsyncRolloutWorker(settings(rollout_weight_version=10), Buffer()).load_state_dict(state)
    with pytest.raises(ValueError, match="saved weight version"):
        pool.load_state_dict({"ready": []})


@pytest.mark.parametrize("incremental", [False, True])
def test_stream_progress_and_targeted_abort(monkeypatch, incremental):
    import httpx

    from slime.agent.adapters import common
    from slime.utils import http_utils

    args = settings(max_rollout_staleness=0, sglang_incremental_streaming_output=incremental)
    source = Buffer()
    guard = GenerationGuard(args, source)
    aborted = []
    seen = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"text":"a","meta_info":{"weight_version":"11","output_token_logprobs":[[-1,1]]}}\n\n'
            seen.set()
            await asyncio.Event().wait()

    async def abort(url, rid, logger):
        aborted.append((url, rid))

    def handle(request):
        payload = json.loads(request.content)
        assert payload["stream"] and payload["sampling_params"]["stream_interval"] > 1
        return httpx.Response(200, stream=Stream())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            monkeypatch.setattr(http_utils, "_http_client", client)
            monkeypatch.setattr(common, "_abort_sglang_request", abort)
            task = asyncio.create_task(
                guard.generate(
                    [Sample(index=1)],
                    lambda: http_utils.post(
                        "http://server/generate", {"rid": "target", "sampling_params": {}, "return_logprob": True}
                    ),
                )
            )
            await asyncio.wait_for(seen.wait(), 2)
            await guard.publish(12)
            return await asyncio.wait_for(task, 2)

    event = asyncio.run(run())
    assert aborted == [("http://server", "target")]
    assert event == {"discarded_tokens": 1, "early_abort_groups": 1, "estimated_saved_tokens": 11}
    assert len(source.returns) == 1


def test_version_options(monkeypatch):
    import argparse
    from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args

    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    args = parser.parse_args(["--rollout-batch-size", "1"])
    assert args.max_rollout_staleness is args.max_stale_rollout_groups is None
    assert args.stale_rollout_early_abort and args.stale_rollout_action == "requeue"
    args = parser.parse_args(
        [
            "--rollout-batch-size",
            "1",
            "--max-rollout-staleness",
            "0",
            "--no-stale-rollout-early-abort",
            "--stale-rollout-action",
            "drop",
        ]
    )
    assert not args.stale_rollout_early_abort and args.max_rollout_staleness == 0
    for options in [{"max_rollout_staleness": -1}, {"max_stale_rollout_groups": -1}]:
        args = make_slime_validate_args(
            rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async", **options
        )
        with pytest.raises(ValueError, match="nonnegative"):
            module.slime_validate_args(args)
    with pytest.raises(ValueError, match="fully-async"):
        module.slime_validate_args(make_slime_validate_args(max_rollout_staleness=1))


def test_unknown_serving_and_unpublished_update(worker):
    from slime.ray.rollout import RolloutManager

    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args, manager.data_source = settings(load_debug_rollout_data=None), Buffer()
    manager.get_weight_version = lambda: None
    with pytest.raises(ValueError, match="Unknown"):
        manager.weights_published()
    manager.weight_version = 11
    manager.get_weight_version = lambda: 12
    with pytest.raises(ValueError, match="differs from learner"):
        manager._get_rollout_data(0)
    assert not manager.data_source.consumers


@pytest.mark.parametrize("incremental", [False, True])
def test_sparse_frames_reconstruct_terminal_sglang_output(incremental):
    from slime.rollout.sglang_progress import read_generation

    pairs = [[-0.1, 1], [-0.2, 2]]
    updates = []
    progress = NS(
        guard=NS(args=settings(sglang_incremental_streaming_output=incremental)),
        observe=lambda version, n: updates.append((version, n)),
    )

    async def frames():
        for offset in [0, 1]:
            start = offset if incremental else 0
            frame = {
                "output_ids": [1, 2][start : offset + 1],
                "text": "ab"[start : offset + 1],
                "meta_info": {
                    "output_token_logprobs": pairs[start : offset + 1],
                    "completion_tokens": offset + 1,
                    "weight_version": str(10 + offset),
                    "finish_reason": {"type": "stop"} if offset else None,
                },
            }
            if offset:
                frame["meta_info"]["routed_experts"] = "terminal"
                frame["meta_info"]["weight_versions"] = [
                    {"version": "10", "start": 0, "end": 1},
                    {"version": "11", "start": 1, "end": 2},
                ]
            yield ("data: " + json.dumps(frame) + "\n").encode()

    output = asyncio.run(read_generation(frames(), progress))
    assert output["text"] == "ab" and output["output_ids"] == [1, 2]
    assert output["meta_info"]["output_token_logprobs"] == pairs
    assert output["meta_info"]["routed_experts"] == "terminal"
    assert generation_versions(output["meta_info"], 2) == ["10", "11"]
    assert updates == [("10", 1), ("11", 1)]


def test_distributed_actor_cancels_only_the_stale_slot(monkeypatch):
    pytest.importorskip("straw")
    from slime.rollout import sglang_rollout
    from slime.rollout.fully_async_distributed import _GenerationActor
    from slime.utils.async_utils import get_async_loop

    args = settings(max_rollout_staleness=0)
    actor = _GenerationActor.__new__(_GenerationActor)
    actor.args = args
    actor.running = True
    actor.state = NS(sampling_params={})
    actor.data_source = Buffer()
    actor.data_source.materialize_samples = lambda group: group
    actor.guard = GenerationGuard(args, actor.data_source)
    started = threading.Event()
    release = threading.Event()
    cancelled = []

    async def generate(args, group, params):
        sample = group[0]
        if sample.index == 0:
            sample.response_length = 2
            sample.weight_versions = ["11"]
            started.set()
        try:
            while not release.is_set():
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            cancelled.append(sample.index)
            raise
        return [leaf(sample.index, args.rollout_weight_version)]

    monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", generate)
    loop = get_async_loop().loop
    futures = [asyncio.run_coroutine_threadsafe(actor._generate_group(0, [Sample(index=i)]), loop) for i in (0, 1)]
    try:
        assert started.wait(2)
        asyncio.run(actor.publish_weight_version(12))
        group, event = futures[0].result(timeout=2)
        assert group is None and event["early_abort_groups"] == 1
        assert cancelled == [0] and not futures[1].done()
        assert len(actor.data_source.returns) == 1
    finally:
        release.set()
    group, verdict = futures[1].result(timeout=2)
    assert group[0].weight_versions == [12] and verdict is None


def test_stale_interruption_never_consumes_failure_budget():
    args = settings(stale_rollout_early_abort=False, max_rollout_staleness=0)
    source = Buffer()
    guard = GenerationGuard(args, source)

    async def interrupted():
        await guard.publish(12)
        return [leaf(0, 11, status=Sample.Status.ABORTED)]

    event = asyncio.run(guard.generate([Sample(index=0)], interrupted))
    assert event["discarded_tokens"] == 2 and not event["early_abort_groups"]
    assert not source.returns[0][0].tokens


def test_batch_hook_recounts_accepted_samples_and_cannot_inject_stale(monkeypatch):
    from slime.rollout.base_types import finalize_rollout_groups
    from slime.utils import misc

    args = settings(rollout_sample_filter_path="batch_hook")
    metrics = {"rollout/staleness/accepted_age_1": 1}
    monkeypatch.setattr(misc, "load_function", lambda path: lambda args, groups: groups.pop())
    finalize_rollout_groups(args, 0, [[leaf(0, 11)], [leaf(1, 10)]], metrics)
    assert metrics["rollout/staleness/accepted_age_1"] == 0 and metrics["rollout/staleness/accepted_age_0"] == 1
    monkeypatch.setattr(misc, "load_function", lambda path: lambda args, groups: groups.append([leaf(2, 9)]))
    with pytest.raises(ValueError, match="stale sample"):
        finalize_rollout_groups(args, 0, [[leaf(0, 11)]], metrics)


def test_large_agent_replay_frame_spans_http_chunks():
    from slime.rollout.sglang_progress import read_generation

    replay = "a" * 250000
    data = {
        "text": "回答",
        "meta_info": {
            "finish_reason": {"type": "stop"},
            "weight_version": "11",
            "output_token_logprobs": [[-0.3, 1]],
            "routed_experts": replay,
        },
    }
    encoded = ("data: " + json.dumps(data, ensure_ascii=False) + "\n\ndata: [DONE]\n").encode()

    async def chunks():
        for i in range(0, len(encoded), 4093):
            yield encoded[i : i + 4093]

    progress = NS(guard=NS(args=settings()), observe=lambda *args: None)
    assert asyncio.run(read_generation(NS(iter_any=chunks), progress)) == data


@pytest.mark.parametrize("limit", [0, 1])
def test_agent_session_spans_publications_and_cancels_by_request(limit):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from slime.agent.adapters.common import call_sglang_generate
    from slime.agent.adapters.openai import OpenAIAdapter

    args = settings(max_rollout_staleness=limit, partial_rollout=True)
    buffer = Buffer()
    guard = GenerationGuard(args, buffer)
    requests, aborted = [], []

    async def generate(request):
        payload = await request.json()
        assert payload["stream"]
        requests.append(payload["rid"])
        if len(requests) == 2:
            await guard.publish(12)
        if limit == 0 and len(requests) == 2:
            await asyncio.wait_for(cancelled.wait(), 3)
        meta = {
            "weight_version": str(guard.version),
            "completion_tokens": 1,
            "finish_reason": {"type": "abort" if len(requests) == 1 else "stop"},
            "output_token_logprobs": [[-0.2, 7]],
        }
        return web.Response(text="data: " + json.dumps({"meta_info": meta, "text": "a"}) + "\n\ndata: [DONE]\n")

    async def abort(request):
        aborted.append((await request.json())["rid"])
        cancelled.set()
        return web.json_response({})

    async def run():
        app = web.Application()
        app.router.add_post("/generate", generate)
        app.router.add_post("/abort_request", abort)
        async with TestServer(app) as server:
            adapter = OpenAIAdapter(tokenizer=None, sglang_url=str(server.make_url("")).rstrip("/"), rollout_args=args)

            async def turn():
                adapter.open_session("agent")
                record = await call_sglang_generate([1], adapter.store["agent"], {}, adapter=adapter)
                return [leaf(0, *record.weight_versions)]

            return await asyncio.wait_for(guard.generate([Sample(index=0)], turn), 5)

    cancelled = asyncio.Event()
    result = asyncio.run(run())
    assert len(requests) == 2
    if limit == 0:
        assert aborted == [requests[1]]
        assert result["early_abort_groups"] == 1 and result["discarded_tokens"] == 1
        assert len(buffer.returns) == 1
    else:
        assert result[0].weight_versions == ["11", "12"]
        assert not aborted and not buffer.returns


def test_inflight_does_not_hide_malformed_sibling_behind_stale_version():
    from slime.utils.staleness import oldest_group_version

    waiting = Sample(index=1)
    assert oldest_group_version([waiting], partial=True) is None
    waiting.response_length = 1
    with pytest.raises(ValueError, match="weight_versions"):
        oldest_group_version([leaf(0, 1), waiting], partial=True)


def test_custom_generator_cannot_hide_stale_spans_in_a_merged_trajectory():
    from slime.rollout.sglang_progress import restore_generation_versions

    histories = [["7", "10"], ["11"]]
    for prefix, observed in [([], ["11"]), (["8"], ["8", "10", "11"])]:
        sample = leaf(0, *observed)
        restore_generation_versions(sample, histories)
        assert sample.weight_versions == [*prefix, "7", "10", "11"]
        assert group_staleness(sample, 11) == 4
        assert StalenessBudget(settings(), 0).stale([sample])
    segments = [leaf(0, "10"), leaf(1, "11")]
    restore_generation_versions(segments, histories)
    assert [s.weight_versions for s in segments] == histories
    with pytest.raises(ValueError, match="lost observed"):
        restore_generation_versions([*segments[1:], leaf(2, "11"), leaf(3, "11")], histories)
