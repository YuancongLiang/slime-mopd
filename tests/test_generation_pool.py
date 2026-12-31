import asyncio
import json
from types import SimpleNamespace

import pytest

from slime.rollout.generation_pool import Engine, GenerationPool, Request, validate_pool
from slime.rollout.sglang_progress import read_generation


def config(**changes):
    options = dict(
        rollout_weight_version=7,
        rollout_pool_reserve_tokens=1,
        rollout_repeat_count=3,
        rollout_repeat_period=4,
        rollout_backup_delay_s=None,
        sglang_incremental_streaming_output=False,
    )
    return SimpleNamespace(**{**options, **changes})


def payload():
    return dict(input_ids=[1, 2, 3], sampling_params=dict(max_new_tokens=9), return_logprob=True)


async def stream(frames):
    for tokens, finish in frames:
        meta = dict(
            output_token_logprobs=[[-0.2, i] for i in tokens],
            weight_version="7",
            finish_reason={"type": finish} if finish else None,
        )
        yield "data: " + json.dumps(dict(text="ok", meta_info=meta))


@pytest.mark.parametrize("incremental", [False, True])
def test_repetition_spanning_frames_and_natural_terminal(incremental):
    async def run():
        args = config(sglang_incremental_streaming_output=incremental)
        for terminal in [None, "stop", "length"]:
            req = Request(args)
            frames = [([2, 3, 2], None), ([3, 2, 3] if incremental else [2, 3] * 3, terminal)]
            result = await read_generation(stream(frames), req)
            assert req.tokens == 6
            assert result["meta_info"]["finish_reason"]["type"] == (terminal or "repetition")
        with pytest.raises(RuntimeError, match="terminal"):
            await read_generation(stream([([2], None)]), Request(args))

    asyncio.run(run())


class FakePool(GenerationPool):
    def __init__(self, args):
        super().__init__(
            args,
            [
                Engine("short", 12, 24, 2),
                Engine("mid", 15, 25, 2),
                Engine("mid2", 15, 32, 1),
                Engine("long", 32, 64, 1),
            ],
        )
        self.posts = []
        self.aborts = []
        self.block = asyncio.Event()
        self.mode = "stop"

    async def _send(self, engine, payload, request):
        self.posts.append((engine.url, payload["rid"]))
        if self.mode == "repeat":
            return await read_generation(stream([([2, 3] * 3, None)]), request)
        if self.mode == "disconnect":
            return await read_generation(stream([([1], None)]), request)
        if self.mode == "stale":
            request.observe(6, 1)
        if self.mode == "block" and engine.url == "mid":
            request.observe(7, 2)
            await self.block.wait()
        return await read_generation(stream([([4, 5, 6], "stop")]), request)

    async def _abort(self, engine, rid):
        self.aborts.append((engine.url, rid))


def test_pool_capacity_abort_race_and_cleanup():
    async def run():
        pool = FakePool(config(rollout_backup_delay_s=0.01))
        _, info = await pool.generate(payload())
        assert info["endpoint"] == "mid" and len(pool.posts) == 1
        pool.mode = "block"
        _, info = await pool.generate(payload())
        assert info["endpoint"] == "mid2" and info["backup_won"] and info["discarded_observed_tokens"] == 2
        assert pool.aborts == pool.posts[1:2]
        pool.mode = "repeat"
        result, info = await pool.generate(payload())
        assert info["stop"] == "repetition" and result["meta_info"]["finish_reason"]["type"] == "length"
        assert pool.aborts[-1] == pool.posts[-1]
        for mode, err in [("disconnect", RuntimeError), ("stale", ValueError)]:
            pool.mode = mode
            with pytest.raises(err):
                await pool.generate(payload())
            assert pool.aborts[-1] == pool.posts[-1]
        with pytest.raises(ValueError, match="fits"):
            await pool.generate(dict(payload(), input_ids=[0] * 33))
        assert all(e.active == e.reserved == 0 for e in pool.engines)
        assert pool.metrics["backups"] == 1

    asyncio.run(run())


def test_pool_waiter_and_inflight_cancel():
    async def run():
        pool = FakePool(config())
        pool.engines = [pool.engines[1]]
        pool.mode = "block"
        tasks = [asyncio.create_task(pool.generate(payload())) for _ in range(2)]
        for _ in range(4):
            await asyncio.sleep(0)
        assert pool.waiting == 1 and len(pool.posts) == 1
        for task in reversed(tasks):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert pool.aborts == pool.posts and pool.waiting == pool.engines[0].active == 0

    asyncio.run(run())


def test_declaring_static_task_is_required_for_race():
    args = config(
        rollout_length_pools=True,
        sync_policy_binding=True,
        use_rollout_routing_replay=False,
        use_opd=False,
        rollout_top_p=1,
        use_score_centering=False,
        custom_generate_function_path=None,
        sglang_dp_size=1,
        rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
        allow_static_rollout_race=False,
        rollout_backup_delay_s=0.5,
    )
    with pytest.raises(ValueError, match="allow-static"):
        validate_pool(args)


def test_agent_posts_keep_each_version_and_tool_boundary():
    from slime.utils.http_utils import post, sync_student_requests

    async def run():
        pool = FakePool(config())
        histories = []
        token = sync_student_requests.set(({"http://router/generate"}, histories, pool))
        try:
            for _ in range(2):
                data = await post("http://router/generate", payload())
                assert data["meta_info"]["generation_pool"]["stop"] == "stop"
            assert histories == [["7"], ["7"]]
        finally:
            sync_student_requests.reset(token)

    asyncio.run(run())
