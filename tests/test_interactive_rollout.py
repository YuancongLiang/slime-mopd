"""CPU regression tests for group admission and episode-level evaluation."""

import asyncio
import copy
from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

import slime.observability.rollout_metrics as metrics
import slime.rollout.sglang_rollout as rollout
from slime.data.batch_builder import BatchBuilder
from slime.rollout import rm_hub, sample_hooks
from slime.rollout.filter_hub.base_types import DynamicFilterOutput, call_dynamic_filter
from slime.utils.types import Sample

NUM_GPUS = 0


def settings(**options):
    args = Namespace(
        rollout_batch_size=1,
        over_sampling_batch_size=1,
        n_samples_per_prompt=2,
        rollout_data_transport="object-store",
        dynamic_sampling_filter_path=None,
        rollout_all_samples_process_path=None,
        rollout_sample_filter_path=None,
        partial_rollout=False,
        group_rm=False,
        rollout_sample_hook_path=[],
        custom_generate_function_path="controlled.generate",
        custom_rm_path=None,
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        reward_key=None,
        eval_reward_key=None,
        rollout_top_p=1.0,
        rewards_normalization=True,
        grpo_std_normalization=True,
        advantage_estimator="grpo",
        sglang_enable_deterministic_inference=True,
        rollout_seed=17,
        multimodal_keys=None,
        hf_checkpoint="controlled",
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        n_samples_per_eval_prompt=8,
        custom_eval_rollout_log_function_path=None,
        log_passrate=True,
        log_reward_category=None,
        wandb_always_use_train_step=False,
    )
    vars(args).update(options)
    return args


def leaf(index, reward, **kw):
    return Sample(
        index=index,
        group_index=index // 2,
        reward=reward,
        tokens=[1, 3, 4],
        response_length=2,
        response="ok",
        status=Sample.Status.COMPLETED,
        **kw,
    )


@pytest.fixture
def state(monkeypatch):
    state = object.__new__(rollout.GenerateState)
    state.reset()
    state.dp_rank_context = lambda: nullcontext(0)
    state.semaphore = asyncio.Semaphore(32)
    state.generation_pacer = NS(wait=lambda: asyncio.sleep(0))
    state.group_sampling_seeds = [17, 18]
    state.sampling_params = {"temperature": 0.75, "max_new_tokens": 20, "top_p": 1.0}
    monkeypatch.setattr(rollout, "GenerateState", lambda _: state)
    return state


def test_existing_rewards_do_not_skip_teacher_or_call_empty_rm(state, monkeypatch):
    args = settings(rollout_sample_hook_path=["teacher"])
    segments = [leaf(0, 0.75), leaf(0, 0.75)]
    segments[1].tokens = [1, 3, 4, 5, 6]
    targets = []

    async def teacher(args, sample):
        targets.append(sample.tokens)
        sample.teacher_log_probs = [-0.3, -0.4]

    monkeypatch.setattr(sample_hooks, "load_function", lambda _: teacher)
    monkeypatch.setattr(rollout, "load_function", lambda _: AsyncMock(return_value=segments))
    monkeypatch.setattr(rollout, "batched_async_rm", AsyncMock(side_effect=AssertionError("empty RM")))
    result = asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
    assert targets == [s.tokens for s in segments]
    assert [s.reward for s in result] == [0.75, 0.75]
    rollout.batched_async_rm.assert_not_called()


def test_missing_only_and_atomic_reward_count_check(state, monkeypatch):
    segments = [leaf(0, 0), leaf(1, None), leaf(2, 1)]
    args = settings(custom_rm_path="controlled.reward")
    monkeypatch.setattr(rollout, "load_function", lambda _: AsyncMock(return_value=segments))
    rm = AsyncMock(return_value=[0.25])
    monkeypatch.setattr(rm_hub, "load_function", lambda _: rm)
    assert asyncio.run(rm_hub.batched_async_rm(args, [])) == []
    rm.assert_not_called()
    result = asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
    rm.assert_awaited_once_with(args, [segments[1]])
    assert [s.reward for s in result] == [0, 0.25, 1]
    for wrong in [[], [1, 2], None]:
        segments[1].reward = None
        rm.return_value = wrong
        with pytest.raises(ValueError, match="one reward per sample"):
            asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
        assert segments[1].reward is None


@pytest.mark.parametrize("issue", ["removed", "aborted", "failed", "nan", "inf", "model_timeout"])
def test_invalid_group_cannot_reach_normalization(issue):
    args = settings()
    good, bad = leaf(0, 1.0), leaf(1, 0.0)
    bad.metadata["rollout_record"] = "failure/record.json"
    if issue == "removed":
        bad.remove_sample = True
    elif issue in {"aborted", "failed"}:
        bad.status = Sample.Status(issue)
    elif issue == "model_timeout":
        bad.metadata["rollout_error"] = issue
    else:
        bad.reward = float(issue)
    fn = Mock(return_value=DynamicFilterOutput(False, keep_when_insufficient=True))
    verdict = call_dynamic_filter(fn, args, [[good], [leaf(1, 0), bad]])
    assert not verdict.keep and not verdict.keep_when_insufficient and verdict.raw_reward_stats is None
    fn.assert_not_called()
    builder = BatchBuilder(args)
    builder.custom_reward_post_process_func = Mock(side_effect=AssertionError("normalized an invalid group"))
    with pytest.raises(ValueError, match="invalid_rollout_before_normalization.*failure/record.json"):
        builder.convert([good, bad])
    zero = leaf(1, 0.0)
    zero.status = Sample.Status.TRUNCATED
    assert BatchBuilder(args).convert([good, zero])["rewards"] == pytest.approx([0.707107, -0.707107], abs=2e-6)


def source():
    counts = []

    def get(count):
        start = sum(counts)
        counts.append(count)
        return [[Sample(group_index=i, index=2 * i + j) for j in range(2)] for i in range(start, start + count)]

    return get, counts


def install_generator(monkeypatch, failures):
    async def generate(args, sample, params, evaluation=False):
        s = leaf(sample.index, float(sample.index % 2 == 0))
        if sample.index % 2 and (reason := failures(sample.group_index)):
            s.status = Sample.Status.ABORTED
            s.metadata = {"rollout_error": reason, "rollout_record": f"run/{sample.index}/record.json"}
            s.remove_sample = True
        return s

    monkeypatch.setattr(rollout, "load_function", lambda _: generate)


def test_timeout_drops_whole_group_and_replaces_with_valid_zero(state, monkeypatch):
    install_generator(monkeypatch, lambda i: "model_timeout" if i == 0 else None)
    get, counts = source()
    output, _ = asyncio.run(rollout.generate_rollout_async(settings(), 5, get))
    assert counts == [1, 1]
    assert [(s.index, s.reward) for s in output.samples[0]] == [(2, 1), (3, 0)]
    assert output.metrics["rollout/dynamic_filter/drop_model_timeout"] == 1


def test_service_offline_bounded_and_next_batch_clean(state, monkeypatch):
    install_generator(monkeypatch, lambda i: ["model_timeout", "judge_error"][i % 2])
    get, counts = source()
    args = settings(rollout_max_consecutive_failures=3, rollout_max_resample_groups=20)
    with pytest.raises(RuntimeError, match="consecutive failures") as error:
        asyncio.run(asyncio.wait_for(rollout.generate_rollout_async(args, 7, get), timeout=3))
    assert counts == [1, 1, 1]
    assert "'model_timeout': 2" in str(error.value) and "'judge_error': 1" in str(error.value)
    assert "run/5/record.json" in str(error.value)
    assert not state.pendings and not state.aborted and not state.remaining_batch_size
    install_generator(monkeypatch, lambda i: None)
    assert len(asyncio.run(rollout.generate_rollout_async(args, 8, get))[0].samples) == 1


def test_total_budget_caps_draws_despite_intermittent_success(state, monkeypatch):
    install_generator(monkeypatch, lambda i: "model_timeout" if i % 2 == 0 else None)
    get, counts = source()
    args = settings(
        rollout_batch_size=4,
        over_sampling_batch_size=4,
        rollout_max_resample_groups=2,
        rollout_max_consecutive_failures=10,
    )
    with pytest.raises(RuntimeError, match="total resampling"):
        asyncio.run(asyncio.wait_for(rollout.generate_rollout_async(args, 9, get), timeout=3))
    assert counts == [4, 2]


def test_no_progress_or_bad_limits(state):
    with pytest.raises(RuntimeError, match="empty data source"):
        asyncio.run(rollout.generate_rollout_async(settings(), 0, lambda count: []))
    with pytest.raises(ValueError, match="positive"):
        asyncio.run(rollout.generate_rollout_async(settings(rollout_max_consecutive_failures=0), 0, source()[0]))


def eval_dataset(monkeypatch, samples):
    cfg = NS(
        name="episodes",
        cache_key=("controlled",),
        multimodal_keys=None,
        apply_chat_template=None,
        apply_chat_template_kwargs=None,
        temperature=0.75,
        top_p=1.0,
        top_k=-1,
        max_response_len=20,
        stop=None,
        stop_token_ids=None,
        skip_special_tokens=None,
        no_stop_trim=True,
        repetition_penalty=1.15,
        min_new_tokens=None,
        n_samples_per_eval_prompt=2,
        inject_metadata=lambda md: md,
        custom_rm_path=None,
    )
    monkeypatch.setitem(
        rollout.EVAL_PROMPT_DATASET, cfg.cache_key + ("controlled", False, None, None), NS(samples=samples)
    )
    return cfg


@pytest.mark.parametrize("collapsed", [False, True])
def test_eval_uses_attempts_and_dataset_k(monkeypatch, collapsed):
    async def generate(args, sample, sampling_params, evaluation):
        assert evaluation and sampling_params["sampling_seed"] == 17 + sample.index % 2
        # All children deliberately reuse IDs and finish out of order.
        success = sample.index % 2 == 0
        if success:
            await asyncio.sleep(0.01)
        n = 8 if success else 4
        s = leaf(77, {"outcome": int(success)}, rollout_id=77)
        if collapsed:
            s.metadata.update(episode_segments=n, episode_output_tokens=2 * n)
            return s
        return [copy.deepcopy(s) for _ in range(n)]

    args = settings(reward_key="outcome")
    monkeypatch.setattr(rollout, "generate_and_rm", generate)
    monkeypatch.setattr(metrics.logging_utils, "log", lambda *a, **kw: None)
    cfg = eval_dataset(monkeypatch, [Sample()])
    data = asyncio.run(rollout.eval_rollout_single_dataset(args, 0, cfg))
    assert data["episodes"]["rewards"] == [1, 0]
    assert [s.index for s in data["episodes"]["samples"]] == [0, 1]
    report = metrics.log_eval_rollout_data(0, args, data)
    assert report["eval/episodes"] == report["eval/episodes-pass@1"] == 0.5
    assert report["eval/episodes-pass@2"] == 1
    assert report["eval/episodes/response_len/mean"] == 12


@pytest.mark.parametrize("result", [[], [leaf(0, 1), leaf(0, 0)], [leaf(0, float("nan"))]])
def test_invalid_eval_is_not_a_business_zero(monkeypatch, result):
    monkeypatch.setattr(rollout, "generate_and_rm", AsyncMock(return_value=result))
    with pytest.raises(ValueError, match="evaluation attempt"):
        asyncio.run(rollout.eval_rollout_single_dataset(settings(), 0, eval_dataset(monkeypatch, [Sample()])))


@pytest.mark.parametrize("disk", [False, True])
def test_weights_publish_after_sync_and_on_recovery(disk, tmp_path, monkeypatch):
    import ray

    from slime.ray.actor_group import RayTrainGroup
    from slime.ray.rollout import RolloutManager

    args = settings(
        update_weight_mode="full", update_weight_transport="disk" if disk else "nccl", update_weight_disk_dir=tmp_path
    )
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = args
    retained = NS(args=copy.copy(args))
    manager.data_source = NS(consumers={"fully_async": retained})
    actor = RayTrainGroup(args, 1, 1, None)
    calls = []
    actor._actor_handlers = [NS(update_weights=NS(remote=lambda: calls.append("publish")))]
    actor._reload_rollout_weights_from_disk = lambda *a: calls.append("reload")

    def notify():
        calls.append("ready")
        manager.weights_published()

    monkeypatch.setattr(ray, "get", lambda refs: refs)
    actor._rollout_manager = NS(weights_published=NS(remote=notify))
    actor.update_weights()
    first = args.rollout_environment_run_version
    actor.update_weights()
    second = args.rollout_environment_run_version
    # Restoring the same step must still start a different cache namespace.
    actor._disk_weight_version = 0
    actor.update_weights()
    assert len({first, second, args.rollout_environment_run_version}) == 3
    assert retained.args.rollout_environment_run_version == args.rollout_environment_run_version
    assert calls == (["publish", "reload", "ready"] if disk else ["publish", "ready"]) * 3
    previous = args.rollout_environment_run_version
    actor._actor_handlers[0].update_weights.remote = Mock(side_effect=RuntimeError("sync failed"))
    with pytest.raises(RuntimeError, match="sync failed"):
        actor.update_weights()
    assert args.rollout_environment_run_version == previous


def test_memory_before_group_and_eval_with_independent_seeds(monkeypatch, state):
    preparation = pytest.importorskip("rollout_environment.agentic_slime")
    args = settings(rollout_environment_run_version="v1")
    events = []
    metadata = {
        "rollout_task": {
            "adapter": "bfcl_v4_agentic",
            "row": {"rollout_mode": "interactive", "verifier": '{"params":{"category":"memory_kv"}}'},
        }
    }

    async def prepare(args, samples, params, *, evaluation):
        assert len(samples) == 2 and "sampling_seed" not in params
        events.append(("prepare", evaluation, args.rollout_environment_run_version))
        for item in samples:
            item.metadata["agentic_model_identity"] = {"run_version": args.rollout_environment_run_version}
            item.metadata["agentic_baseline_path"] = "shared"
            item.metadata["params"] = params.copy()

    async def query(args, sample, sampling_params, evaluation):
        events.append(("query", evaluation, args.rollout_environment_run_version))
        assert sample.metadata["agentic_baseline_path"] == "shared"
        assert sampling_params == {**sample.metadata["params"], "sampling_seed": 17 + sample.index}
        if evaluation:
            assert sampling_params["repetition_penalty"] == 1.15
        return leaf(sample.index, 0)

    monkeypatch.setattr(preparation, "prepare_agentic_samples", prepare)
    monkeypatch.setattr(rollout, "generate_and_rm", query)
    prompt = Sample(metadata=metadata)
    train = [Sample(index=i, metadata=copy.deepcopy(metadata)) for i in range(2)]
    asyncio.run(rollout.generate_rollout_async(args, 0, lambda n: [train]))
    args.rollout_environment_run_version = "v2"
    asyncio.run(rollout.eval_rollout_single_dataset(args, 1, eval_dataset(monkeypatch, [prompt])))
    assert events == [
        ("prepare", False, "v1"),
        ("query", False, "v1"),
        ("query", False, "v1"),
        ("prepare", True, "v2"),
        ("query", True, "v2"),
        ("query", True, "v2"),
    ]
    assert "agentic_baseline_path" not in prompt.metadata
    monkeypatch.setattr(preparation, "prepare_agentic_samples", AsyncMock())
    with pytest.raises(ValueError, match="different weight version"):
        asyncio.run(rollout.generate_rollout_async(args, 1, lambda n: [train]))
    assert len(events) == 6


def test_pending_sibling_cancelled_at_limit(state, monkeypatch):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def generate(args, sample, params, evaluation=False):
        if sample.group_index:
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()
        await started.wait()
        return leaf(sample.index, 0, remove_sample=True)

    monkeypatch.setattr(rollout, "load_function", lambda _: generate)
    args = settings(over_sampling_batch_size=2, rollout_max_consecutive_failures=1)
    with pytest.raises(RuntimeError, match="consecutive failures"):
        asyncio.run(asyncio.wait_for(rollout.generate_rollout_async(args, 0, source()[0]), 3))
    assert cancelled.is_set() and not state.pendings and state.active_server_generations == 0


def test_interactive_full_vocab_update(monkeypatch, state):
    """Use a loopback teacher and run the real token-aligned reverse KL on CPU or CUDA."""
    import os

    import torch
    from aiohttp import web

    supervision = pytest.importorskip("rollout_environment.supervision")
    from slime.opd.linear_kl import fused_linear_reverse_kl

    device = os.getenv("SLIME_INTERACTIVE_TEST_DEVICE", "cpu")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.01)
        print("GPU", torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(19)
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    frozen = torch.randn(128, 16, device=device) / 4
    teacher_head = torch.randn_like(frozen) / 4
    student = torch.nn.Embedding(128, 16, device=device)
    head = torch.nn.Parameter(torch.randn_like(frozen) / 4)
    hidden = {}
    submissions = []
    segments = [leaf(0, 0.75), leaf(0, 0.75)]
    segments[1].tokens = [1, 3, 4, 2, 7, 8]
    for segment in segments:
        segment.rollout_id = 0
        segment.weight_versions = ["17"]
        segment.metadata = {"domain": "tools"}
    args = settings(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        rollout_sample_hook_path=[supervision.HOOK],
        custom_rm_path="slime.opd.rollout.reward_func",
        rewards_normalization=False,
    )
    monkeypatch.setattr(rollout, "load_function", lambda _: AsyncMock(return_value=segments))
    monkeypatch.setattr(rollout, "batched_async_rm", AsyncMock(side_effect=AssertionError("duplicate RM")))

    async def submit(request):
        payload = await request.json()
        assert payload["rows"] == [[0, 2]]
        submissions.append(payload["request_id"])
        ids = torch.tensor(payload["tokens"][:-1], device=device)
        hidden[payload["request_id"]] = frozen[ids][-payload["response_length"] :]
        return web.json_response({"request_id": payload["request_id"]})

    async def info(request):
        return web.json_response({"features": ["row_selection"]})

    async def collect():
        app = web.Application()
        app.router.add_get("/info", info)
        app.router.add_post("/submit", submit)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            args.opd_resolved = dict(
                domain_key="domain",
                domains={"tools": {"teacher": "t"}},
                teachers={"t": {"version": "1", "endpoints": [url]}},
                max_context_tokens=128,
                timeout_seconds=5,
            )
            return await rollout.generate_and_rm(args, Sample(), {})
        finally:
            await runner.cleanup()

    batch = BatchBuilder(args).convert(asyncio.run(collect()))
    assert len(submissions) == len(hidden) == 2
    rollout.batched_async_rm.assert_not_called()
    assert batch["raw_reward"] == batch["rewards"] == [0.75, 0.75]
    assert batch["rollout_mask_sums"] == [4, 4]
    teacher = torch.cat([hidden[target["request_id"]] for target in batch["opd_targets"]])
    ids = torch.tensor([token for seq in batch["tokens"] for token in seq[-3:-1]], device=device)
    params = [student.weight, head]

    def loss():
        kl = fused_linear_reverse_kl(student(ids), head, teacher, teacher_head, chunk_tokens=2)
        return kl.sum() / batch["rollout_mask_sums"][0]

    before = loss()
    before.backward()
    assert all(torch.isfinite(p.grad).all() for p in params)
    with torch.no_grad():
        for param in params:
            param.add_(param.grad, alpha=-0.01)
        after = loss()
        assert 0 <= after < before
    print(
        f"device={device} submissions={len(submissions)} task_rm=0 rewards={batch['raw_reward']} "
        f"response_tokens={len(ids)} kl_before={before.item():.7f} kl_after={after.item():.7f}"
    )
    if device == "cuda":
        print("peak_allocated_bytes", torch.cuda.max_memory_allocated())


def test_async_environment_failures_go_through_budget(monkeypatch):
    import slime.rollout.fully_async_rollout as fa

    args = settings(rollout_max_consecutive_failures=2)
    monkeypatch.setattr(fa, "GenerateState", lambda args: NS())
    worker = fa.AsyncRolloutWorker(args, NS(), concurrency=4)
    worker.pause = Mock()
    monkeypatch.setattr(fa, "_get_worker", lambda *a: worker)
    for gid in range(2):
        group = [leaf(2 * gid, 0), leaf(2 * gid + 1, 0)]
        callback = worker._make_done_cb(gid, group)
        for reason, s in zip(("model_timeout", "judge_timeout"), group, strict=True):
            s.status, s.remove_sample = Sample.Status.ABORTED, True
            s.metadata.update(rollout_error=reason, rollout_record=f"{s.index}/record.json")
        callback(NS(result=lambda group=group: group))
    with pytest.raises(RuntimeError, match="consecutive failures") as exc:
        asyncio.run(asyncio.wait_for(fa._generate_rollout_async(args, 0, None), 3))
    worker.pause.assert_called_once_with(drain=False)
    assert "'model_timeout': 2" in str(exc.value) and "'judge_timeout': 2" in str(exc.value)
    assert "2/record.json" in str(exc.value) and "3/record.json" in str(exc.value)


def test_sandbox_memory_evaluation_through_slime(monkeypatch, tmp_path, state):
    """Opt in with a read-only BFCL release and a provisioned Agentic worker."""
    import json
    import os
    from pathlib import Path

    release = os.getenv("SLIME_TEST_BFCL_RELEASE")
    if not release:
        pytest.skip("Set SLIME_TEST_BFCL_RELEASE to run the sandbox integration")
    from rollout_environment import agentic_slime, slime
    from rollout_environment.config import RuntimeConfig
    from rollout_environment.release_io import ReleaseReader
    from rollout_environment.tokens import Generation

    reader = ReleaseReader(release)
    row = reader.read(reader.locate("memory_kv_0-customer-0"))
    prompt = Sample(metadata=slime.interactive_metadata(row))
    worker = Path(slime.__file__).resolve().parents[1] / ".venv-agentic/bin/python"
    cfg = RuntimeConfig(python=str(worker), artifact_root=str(tmp_path / "evidence"))
    deployment = {"bfcl_v4_agentic": {"runtime": cfg.as_dict(), "release_root": release}}
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(deployment))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    args = settings(
        custom_generate_function_path="rollout_environment.slime.generate", rollout_environment_run_version="test-v1"
    )
    calls = []

    def model(bootstrap, params):
        async def generate(obs):
            calls.append((bootstrap, params["sampling_seed"]))
            answer = "Done." if bootstrap else ("[core_memory_retrieve_all()]" if obs["step_index"] == 0 else "Michael")
            return Generation(
                response=answer, raw_text=answer, prompt_token_ids=[1], output_token_ids=[3], output_log_probs=[-0.2]
            )

        return generate

    monkeypatch.setattr(agentic_slime, "build_generation_backend", lambda a, d, p: model(True, p))
    monkeypatch.setattr(slime, "build_generation_backend", lambda a, d, p: model(False, p))
    dataset = eval_dataset(monkeypatch, [prompt])
    result = asyncio.run(rollout.eval_rollout_single_dataset(args, 0, dataset))["episodes"]
    assert result["rewards"] == [1, 1]
    samples = result["samples"]
    assert len({s.metadata["agentic_baseline_path"] for s in samples}) == 1
    assert len([1 for bootstrap, _ in calls if bootstrap]) > 10
    assert sorted(seed for bootstrap, seed in calls if not bootstrap) == [17, 17, 18, 18]
    for i, sample in enumerate(samples):
        trajectory = json.loads(Path(sample.metadata["rollout_record"]).read_text())["trajectory"]
        assert trajectory["query_sampling_seed"] == 17 + i
        assert trajectory["model_identity"]["run_version"] == "test-v1"
        assert sample.metadata["episode_output_tokens"] == sample.metadata["episode_segments"] == 2
    args.rollout_environment_run_version = "test-v2"
    previous = samples[0].metadata["agentic_model_identity"]["generation"]["sampling_params"]
    with pytest.raises(ValueError, match="explicit_current_weight_bootstrap_stage_required"):
        asyncio.run(slime.generate(args, samples[0], previous, evaluation=True))
    assert "agentic_baseline_path" not in prompt.metadata


def test_eval_custom_key_preserves_independent_attempts_for_each_prompt(monkeypatch):
    async def generate(args, sample, sampling_params, evaluation):
        assert sampling_params["sampling_seed"] == 17 + sample.index % 3
        return [leaf(0, {"task": int(sample.index == 1)})] * 2

    monkeypatch.setattr(rollout, "generate_and_rm", generate)
    monkeypatch.setattr(metrics.logging_utils, "log", lambda *a, **kw: None)
    args = settings(eval_reward_key="task", reward_key="train")
    cfg = eval_dataset(monkeypatch, [Sample(), Sample()])
    cfg.n_samples_per_eval_prompt = 3
    data = asyncio.run(rollout.eval_rollout_single_dataset(args, 0, cfg))
    assert data["episodes"]["rewards"] == [0, 1, 0, 0, 0, 0]
    assert [s.group_index for s in data["episodes"]["samples"]] == [0, 0, 0, 1, 1, 1]
    report = metrics.log_eval_rollout_data(0, args, data)
    assert report["eval/episodes"] == pytest.approx(1 / 6)
    assert report["eval/episodes-pass@3"] == 0.5
    assert args.reward_key == "train"


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
def test_local_worker_bounds_persistent_requeues(monkeypatch, status):
    import slime.rollout.fully_async_rollout as fa

    args = settings(rollout_max_consecutive_failures=3)
    buffer = NS(get_samples=lambda n: [[Sample(index=0)]], add_samples=Mock())

    async def interrupted(args, group, **kwargs):
        group[0].status = status
        return group

    monkeypatch.setattr(fa, "generate_and_rm_group", interrupted)
    monkeypatch.setattr(fa, "GenerateState", lambda args: NS(sampling_params={}))
    worker = fa.AsyncRolloutWorker(args, buffer, concurrency=1)
    monkeypatch.setattr(fa, "_get_worker", lambda *a: worker)
    monkeypatch.setattr(fa, "discard_rollout_group", Mock(side_effect=AssertionError("already requeued")))
    worker.start()
    try:
        with pytest.raises(RuntimeError, match="consecutive failures.*'interrupted': 3"):
            asyncio.run(asyncio.wait_for(fa._generate_rollout_async(args, 0, buffer), 3))
        assert buffer.add_samples.call_count >= 3 and worker.paused
        fa.discard_rollout_group.assert_not_called()
    finally:
        worker.close()


def test_quarantine_runs_before_normalization_and_tracks_replacements(state, monkeypatch):
    from slime.rollout.quarantine import validate_receipts

    args = settings(
        n_samples_per_prompt=3,
        quarantine_failed_attempts=True,
        allow_partial_rollout_groups=True,
        allow_short_rollout_step=True,
        sync_policy_binding=True,
        rollout_weight_version=7,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=8000,
    )
    state.group_sampling_seeds.append(19)
    calls = []

    def get(count):
        group = len(calls)
        calls.append(count)
        return [[Sample(group_index=group, index=group * 3 + j) for j in range(3)]]

    async def generate(args, sample, params, evaluation=False):
        i = sample.index
        result = leaf(i, float(i % 3 == 0), weight_versions=["7"])
        result.group_index = sample.group_index
        if i in (1, 2, 4):
            result.metadata = {"rollout_error": "judge_error"}
        if i == 5:
            result.status = Sample.Status.TRUNCATED
        return result

    monkeypatch.setattr(rollout, "load_function", lambda _: generate)
    output, _ = asyncio.run(rollout.generate_rollout_async(args, 0, get))
    kept = output.samples[0]
    assert calls == [1, 1] and [s.index for s in kept] == [3, 5]
    receipt, = validate_receipts(kept, 3, 1)
    assert receipt["replaces"][0]["slot"] == 0
    assert receipt["failed"][0]["draw"] == 1
    assert output.metrics["rollout/actual_k_mean"] == 2
    converted = BatchBuilder(args).convert(kept)
    assert converted["rewards"] == pytest.approx([0.707107, -0.707107], abs=2e-6)
    assert converted["passrate_metrics"]["coverage@3"] == 0
