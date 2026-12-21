import asyncio
import copy
from argparse import Namespace

import httpx
import pytest
import torch
import yaml
from safetensors.torch import save

from slime.opd.config import configure, load_config
from slime.opd.protocol import read_tensor_response, request_id, verify_info
from slime.opd.rollout import reward_func
from slime.opd.sampling import DomainSampler
from slime.opd.teacher_server import CapacityError, TargetStore, build_app

NUM_GPUS = 0


def test_teacher_architecture_pin_keeps_token_and_shape_checks():
    student = {"model_hash": "a" * 64, "tokenizer_hash": "b" * 64, "hidden_size": 2048, "vocab_size": 248320}
    teacher = {"version": "v1", "model_hash": "c" * 64}
    info = student | {
        "model_hash": "c" * 64,
        "protocol": 1,
        "teacher_id": "teacher",
        "version": "v1",
        "head_hash": "d" * 64,
    }
    verify_info(info, "teacher", teacher, student)
    verify_info(info | {"hidden_size": 4096}, "teacher", teacher, student)
    with pytest.raises(ValueError, match="model_hash mismatch"):
        verify_info(info, "teacher", {"version": "v1"}, student)
    for key, value in {
        "model_hash": "e" * 64,
        "tokenizer_hash": "f" * 64,
        "hidden_size": -1,
        "vocab_size": 128,
    }.items():
        with pytest.raises(ValueError, match=f"{key} mismatch"):
            verify_info(info | {key: value}, "teacher", teacher, student)


def test_teacher_architecture_pin_config_and_resume(tmp_path):
    path, raw = config_file(tmp_path)
    previous = load_config(path)
    raw["opd"]["teachers"]["a"]["model_hash"] = "a" * 64
    path.write_text(yaml.safe_dump(raw))
    pinned = load_config(path)
    assert previous["sampling_fingerprint"] != pinned["sampling_fingerprint"]
    raw["opd"]["teachers"]["a"]["model_hash"] = "b" * 64
    path.write_text(yaml.safe_dump(raw))
    assert pinned["sampling_fingerprint"] != load_config(path)["sampling_fingerprint"]
    for value in [None, 7, "bad", "g" * 64]:
        raw["opd"]["teachers"]["a"]["model_hash"] = value
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="model_hash"):
            load_config(path)


def config_file(tmp_path):
    cfg = {
        "schema_version": 1,
        "opd": {
            "backend": "torch",
            "teachers": {"a": {"version": "v1", "endpoints": ["http://localhost:7999"]}},
            "domains": {
                "math": {"teacher": "a", "sampling_weight": 0.25},
                "code": {"teacher": "a", "sampling_weight": 0.75},
            },
        },
    }
    path = tmp_path / "opd.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg


def test_config_preserves_legacy_defaults():
    args = Namespace(use_opd=False, loss_type="policy_loss")
    before = vars(args).copy()
    configure(args)
    assert vars(args) == before


@pytest.mark.parametrize("change", ["unknown", "negative", "nan", "empty", "missing_teacher", "bad_backend"])
def test_config_rejects_invalid_values(tmp_path, change):
    path, cfg = config_file(tmp_path)
    if change == "unknown":
        cfg["opd"]["chunk_token"] = 4
    elif change in {"negative", "nan"}:
        cfg["opd"]["domains"]["code"]["sampling_weight"] = -1 if change == "negative" else float("nan")
    elif change == "empty":
        cfg["opd"]["teachers"] = {}
    elif change == "missing_teacher":
        cfg["opd"]["domains"]["code"]["teacher"] = "absent"
    else:
        cfg["opd"]["backend"] = "sampled"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(path)


def test_config_enables_only_explicit_mode(tmp_path):
    path, _ = config_file(tmp_path)
    args = Namespace(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        opd_config=str(path),
        bf16=True,
        rollout_global_dataset=True,
    )
    configure(args)
    assert args.loss_type == "full_vocab_opd"
    assert not args.compute_advantages_and_returns
    args.pipeline_model_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline"):
        configure(args)
    args.pipeline_model_parallel_size = 1
    args.partial_rollout = True
    with pytest.raises(ValueError, match="partial_rollout"):
        configure(args)


def test_weighted_sampling_and_resume(tmp_path):
    path, _ = config_file(tmp_path)
    cfg = load_config(path)
    samples = [Namespace(metadata={"domain": d}) for d in ("math", "math", "code", "code", "code")]
    sampler = DomainSampler(samples, cfg, 31)
    indices = sampler.draw(10000)
    assert 0.23 < sum(i < 2 for i in indices) / len(indices) < 0.27
    state = sampler.state_dict()
    expected = sampler.draw(200)
    restored = DomainSampler(samples, cfg, 31)
    restored.load_state_dict(state)
    assert restored.draw(200) == expected
    changed = copy.deepcopy(cfg)
    changed["sampling_fingerprint"] = "different"
    with pytest.raises(ValueError, match="changed"):
        DomainSampler(samples, changed, 31).load_state_dict(state)


def store_and_payload():
    info = {"teacher_id": "a", "version": "v1", "vocab_size": 20, "hidden_size": 8, "head_hash": "a" * 64}
    store = TargetStore(info, 1 << 20, 1, 100, 3600)
    payload = {"teacher_id": "a", "version": "v1", "tokens": [1, 2, 3, 4], "response_length": 2}
    payload["request_id"] = request_id("a", "v1", payload["tokens"], 2)
    return store, payload


def test_target_store_bounds_and_idempotency():
    store, payload = store_and_payload()
    key = store.submit(payload)
    assert store.submit(payload) == key
    assert len(store.entries) == 1
    other = payload | {"tokens": [1, 2, 3, 5]}
    other["request_id"] = request_id("a", "v1", other["tokens"], 2)
    with pytest.raises(CapacityError):
        store.submit(other)
    assert store.next()[0] == key
    with pytest.raises(ValueError):
        store.release(key)
    store.finish(key, b"data")
    assert store.get(key)["result"] == b"data"
    store.release(key)
    assert store.reserved == 0
    assert store.submit(other) == other["request_id"]


def test_teacher_head_full_padded_vocab_shard():
    from slime.agent.aiohttp_threaded import run_app_in_thread

    store, _ = store_and_payload()
    head = torch.randn(20, 8, dtype=torch.bfloat16)
    handle = run_app_in_thread(build_app(store, head, padded_vocab_size=24), host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{handle.port}/head"
    try:
        with httpx.Client(trust_env=False) as client:
            info = client.get(url.replace("/head", "/info")).json()
            assert info["padded_vocab_size"] == 24 and info["vocab_size"] == 20
            assert info["head_dtype"] == "BF16" and "head_shard_v1" in info["features"]
            check = client.head(url, params={"start": 16, "count": 8})
            assert check.status_code == 200 and not check.content
            assert check.headers["X-OPD-Start"] == "16" and check.headers["X-OPD-Rows"] == "8"
            assert client.head(url, params={"start": 16, "count": 9}).status_code == 400
            with client.stream("GET", url, params={"start": 0, "count": 24}) as response:
                response.raise_for_status()
                assert response.headers["X-OPD-Head"] == store.info["head_hash"]
                shard = read_tensor_response(response, "head", (24, 8), 65536)
            torch.testing.assert_close(shard[:20], head)
            assert not shard[20:].count_nonzero()
            for start, count in [(0, 25), (-1, 20), (0, 0)]:
                assert client.get(url, params={"start": start, "count": count}).status_code == 400
    finally:
        handle.stop()


def test_hidden_http_roundtrip_and_padding():
    from slime.agent.aiohttp_threaded import run_app_in_thread

    store, payload = store_and_payload()
    head = torch.randn(20, 8, dtype=torch.bfloat16)
    hidden = torch.randn(2, 8, dtype=torch.bfloat16)
    handle = run_app_in_thread(build_app(store, head, padded_vocab_size=25), host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{handle.port}"
    try:
        with httpx.Client(trust_env=False) as client:
            assert client.post(url + "/submit", json=payload).status_code == 202
            key, _ = store.next()
            assert client.get(url + "/result/" + key).status_code == 202
            store.finish(key, save({"hidden": hidden}))
            with client.stream("GET", url + "/result/" + key) as response:
                actual = read_tensor_response(response, "hidden", (2, 8), 65536)
            torch.testing.assert_close(actual, hidden)
            with client.stream("GET", url + "/head", params={"start": 15, "count": 10}) as response:
                shard = read_tensor_response(response, "head", (10, 8), 65536)
            torch.testing.assert_close(shard[:5], head[15:])
            assert not shard[5:].count_nonzero()
            assert client.delete(url + "/result/" + key).status_code == 204
            assert client.get(url + "/result/" + key).status_code == 404
    finally:
        handle.stop()


@pytest.mark.parametrize("media", [None, {}, {"images": None, "videos": None}])
def test_text_rollout_with_empty_media_metadata(media):
    from slime.agent.aiohttp_threaded import run_app_in_thread

    store, payload = store_and_payload()
    handle = run_app_in_thread(build_app(store, torch.zeros(20, 8, dtype=torch.bfloat16)), host="127.0.0.1", port=0)
    sample = Namespace(
        metadata={"domain": "math"},
        multimodal_inputs=media,
        multimodal_train_inputs=None,
        tokens=payload["tokens"],
        response_length=payload["response_length"],
        index=0,
    )
    args = Namespace(
        opd_resolved={
            "domain_key": "domain",
            "domains": {"math": {"teacher": "a"}},
            "teachers": {"a": {"version": "v1", "endpoints": [f"http://127.0.0.1:{handle.port}"]}},
            "max_context_tokens": 100,
            "timeout_seconds": 5,
        }
    )
    try:
        assert asyncio.run(reward_func(args, sample)) == 0.0
        assert sample.opd_target["request_id"] == payload["request_id"]
        assert store.next()[0] == payload["request_id"]
        sample.multimodal_inputs = {"images": [object()], "videos": None}
        with pytest.raises(ValueError, match="text only"):
            asyncio.run(reward_func(args, sample))
    finally:
        handle.stop()


def test_rollout_metrics_ignore_mopd_transport_metadata(monkeypatch):
    from megatron.core import mpu
    from slime.observability import train_metric_utils

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda **kwargs: 1, raising=False)
    captured = {}
    monkeypatch.setattr(train_metric_utils, "gather_log_data", lambda prefix, args, step, data: captured.update(data))
    args = Namespace(ci_test=False, log_multi_turn=False, log_passrate=False, log_correct_samples=False)
    batch = {
        "response_lengths": [2],
        "total_lengths": [3],
        "loss_masks": [torch.ones(2)],
        "global_batch_sizes": [1],
        "rewards": [0.0],
        "opd_targets": [{"teacher_id": "a", "request_id": "request"}],
        "weight_versions": [["1"]],
    }
    train_metric_utils.log_rollout_data(0, args, batch)
    assert captured == {"response_lengths": (2, 1), "total_lengths": (3, 1), "rewards": (0.0, 1)}


def test_policy_lag_counts_optimizer_steps():
    from slime.opd.megatron import validate_policy_versions

    validate_policy_versions([["4"]], {"4": 20}, 21, 1)
    with pytest.raises(ValueError, match="optimizer steps"):
        validate_policy_versions([["4"]], {"4": 20}, 23, 1)
    with pytest.raises(ValueError, match="exactly one"):
        validate_policy_versions([["4", "5"]], {"4": 20, "5": 21}, 21, 1)
    with pytest.raises(ValueError, match="expired"):
        validate_policy_versions([["3"]], {"4": 20}, 21, 1)


def test_checkpoint_boundary_does_not_prefetch():
    from train_mopd import should_prefetch

    config = {"prefetch_rollouts": True}
    assert should_prefetch(config, 0, 10, False)
    assert not should_prefetch(config, 0, 10, True)
    assert not should_prefetch(config, 9, 10, False)


def test_policy_clock_checkpoint_roundtrip(tmp_path):
    from slime.opd.state import load_state, save_state

    path, _ = config_file(tmp_path)
    cfg = load_config(path)
    heads = {"a": {"version": "v1", "hash": "a" * 64}}
    save_state(tmp_path, 9, cfg, 25, {"5": 24}, 5, heads)
    state = load_state(tmp_path, 9, cfg)
    assert load_state(None, -1, cfg) is None
    assert load_state(tmp_path, -1, cfg) is None
    assert state["optimizer_steps"] == 25 and state["version_steps"] == {"5": 24}
    assert state["teacher_heads"] == heads
    assert not (tmp_path / "rollout" / "opd_state_9.json.tmp").exists()


@pytest.mark.parametrize("shuffle", [False, True])
def test_sampler_compact_cursor_rewind(tmp_path, shuffle):
    cfg = load_config(config_file(tmp_path)[0])
    samples = [Namespace(metadata={"domain": d}) for d in ("math", "math", "code", "code", "code")]
    sampler = DomainSampler(samples, cfg, 728, shuffle=shuffle)
    identity = sampler.cursor_identity
    sampler.draw(5123)
    expected = sampler.draw(50)
    sampler.rewind(5123)
    assert sampler.cursor_identity == identity
    assert sampler.draw(50) == expected
    assert DomainSampler(samples, cfg, 729, shuffle=shuffle).cursor_identity != identity
    with pytest.raises(ValueError, match="cursor offset"):
        sampler.rewind(-1)


def test_target_store_batched_fifo_and_release():
    store, payload = store_and_payload()
    store.max_requests = 8

    def submit(length):
        tokens = list(range(length))
        return store.submit(payload | {"tokens": tokens, "request_id": request_id("a", "v1", tokens, 2)})

    a, b, c, d = (submit(n) for n in [4, 6, 5, 7])
    store.release(b)
    assert b == submit(6)
    assert [key for key, _ in store.next_batch(9)] == [a, c]
    assert [key for key, _ in store.next_batch(3)] == [d]
    assert store.next()[0] == b
    assert store.stats()["counters"]["prefill_batches"] == 3
    assert store.stats()["running"] == 4
    for key in [a, b, c, d]:
        store.finish(key, b"done")
        store.release(key)
    assert store.reserved == 0


@pytest.mark.parametrize("state", ["ready", "queued", "running", "requested"])
def test_teacher_backpressure_prioritizes_the_current_learner(state):
    store, payload = store_and_payload()
    key = store.submit(payload)
    other = payload | {"tokens": [1, 2, 3, 6], "learner_request": True}
    other["request_id"] = request_id("a", "v1", other["tokens"], 2)
    if state in ("ready", "running"):
        store.next()
    if state == "ready":
        store.finish(key, b"data")
    if state == "requested":
        store.get(key, demand=True)
    if state in ("running", "requested"):
        with pytest.raises(CapacityError):
            store.submit(other)
        assert store.get(key) is not None
    else:
        store.submit(other)
        assert store.get(key) is None
        assert store.stats()["counters"]["speculative_evictions"] == 1
        assert store.next()[0] == other["request_id"]
        assert store.reserved <= store.max_bytes


def test_mixed_rollout_builder_keeps_targets_and_trajectory_denominator():
    from slime.data.batch_builder import BatchBuilder
    from slime.observability.rollout_data_utils import flatten_rollout_samples
    from slime.utils.types import Sample

    args = Namespace(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        opd_resolved={"domain_key": "domain"},
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        reward_key=None,
    )
    builder = BatchBuilder(args)

    def sample(index, rollout_id, domain):
        return Sample(
            index=index,
            rollout_id=rollout_id,
            tokens=[1, 2, 3],
            response_length=2,
            reward=0.0,
            loss_mask=[1, int(index != 1)],
            metadata={"domain": domain},
            weight_versions=["42"],
            opd_target={"teacher_id": domain, "request_id": str(index)},
        )

    samples = flatten_rollout_samples([[sample(0, 0, "math"), [sample(1, 1, "code"), sample(2, 1, "code")]]])
    data = builder.convert(samples)
    assert data["rollout_mask_sums"] == [2, 3, 3]
    assert data["opd_domains"] == ["math", "code", "code"]
    assert [t["request_id"] for t in data["opd_targets"]] == ["0", "1", "2"]
    assert data["weight_versions"] == [["42"]] * 3
    samples[1].opd_target = None
    with pytest.raises(ValueError, match="without teacher targets"):
        builder.convert(samples)


def test_prefetched_batch_completion_uses_original_straw_id(monkeypatch):
    from slime.data import batch_builder

    completed = []
    controller = Namespace(finish_batch=Namespace(remote=completed.append))
    args = Namespace(
        opd_resolved={"prefetch_rollouts": True},
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
    )
    builder = batch_builder.BatchBuilder(args, controller=controller)
    monkeypatch.setattr(builder, "split_by_dp", lambda data: data)
    monkeypatch.setattr(batch_builder.ray, "get", lambda ref: ref)
    for i in (6, 7):
        builder.rollout_id = i
        builder.replay_converted({}, f"batch:{i}")
    builder.training_completed(6)
    assert completed == ["batch:6"]
    builder.training_completed(7)
    assert completed == ["batch:6", "batch:7"]
    assert not builder._pending_batches


def test_bound_rollout_rechecks_serving_topology_and_expires(monkeypatch):
    import ray

    from slime.opd.synchronous_policy import require_binding, run_bound_batch

    monkeypatch.setattr(ray, "get", lambda refs: refs)
    args = Namespace(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        opd_resolved={"sync_policy_binding": True, "prefetch_rollouts": False},
    )
    manager = Namespace(args=args, serving=object(), servers={})
    engine = Namespace(
        get_url=Namespace(remote=lambda: "http://student:8000"), get_weight_version=Namespace(remote=lambda: "9")
    )
    server = Namespace(update_weights=True, engines=[engine], num_new_engines=0)
    manager.health_monitoring_resume = lambda: manager.servers.update(student=server)
    captured = []

    def generate(rollout_id):
        binding = require_binding(args)
        assert binding.version == "9" and binding.endpoint("managed") == "http://student:8000/v1"
        captured.append(binding)
        if rollout_id == 2:
            server.num_new_engines = 1
        return "batch"

    manager.generate = generate
    assert run_bound_batch(manager, 1, "9") == "batch"
    with pytest.raises(ValueError, match="membership changed"):
        run_bound_batch(manager, 2, "9")
    assert not any(binding.active for binding in captured)
    assert not hasattr(args, "_opd_sync_policy_binding")


def test_ep_lanes_pack_independently_and_return_an_idle_suffix():
    store, payload = store_and_payload()
    store.max_requests = 8

    def submit(n):
        tokens = list(range(n))
        return store.submit(payload | {"tokens": tokens, "request_id": request_id("a", "v1", tokens, 2)})

    def keys(budget):
        return [[key for key, _ in batch] for batch in store.next_lanes(budget, 2)]

    a, b, c, d, e, f, g = (submit(n) for n in (6, 4, 5, 3, 11, 8, 7))
    assert keys(9) == [[a, d], [b, c]]
    assert keys(9) == [[e], [f]]
    assert keys(0) == [[g], []]
    assert store.next_lanes(0, 2, timeout=0) is None
    counters = store.stats()["counters"]
    assert counters["active_lanes"] == 5 and counters["total_lanes"] == 6
    assert counters["max_lane_tokens_sum"] == 27


@pytest.mark.parametrize(
    "key,default",
    [("ep_share_heads", True), ("ep_align_microbatches", False), ("hidden_prefetch", True), ("fused_backward", True)],
)
def test_execution_options_are_performance_only(tmp_path, key, default):
    path, config = config_file(tmp_path)
    original = load_config(path)
    assert original[key] is default
    config["opd"][key] = not default
    path.write_text(yaml.safe_dump(config))
    assert load_config(path)["sampling_fingerprint"] == original["sampling_fingerprint"]
    config["opd"][key] = "false"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_legacy_ep_prefetch_config_migrates_without_changing_sampler(tmp_path):
    path, raw = config_file(tmp_path)
    original = load_config(path)
    raw["opd"]["ep_prefetch_hidden"] = False
    path.write_text(yaml.safe_dump(raw))
    migrated = load_config(path)
    assert migrated["hidden_prefetch"] is False and "ep_prefetch_hidden" not in migrated
    assert migrated["sampling_fingerprint"] == original["sampling_fingerprint"]
    raw["opd"]["hidden_prefetch"] = True
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Use only hidden_prefetch"):
        load_config(path)


def test_head_parallel_config_and_resume(tmp_path):
    path, raw = config_file(tmp_path)
    original = load_config(path)
    assert original["head_parallel_size"] == 1
    for value in (0, -2, 1.5, True):
        raw["opd"]["head_parallel_size"] = value
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="head_parallel_size"):
            load_config(path)
    raw["opd"]["head_parallel_size"] = 2
    path.write_text(yaml.safe_dump(raw))
    args = Namespace(use_opd=True, opd_objective="full_vocab_reverse_kl", opd_config=str(path), bf16=True)
    assert configure(args)["sampling_fingerprint"] == original["sampling_fingerprint"]
    args.tensor_model_parallel_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        configure(args)


def test_ep_sharing_falls_back_to_lru_if_registry_exceeds_budget(monkeypatch):
    from slime.opd import expert_parallel

    registry = {name: {"version": "1"} for name in "ab"}
    runtime = Namespace(
        cfg={"teachers": registry, "head_cache_bytes": 63}, heads={}, info=lambda target: {"hidden_size": 4}
    )
    monkeypatch.setattr(expert_parallel, "_reports", lambda value, control: [value])
    targets = [dict(teacher_id=name, version="1") for name in registry]
    # Both individual 4 x 4 BF16 shards fit. Their union does not.
    expert_parallel.share_frozen_heads(runtime, targets, torch.empty(4, 2, dtype=torch.bfloat16), 0, None, None)
    assert runtime.head_sharing_disabled and not hasattr(runtime, "shared_heads")


@pytest.mark.parametrize("key", ["hidden_prefetch_bytes", "hidden_prefetch_per_endpoint"])
def test_hidden_prefetch_limits(tmp_path, key):
    path, raw = config_file(tmp_path)
    original = load_config(path)
    for bad in [0, -1, 1.5, True]:
        raw["opd"][key] = bad
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match=key):
            load_config(path)
    raw["opd"][key] = 42
    path.write_text(yaml.safe_dump(raw))
    assert load_config(path)["sampling_fingerprint"] == original["sampling_fingerprint"]


def test_mopd_mesh_and_recompute_launcher_options():
    import subprocess
    from pathlib import Path

    helper = Path(__file__).resolve().parents[1] / "examples/on_policy_distillation/parallelism.sh"
    script = """
        set -eu
        source "$1"
        MOPD_DISPATCHER=deepep opd_parallel_args 2 8 1 8
        MOPD_RECOMPUTE=selective opd_recompute_args
        echo "${OPD_PARALLEL_ARGS[@]}" "${OPD_RECOMPUTE_ARGS[@]}"
        if opd_parallel_args 2 8 2 8 || opd_parallel_args 3 8 1 8; then exit 1; fi
        if MOPD_DISPATCHER=deepep opd_parallel_args 1 1 1 1; then exit 1; fi
        if MOPD_RECOMPUTE=bad opd_recompute_args; then exit 1; fi
    """
    args = subprocess.check_output(["bash", "-c", script, "bash", str(helper)], text=True).split()
    assert "--sequence-parallel" in args
    assert args[args.index("--expert-model-parallel-size") + 1] == "8"
    assert args[args.index("--moe-flex-dispatcher-backend") + 1] == "deepep"
    assert args[args.index("--recompute-modules") + 1] == "moe_act"
    assert "--recompute-method" not in args


def test_row_selection_is_performance_only(tmp_path):
    path, config = config_file(tmp_path)
    original = load_config(path)
    assert original["row_selection"] == "auto"
    for mode in ("required", "off"):
        config["opd"]["row_selection"] = mode
        path.write_text(yaml.safe_dump(config))
        assert load_config(path)["sampling_fingerprint"] == original["sampling_fingerprint"]
    path.write_text(path.read_text().replace("row_selection: 'off'", "row_selection: off"))
    assert load_config(path)["row_selection"] == "off"
    assert load_config(path)["sampling_fingerprint"] == original["sampling_fingerprint"]
    config["opd"]["row_selection"] = True
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="row_selection"):
        load_config(path)


def test_coordinator_wall_times_split_checkpoint_and_prefetch(monkeypatch):
    import train_mopd as driver

    clock = [0]
    records = []

    def spend(seconds):
        clock[0] += seconds

    manager = Namespace(
        generate=Namespace(remote=lambda i: "pending" if i else "first"),
        training_ready=Namespace(remote=lambda: None),
        training_completed=Namespace(remote=lambda i: None),
        pop_opd_metrics=Namespace(remote=lambda i: {"opd/workload_hash": str(i)}),
    )
    actor = Namespace(update_weights=lambda: spend(5), async_train=lambda i, data: spend(7))

    def get(ref):
        spend(3 if ref == "first" else 2 if ref == "pending" else 0)
        return ref

    metrics = Namespace(begin=lambda: None, finish=lambda *items: records.append(items))
    monkeypatch.setattr(driver, "PipelineMetrics", lambda args: metrics)
    monkeypatch.setattr(driver, "create_training_models", lambda *args: (actor, None))
    monkeypatch.setattr(driver, "save_checkpoint", lambda *args, **kw: spend(11))
    monkeypatch.setattr(driver, "time", Namespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(driver, "ray", Namespace(get=get))
    args = Namespace(
        opd_resolved=dict(prefetch_rollouts=True, sync_policy_binding=False, row_selection="off"),
        start_rollout_id=0, num_rollout=2, save_interval=2, eval_interval=None, use_rollout_routing_replay=True,
    )
    driver.train_loop(args, None, manager, 2)
    for i, (_, _, record, excluded) in enumerate(records):
        assert record["opd/workload_hash"] == str(i)
        assert record["opd/routing_replay"] and record["opd/row_selection"] == "off"
        assert record["perf/opd_rollout_wait_s"] == (3, 0)[i]
        assert record["perf/opd_prefetch_join_s"] == (2, 0)[i]
        assert record["perf/opd_checkpoint_s"] == excluded == (0, 11)[i]
        assert record["perf/opd_train_wall_s"] == 7
        assert record["perf/opd_update_weights_s"] == 5
        assert record["perf/opd_step_wall_s"] == (17, 23)[i]
    assert len(records) == 2


@pytest.mark.parametrize("legacy", [False, True])
def test_learner_preflight_and_cache(monkeypatch, legacy):
    from slime.opd import megatron

    data = torch.randn(20, 8, dtype=torch.bfloat16)
    identity = dict(vocab_size=20, hidden_size=4, model_hash="s")
    info = dict(protocol=1, teacher_id="a", version="v1", head_hash="a"*64,
                vocab_size=20, hidden_size=8, model_hash="t")
    if not legacy:
        info.update(features=["head_shard_v1"], padded_vocab_size=24, head_dtype="BF16")
    calls = []

    def serve(req):
        if req.url.path == "/info":
            return httpx.Response(200, json=info)
        start, count = [int(req.url.params[k]) for k in ("start", "count")]
        calls.append((req.method, start, count))
        assert start + count <= info.get("padded_vocab_size", 20)
        headers = {"X-OPD-Head":info["head_hash"], "X-OPD-Version":"v1", "X-OPD-Dtype":"BF16",
                   "X-OPD-Start":str(start), "X-OPD-Width":"8", "X-OPD-Rows":str(count)}
        shard = torch.nn.functional.pad(data[start:start+count], (0, 0, 0, max(0, start+count-20)))
        content = save({"head":shard}) if req.method == "GET" else b""
        return httpx.Response(200, headers=headers, content=content)

    monkeypatch.setattr(megatron, "model_identity", lambda _: identity)
    cfg = dict(timeout_seconds=2, head_cache_bytes=1024, teachers={
        "a": dict(version="v1", model_hash="t", endpoints=["http://example"])
    })
    r = megatron.Targets(Namespace(opd_resolved=cfg, hf_checkpoint="unused"))
    r.client.close()
    target = dict(teacher_id="a", version="v1", endpoint="http://example")
    with httpx.Client(transport=httpx.MockTransport(serve)) as r.client:
        weight = torch.zeros(16, 4, dtype=torch.bfloat16)
        r.preflight(weight, 1, 2)
        assert calls == ([("GET",19,1)] if legacy else [("HEAD",16,8)])
        actual = r.head(target, weight, 1)
        assert torch.equal(actual[:4], data[16:]) and not actual[4:].count_nonzero()
        assert r.head(target, weight, 1) is actual
        assert not r.head(target,weight,2).count_nonzero()
        assert len(calls) == 2
        with pytest.raises(ValueError, match="cover"):
            r.preflight(weight,0,1)
        with pytest.raises(ValueError, match="BF16"):
            r.preflight(weight.float(),0,2)
        cfg["head_cache_bytes"]=200
        with pytest.raises(ValueError, match="head_cache_bytes"):
            r.preflight(weight,1,2)
        response = httpx.Response(400, request=httpx.Request("HEAD","http://example/head"))
        with pytest.raises(httpx.HTTPStatusError):
            r._check_response(response,info,16,4)
        if not legacy:
            with pytest.raises(ValueError,match="Width"):
                response = r.client.head("http://example/head?start=16&count=4")
                response.headers["X-OPD-Width"] = "9"
                r._check_response(response,info,16,4)


@pytest.mark.parametrize("field, value", [("head_dtype","FP16"), ("padded_vocab_size",19)])
def test_head_capability_validation(field, value):
    info = store_and_payload()[0].info | {"protocol":1, "model_hash":"s",field:value}
    with pytest.raises(ValueError, match=field):
        verify_info(info, "a", {"version":"v1"}, {"model_hash":"s","vocab_size":20})


@pytest.mark.parametrize("v", [-1, True, 1.25])
def test_entropy_interval_validation(v, tmp_path):
    path, raw = config_file(tmp_path)
    raw["opd"]["teacher_entropy_interval"] = v
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load_config(path)
