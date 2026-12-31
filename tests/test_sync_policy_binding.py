"""Synchronous RL publication, generation and recovery with CPU engine doubles."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
import ray

from slime.data.checkpoint import resolve_checkpoint, save_checkpoint
from slime.utils import http_utils, sync_policy
from slime.utils.types import Sample

NUM_GPUS = 0


def engine(i, version="9"):
    return NS(
        _actor_id=bytes([i]),
        get_url=NS(remote=lambda: f"http://worker-{i}:8000"),
        get_weight_version=NS(remote=lambda: version),
    )


def manager_and_learner(monkeypatch):
    from slime.ray.actor_group import RayTrainGroup
    from slime.ray.rollout import RolloutManager

    monkeypatch.setattr(ray, "get", lambda x, **kwargs: x)
    m = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    m.args = NS(
        sync_policy_binding=True,
        rollout_health_check_timeout=10,
        ci_test=False,
        update_weight_mode="full",
        update_weight_transport="nccl",
        update_weight_start_version=8,
    )
    m.serving = None
    m.training_weight_version = 8
    m.weight_version = None
    m.batch_builder = NS()
    m.data_source = NS()
    m.health_monitoring_resume = lambda: None
    engines = [engine(1), engine(2)]
    m.servers = {"student": NS(update_weights=True, engines=engines, all_engines=engines, num_new_engines=0)}
    actor = RayTrainGroup(m.args, 1, 2, None)
    actor._actor_handlers = [NS(update_weights=NS(remote=lambda: 9)) for _ in engines]
    actor._rollout_manager = NS(weights_published=NS(remote=m.weights_published))
    return m, actor, engines


@pytest.mark.parametrize("case", ["learner", "missing", "version", "duplicate", "unpublished", "unknown", "gap"])
def test_no_admission_on_partial_or_wrong_publication(monkeypatch, case):
    m, actor, engines = manager_and_learner(monkeypatch)
    if case == "learner":
        actor._actor_handlers[0].update_weights.remote = lambda: 8
    elif case == "missing":
        engines[1] = None
    elif case == "version":
        engines[1] = engine(2, "7")
    elif case == "duplicate":
        engines[1] = engines[0]
    elif case == "unpublished":
        m.servers["student"].num_new_engines = 1
    elif case == "unknown":
        engines[1] = engine(2, None)
    elif case == "gap":
        m.training_weight_version = 4
    with pytest.raises(ValueError):
        actor.update_weights()
    assert m.weight_version is None and not hasattr(m.args, "rollout_environment_run_version")


def test_publication_is_independent_of_rollout_number_and_checks_every_boundary(monkeypatch):
    m, actor, engines = manager_and_learner(monkeypatch)
    actor.update_weights()
    assert m.weight_version == 9
    m._generate = lambda *_: "accepted"
    assert m.generate(173) == "accepted"
    with pytest.raises(ValueError, match="Duplicate"):
        actor.update_weights()

    def switch(*_):
        engines[1] = engine(3)
        return "invalid"

    m._generate = switch
    with pytest.raises(ValueError, match="membership"):
        m.generate(174)
    engines[1] = engine(2, "10")
    with pytest.raises(ValueError, match="publication"):
        m.generate(175)


def test_stale_retained_batch_is_not_relabelled_on_recovery(monkeypatch):
    m, actor, _ = manager_and_learner(monkeypatch)
    actor.update_weights()
    m.recovery = NS(batches={13: NS(converted={})}, load_raw=lambda _: [Sample(weight_versions=["8", "9"])])
    with pytest.raises(ValueError, match="publication"):
        m.generate(13)


@pytest.mark.parametrize("bad", [[], ["8", "9"], ["9", "10"], ["x"], [None], [True], "9"])
def test_every_segment_must_use_the_publication(bad):
    with pytest.raises(ValueError):
        sync_policy.validate_histories([["9"], bad], 9, 2)


def test_multiple_requests_and_token_spans_survive_merged_response(monkeypatch):
    from slime.rollout.sglang_progress import restore_generation_versions

    url = "http://student/generate"
    spans = [dict(start=0, end=1, version=8), dict(start=1, end=2, version=9)]
    output = dict(meta_info=dict(weight_versions=spans, weight_version="9", completion_tokens=2))
    reply = dict(meta_info=dict(weight_version="9", completion_tokens=1))
    monkeypatch.setattr(http_utils, "_dispatch_post", AsyncMock(side_effect=[output, reply, reply]))
    histories = []
    token = http_utils.sync_student_requests.set(({url}, histories))
    try:
        asyncio.run(http_utils.post(url, {}))
        asyncio.run(http_utils.post(url, {}))
        asyncio.run(http_utils.post("http://teacher/generate", {}))
    finally:
        http_utils.sync_student_requests.reset(token)
    assert histories == [["8", "9"], ["9"]]
    result = Sample(weight_versions=["9"])
    restore_generation_versions(result, histories)
    with pytest.raises(ValueError, match="publication"):
        sync_policy.validate_histories([result.weight_versions], 9, 1)
    sample = Sample()
    sample.append_response_tokens(
        NS(sync_policy_binding=True), tokens=[3, 4], log_probs=[-1, -1], meta_info=output["meta_info"]
    )
    assert sample.weight_versions == ["8", "9"]


@pytest.mark.parametrize("key", ["partial_rollout", "debug_train_only", "load_debug_rollout_data"])
def test_incompatible_modes_are_explicit(key):
    with pytest.raises(ValueError):
        sync_policy.validate_config(NS(sync_policy_binding=True, **{key: True}))
    with pytest.raises(ValueError, match="asynchronous"):
        sync_policy.validate_config(NS(sync_policy_binding=True, rollout_function_path="fully_async_rollout.generate"))


def test_object_store_checkpoint_preserves_actual_publication_and_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr(ray, "get", lambda x: x)
    args = NS(
        save=str(tmp_path),
        load=str(tmp_path),
        rollout_data_transport="object-store",
        sync_policy_binding=True,
        debug_train_only=False,
        debug_rollout_only=False,
        release_train=False,
        use_critic=False,
        no_save_rng=False,
        no_save_optim=False,
        num_rollout=30,
    )
    events = []

    def model(step, force_sync):
        assert force_sync
        events.append("model")
        root = tmp_path / f"iter_{step:07d}"
        root.mkdir()
        (root / "common.pt").write_bytes(b"state")
        (tmp_path / "latest_checkpointed_iteration.txt").write_text(str(step))

    def cursor(step):
        events.append("cursor")
        (tmp_path / "rollout").mkdir()
        (tmp_path / "rollout" / f"global_dataset_state_dict_{step}.pt").write_bytes(b"cursor")

    manager = NS(save=NS(remote=cursor), checkpoint_policy_version=NS(remote=lambda: 45))
    save_checkpoint(args, 13, NS(save_model=model), None, manager, actor_trains=True)
    assert events == ["model", "cursor"]
    restored, _ = resolve_checkpoint(args)
    assert (restored.ckpt_step, restored.start_rollout_id, restored.update_weight_start_version) == (13, 14, 45)
    for field, value in (("lr", 1e-4), ("reset_optimizer_states", True), ("prompt_data", "other.jsonl")):
        with pytest.raises(ValueError, match=field):
            resolve_checkpoint(NS(**vars(args), **{field: value}))
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.unlink()
    with pytest.raises(ValueError, match="tracker"):
        resolve_checkpoint(args)
    tracker.write_text("13")
    (tmp_path / "rollout" / "global_dataset_state_dict_13.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checkpoint or cursor"):
        resolve_checkpoint(args)


def test_straw_requires_actual_policy_and_intact_source(tmp_path):
    from slime.data.checkpoint import commit_checkpoint

    root = tmp_path / "parent"
    model = root / "iter_0000003"
    model.mkdir(parents=True)
    (model / "weights.pt").write_bytes(b"model")
    cursor = root / "rollout"
    cursor.mkdir()
    for name in ("queue_state", "builder_state"):
        (cursor / f"{name}_3.json").write_text("{}")
    args = NS(
        save=str(root), rollout_data_dir=str(tmp_path / "pool"), rollout_queue_run_id="test", sync_policy_binding=True
    )
    with pytest.raises(ValueError, match="weight version"):
        commit_checkpoint(args, 3, model_args=[args], weight_version=None)
    commit_checkpoint(args, 3, model_args=[args], weight_version=71)
    resume = NS(
        rollout_data_transport="straw",
        load=str(root),
        save=str(tmp_path / "out"),
        rollout_data_dir=None,
        rollout_queue_run_id="test",
        ckpt_step=3,
        start_rollout_id=None,
        sync_policy_binding=True,
    )
    restored, _ = resolve_checkpoint(resume)
    assert restored.update_weight_start_version == 71 and restored.start_rollout_id == 4
    for field, value in (
        ("min_lr", 1e-6),
        ("optimizer", "sgd"),
        ("rollout_seed", 31),
        ("rollout_temperature", 0.5),
        ("rewards_normalization", False),
    ):
        with pytest.raises(ValueError, match=field):
            resolve_checkpoint(NS(**vars(resume), **{field: value}))
    with pytest.raises(ValueError, match="destination"):
        resolve_checkpoint(NS(**(vars(resume) | {"save": None})))
    (cursor / "queue_state_3.json").write_text("[]")
    with pytest.raises(ValueError, match="verified publication"):
        resolve_checkpoint(resume)


@pytest.fixture
def sync_restart(tmp_path):
    from slime.data.checkpoint import _save_sync_boundary

    (tmp_path / "rollout").mkdir()
    (tmp_path / "rollout/global_dataset_state_dict_4.pt").write_bytes(b"input")
    (tmp_path / "iter_0000004").mkdir()
    (tmp_path / "iter_0000004/common.pt").write_bytes(b"weights")
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("4")
    (tmp_path / "prompts.jsonl").write_text("one")
    args = NS(
        save=str(tmp_path),
        sync_policy_binding=True,
        no_save_rng=False,
        no_save_optim=False,
        rollout_data_transport="object-store",
        prompt_data=f"{tmp_path}/prompts.jsonl@[0:1]",
        apply_chat_template_kwargs={"enable_thinking": True, "tools": ["x"]},
        eps_clip=0.15,
        eps_clip_high=None,
        eps_clip_c=3.0,
        lr=1e-5,
        rollout_temperature=1.0,
        rewards_normalization=True,
        rollout_top_p=1.0,
        grpo_std_normalization=True,
        n_samples_per_prompt=2,
    )
    _save_sync_boundary(args, 4, 38)
    args.load = args.save
    return args


@pytest.mark.parametrize(
    "key,value",
    [
        ("eps_clip", 0.2),
        ("eps_clip_high", 0.2),
        ("eps_clip_c", None),
        ("rollout_temperature", 0.5),
        ("rollout_top_p", 0.95),
        ("rollout_top_k", 42),
        ("rollout_max_response_len", 32),
        ("apply_chat_template_kwargs", {"tools": ["x"], "enable_thinking": 1}),
        ("rewards_normalization", False),
        ("grpo_std_normalization", False),
        ("normalize_advantages", True),
        ("pg_loss_type", "reinforce"),
        ("calculate_per_token_loss", True),
        ("dynamic_sampling_filter_path", "x.filter"),
        ("custom_advantage_function_path", "x.fn"),
        ("use_rollout_routing_replay", True),
    ],
)
def test_sync_restart_rejects_objective_and_sampler_drift(sync_restart, key, value):
    setattr(sync_restart, key, value)
    with pytest.raises(ValueError, match=key):
        resolve_checkpoint(sync_restart)


def test_sync_effective_defaults_and_in_place_dataset_edit(sync_restart, tmp_path):
    sync_restart.eps_clip_high = 0.15
    sync_restart.pg_loss_type = "ppo"
    sync_restart.apply_chat_template_kwargs = {"tools": ["x"], "enable_thinking": True}
    sync_restart.attempt_end_step = 12
    resolved, _ = resolve_checkpoint(sync_restart)
    assert resolved.start_rollout_id == 5 and not hasattr(resolved, "_sync_resume_exception")
    (tmp_path / "prompts.jsonl").write_text("two")
    with pytest.raises(ValueError, match="prompt_data_sha256"):
        resolve_checkpoint(sync_restart)


def test_explicit_sync_changes_are_narrow_and_recorded(sync_restart, tmp_path):
    from slime.data.checkpoint import _sync_manifest_fields

    sync_restart.rollout_temperature = 0.7
    sync_restart.sync_resume_allow_changes = ["rollout_temperature"]
    restored, _ = resolve_checkpoint(sync_restart)
    manifest = _sync_manifest_fields(restored)
    assert manifest["sync_resume_exception"]["changes"] == {"rollout_temperature": {"from": 1.0, "to": 0.7}}
    assert manifest["sync_configuration"]["rollout_temperature"] == 0.7
    assert restored.update_weight_start_version == 38
    sync_restart.rewards_normalization = False
    with pytest.raises(ValueError, match="rewards_normalization"):
        resolve_checkpoint(sync_restart)
    sync_restart.sync_resume_allow_changes = ["lr"]
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_checkpoint(sync_restart)
    sync_restart.sync_resume_allow_changes = ["rollout_temperature", "rewards_normalization"]
    (tmp_path / "rollout/global_dataset_state_dict_4.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cursor"):
        resolve_checkpoint(sync_restart)


def test_legacy_sync_migration_keeps_every_old_check(sync_restart, tmp_path):
    from slime.data.checkpoint import _legacy_sync_configuration, _sync_manifest_fields

    path = tmp_path / "rollout/sync_policy_4.json"
    state = json.loads(path.read_text())
    state["sync_configuration"] = _legacy_sync_configuration(sync_restart)
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="allow-legacy-sync-checkpoint"):
        resolve_checkpoint(sync_restart)
    sync_restart.allow_legacy_sync_checkpoint = True
    restored, _ = resolve_checkpoint(sync_restart)
    assert _sync_manifest_fields(restored)["sync_resume_exception"] == {"legacy": True}
    assert restored._sync_resume_configuration["schema"] == 2
    sync_restart.lr *= 2
    with pytest.raises(ValueError, match="lr"):
        resolve_checkpoint(sync_restart)


def test_straw_sync_wal_before_first_checkpoint_does_not_mix_policies(tmp_path):
    args = NS(
        sync_policy_binding=True,
        save=str(tmp_path),
        rollout_data_transport="straw",
        rollout_data_dir=None,
        eps_clip=0.1,
    )
    _, plan = resolve_checkpoint(args)
    (tmp_path / "rollout").mkdir()
    plan.session["pool"] = str(tmp_path / "storage")
    (tmp_path / "rollout/session.json").write_text(json.dumps(plan.session))
    assert resolve_checkpoint(args)[1].mode == "resume"
    args.eps_clip = 0.2
    args.sync_resume_allow_changes = ["eps_clip", "eps_clip_high"]
    with pytest.raises(ValueError, match="Straw WAL"):
        resolve_checkpoint(args)
