"""CPU regression coverage for synchronous student-only MOPD routing replay."""

import base64
import os
from argparse import Namespace
from pathlib import Path

import pytest
import torch
import yaml

from slime.data.batch_builder import BatchBuilder
from slime.opd.config import configure
from slime.opd.routing import check_replay_progress, student_replay
from slime.utils import accelerator, routing_replay
from slime.utils.routing_replay import RoutingReplay, register_routing_replay
from slime.utils.types import Sample

NUM_GPUS = 0


def _args(**changes):
    args = Namespace(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        opd_config=str(Path(__file__).parents[1] / "examples/on_policy_distillation/full-vocab.yaml"),
        bf16=True,
        num_experts=4,
        moe_router_topk=2,
        moe_layer_freq=[1, 0, 1],
        num_layers=3,
        use_routing_replay=False,
        use_rollout_routing_replay=True,
        routing_replay_prefetch_microbatches=1,
        use_dynamic_batch_size=True,
        micro_batch_size=1,
        seq_length=4,
        data_pad_size_multiplier=4,
        sequence_parallel=False,
        allgather_cp=False,
        rollout_top_p=1.0,
        use_rollout_entropy=False,
        custom_megatron_before_log_prob_hook_path=None,
        custom_convert_samples_to_train_data_path=None,
        custom_reward_post_process_path=None,
        reward_key=None,
        advantage_estimator="grpo",
    )
    vars(args).update(changes)
    configure(args)
    return args


def test_routing_config(tmp_path):
    r3 = _args()
    assert r3.use_routing_replay and not r3.compute_advantages_and_returns
    r2 = _args(use_routing_replay=True, use_rollout_routing_replay=False)
    assert not r2.use_rollout_routing_replay and r2.loss_type == "full_vocab_opd"
    assert not _args(num_experts=None, use_rollout_routing_replay=False).use_routing_replay
    with pytest.raises(ValueError, match="MoE student"):
        _args(num_experts=None)
    with pytest.raises(ValueError, match="unfused"):
        _args(moe_router_fusion=True)
    with pytest.raises(ValueError, match="dropless"):
        _args(moe_expert_capacity_factor=1.0)
    config = yaml.safe_load(Path(r3.opd_config).read_text())
    config["opd"]["prefetch_rollouts"] = True
    path = tmp_path / "opd.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="prefetch_rollouts"):
        _args(opd_config=str(path))


def _sample(args, idx):
    sample = Sample(
        index=idx,
        rollout_id=idx,
        tokens=[1, 2, 3],
        response_length=2,
        loss_mask=[1, 1],
        weight_versions=["42"],
        reward=0.0,
        metadata={"domain": "math"},
        opd_target={"teacher_id": "math_rl", "request_id": str(idx)},
    )
    if args.use_rollout_routing_replay:
        # Two prediction rows, with a dense layer between the two MoE layers.
        ids = torch.tensor([[[idx, 2], [0, 0], [3, idx]], [[2, idx], [0, 0], [idx, 3]]], dtype=torch.int32)
        sample._apply_meta_info(args, {"routed_experts": base64.b64encode(ids.numpy().tobytes()).decode()})
    return sample


@pytest.mark.parametrize("bad", ["missing", "shape", "range", "duplicate", "hole", "dtype"])
def test_r3_rejects_bad_capture_before_training(bad):
    args = _args()
    sample = _sample(args, 0)
    routes = sample.rollout_routed_experts
    if bad == "missing":
        sample.rollout_routed_experts = None
    elif bad == "shape":
        sample.rollout_routed_experts = routes[1:]
    elif bad == "range":
        routes[0, 0, 0] = args.num_experts
    elif bad == "duplicate":
        routes[0, 0] = 2
    elif bad == "hole":
        routes[0] = 0
    else:
        sample.rollout_routed_experts = routes.float()
    with pytest.raises(ValueError, match="missing|rows|range|duplicate|integer"):
        BatchBuilder(args).convert([sample])


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv("ENABLE_ROUTING_REPLAY", "1")
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "fallthrough")
    monkeypatch.setattr(RoutingReplay, "all_routing_replays", [])
    monkeypatch.setattr(RoutingReplay, "lazy_resources", [])
    monkeypatch.setattr(routing_replay, "ROUTING_REPLAY", None)
    monkeypatch.setattr(accelerator, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(accelerator, "device", lambda: torch.device("cpu"))

    # No pinned allocator on a CPU-only test worker.
    def unpinned(fn):
        def allocate(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return fn(*args, **kwargs)

        return allocate

    for name in ("empty", "empty_like"):
        monkeypatch.setattr(torch, name, unpinned(getattr(torch, name)))
    yield
    RoutingReplay.clear_all()


def test_rollout_scoped_cleanup_on_errors(replay):
    args = _args()
    routers = [RoutingReplay(), RoutingReplay()]
    resource = Namespace(closed=False, begin_pass=lambda stage: None)
    resource.close = lambda: setattr(resource, "closed", True)

    def fill(*args, **kwargs):
        RoutingReplay.register_lazy_resource(resource)
        for router in routers:
            router.record(torch.tensor([[0, 1]]))

    actor = Namespace(args=args, fill_routing_replay=fill)
    with pytest.raises(RuntimeError, match="expected"):
        with student_replay(actor, [], [1], {}):
            pass  # A disabled or bypassed hook must not silently train.
    assert resource.closed and not RoutingReplay.lazy_resources
    with pytest.raises(RuntimeError, match="teacher failed"):
        with student_replay(actor, [], [1], {}):
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
            raise RuntimeError("teacher failed")
    assert os.environ["ROUTING_REPLAY_STAGE"] == "fallthrough"
    assert all(not r.top_indices_list and not r.forward_index and not r.backward_index for r in routers)
    with pytest.raises(RuntimeError, match="recorded"):
        with student_replay(actor, [], [2], {}):
            pytest.fail("Incomplete routes reached training")
    assert not RoutingReplay.lazy_resources


@pytest.mark.parametrize(
    "mode,recompute", [("r2", "full"), ("r3", "full"), ("disk", "block"), ("disk", "moe_act"), ("r3", None)]
)
def test_student_replay_with_megatron_topk(replay, monkeypatch, tmp_path, mode, recompute):
    """Real MCore top-k, Slime batch ordering and full-vocab KL, CPU instead of distributed execution."""
    pytest.importorskip("megatron.core.transformer.moe.moe_utils")
    from megatron.core import mpu
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
    from torch.utils.checkpoint import checkpoint

    from slime.backends.megatron_utils import model as model_backend
    from slime.backends.megatron_utils.actor import MegatronTrainRayActor
    from slime.backends.megatron_utils.data import get_data_iterator
    from slime.opd.linear_kl import fused_linear_reverse_kl

    args = _args(
        use_routing_replay=True,
        use_rollout_routing_replay=mode != "r2",
        recompute_granularity={"block": "full", "moe_act": "selective"}.get(recompute, recompute),
        recompute_method="block" if recompute == "block" else "uniform",
        recompute_num_layers=1,
        recompute_modules=["moe_act"],
    )
    for name in ("tensor_model_parallel", "pipeline_model_parallel", "context_parallel"):
        monkeypatch.setattr(mpu, f"get_{name}_world_size", lambda: 1)
        monkeypatch.setattr(mpu, f"get_{name}_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda **kwargs: True)
    monkeypatch.setattr(model_backend, "_disable_tqdm_for_non_main_rank", lambda: True)

    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router_replay = None
            register_routing_replay(self)
            self.seen = []

        def forward(self, logits):
            probs, ids = topk_routing_with_score_function(
                logits, topk=2, router_replay=self.router_replay, dense_output=True
            )
            self.seen.append(ids.tolist())
            return (probs * ids.float()).sum(-1)

    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.routers = torch.nn.ModuleList([Router(), Router()])
            self.output_layer = torch.nn.Linear(2, 17, bias=False)
            self.config = Namespace(
                pipeline_model_parallel_size=1,
                virtual_pipeline_model_parallel_size=None,
                pipeline_model_parallel_layout=None,
                num_layers_in_first_pipeline_stage=None,
                num_layers_in_last_pipeline_stage=None,
                account_for_embedding_in_pipeline_split=False,
                account_for_loss_in_pipeline_split=False,
                num_layers=3,
                moe_layer_freq=args.moe_layer_freq,
            )

        def forward(self, input_ids, **kwargs):
            assert not self.training and not torch.is_grad_enabled()
            # Distinct pre-update top-k, deliberately different from the train pass.
            scores = torch.tensor([4.0, 3.0, 0.0, 0.0]).expand(input_ids.numel(), -1)
            h = torch.stack([router(scores) for router in self.routers], -1)
            return self.output_layer(h[:, None], weight=None)[0]

    student = Student()
    actor = Namespace(args=args, model=[student])
    actor.fill_routing_replay = MegatronTrainRayActor.fill_routing_replay.__get__(actor)
    # Simulate Megatron DDP wrapping for fill_routing_replay.
    if mode != "r2":
        actor.model = [Namespace(module=student)]
    samples = [_sample(args, idx) for idx in range(2)]
    if mode == "disk":
        from slime.data.transport import pack_rollout_payload

        args.rollout_data_transport = "straw"
        args.rollout_data_dir = str(tmp_path)
        samples = pack_rollout_payload(samples, args, 0).load()
    data = BatchBuilder(args).convert(samples)
    data["tokens"] = [torch.tensor(s.tokens) for s in samples]
    data["total_lengths"] = [3, 3]
    data["loss_masks"] = [torch.tensor([1, 1])] * 2
    data["micro_batch_indices"] = [[1], [0]]
    iters = get_data_iterator(data)

    def forward_schedule(forward_step_func, data_iterator, model, **kwargs):
        output, callback = forward_step_func(data_iterator[0], model[0])
        assert output.shape == (4, 1, 1)
        return [callback(output)[1]]

    monkeypatch.setattr(model_backend, "get_forward_backward_func", lambda: forward_schedule)
    with student_replay(actor, iters, [1, 1], data):
        assert iters[0].offset == 0
        assert "forward" not in student.output_layer.__dict__
        for step, idx in enumerate((1, 0)):
            logits = torch.tensor([[0.0, 1.0, 3.0, 4.0]] * 4, requires_grad=True)
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
            h = []
            for i, router in enumerate(student.routers):
                rerun = recompute == "full" or (recompute == "block" and i == 0)
                h.append(checkpoint(router, logits, use_reentrant=True) if rerun else router(logits))
                expected = [[idx, 2], [2, idx]] if i == 0 else [[3, idx], [idx, 3]]
                if mode == "r2":
                    expected = router.seen[step][:2]
                    assert all(set(row) == {0, 1} for row in expected)
                assert router.seen[-1][:2] == expected
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
            hidden = torch.stack(h, dim=1)[:2]
            head = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
            kl = fused_linear_reverse_kl(hidden, head, torch.zeros_like(hidden), head, chunk_tokens=1)
            kl.mean().backward()
            assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
            assert logits.grad[:2, 1 - idx if mode != "r2" else 3].abs().sum() == 0
            if recompute in ("full", "block"):
                assert student.routers[0].seen[-1] == student.routers[0].seen[-2]
            check_replay_progress(args, step + 1)
            if mode == "disk":
                source = RoutingReplay.lazy_resources[0].sources[step]
                assert source._cpu_tensor is None and source._future is None
    assert not RoutingReplay.lazy_resources
    assert all(not r.top_indices_list for r in RoutingReplay.all_routing_replays)


def test_bypassed_router_fails_before_optimizer_step(replay, monkeypatch):
    pytest.importorskip("megatron.core.transformer.moe.moe_utils")
    from slime.backends.megatron_utils import model as backend

    args = _args(custom_megatron_before_train_step_hook_path=None, decoder_seq_length=None, ci_test=False)
    for _ in range(2):
        RoutingReplay().record(torch.tensor([[0, 1]]))

    # Simulate a fused path that advanced the data iterator but never used a route.
    def schedule(data_iterator, **kwargs):
        data_iterator[0].offset += 1
        return []

    monkeypatch.setattr(backend, "get_args", lambda: args)
    monkeypatch.setattr(backend, "get_forward_backward_func", lambda: schedule)
    optimizer = Namespace(zero_grad=lambda: None, step=lambda: pytest.fail("Updated without routing replay"))
    model = Namespace(config=Namespace(), zero_grad_buffer=lambda: None)
    with pytest.raises(RuntimeError, match="MOPD router 0 replay"):
        backend.train_one_step(args, 0, 0, [Namespace(offset=0)], [model], optimizer, None, 1, 1)


def test_r2_record_failure_restores_student_and_head(replay, monkeypatch):
    pytest.importorskip("megatron.core.transformer.moe.moe_utils")
    from slime.backends.megatron_utils import model as backend

    student = torch.nn.Module()
    student.output_layer = torch.nn.Linear(2, 7)
    actor = Namespace(args=_args(use_routing_replay=True, use_rollout_routing_replay=False), model=[student])
    routers = [RoutingReplay(), RoutingReplay()]

    def fail(*args):
        student.eval()
        assert os.environ["ROUTING_REPLAY_STAGE"] == "record"
        assert student.output_layer(input_=torch.ones(3, 1, 2))[0].shape == (3, 1, 1)
        routers[0].record(torch.tensor([[0, 1]]))
        raise RuntimeError("record interrupted")

    monkeypatch.setattr(backend, "forward_only", fail)
    with pytest.raises(RuntimeError, match="record interrupted"):
        with student_replay(actor, [], [1], {}):
            pytest.fail("Interrupted record reached training")
    assert student.training and student.output_layer(torch.ones(3, 2)).shape == (3, 7)
    assert os.environ["ROUTING_REPLAY_STAGE"] == "fallthrough"
    assert all(not r.top_indices_list for r in routers)
