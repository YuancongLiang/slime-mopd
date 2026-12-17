"""Actor-only R3 agreement, including ordered replay, selection bias and CP/SP padding."""

import json
import os
from argparse import Namespace
from contextlib import nullcontext

import pytest
import torch

from slime.data.batch_builder import BatchBuilder
from slime.utils import accelerator, routing_replay
from slime.utils.routing_agreement import RoutingAgreement, prepare_buckets
from slime.utils.routing_replay import RoutingReplay, register_routing_replay
from slime.utils.types import Sample

NUM_GPUS = 0


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setenv("ENABLE_ROUTING_REPLAY", "1")
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "fallthrough")
    monkeypatch.setattr(RoutingReplay, "all_routing_replays", [])
    monkeypatch.setattr(routing_replay, "ROUTING_REPLAY", None)
    monkeypatch.setattr(accelerator, "current_device", lambda: torch.device("cpu"))
    for name in ("empty", "empty_like"):
        allocate = getattr(torch, name)

        def unpinned(*args, fn=allocate, **kwargs):
            kwargs.pop("pin_memory", None)
            return fn(*args, **kwargs)

        monkeypatch.setattr(torch, name, unpinned)


def _args(**kwargs):
    defaults = dict(num_layers=3, sequence_parallel=False, allgather_cp=False, data_pad_size_multiplier=4)
    return Namespace(**(defaults | kwargs))


def _layout(monkeypatch, tp=1, rank=0, cp=1, cp_rank=0):
    mpu = pytest.importorskip("megatron.core").mpu
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: rank, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank)


@pytest.mark.parametrize("estimator", ["grpo", "gspo"])
def test_rl_versions_only_for_sampled_rollouts(estimator):
    args = _args(
        use_opd=False,
        use_rollout_routing_replay=True,
        routing_agreement_interval=3,
        advantage_estimator=estimator,
        rewards_normalization=False,
        custom_convert_samples_to_train_data_path=None,
        custom_reward_post_process_path=None,
        reward_key=None,
        num_experts=4,
        moe_router_topk=1,
    )
    builder = BatchBuilder(args)
    sample = Sample(index=0, tokens=[1, 2], response_length=1, reward=0.0, loss_mask=[0], weight_versions=["7"])
    builder.rollout_id = 1
    assert "weight_versions" not in builder.convert([sample])
    builder.rollout_id = 3
    data = builder.convert([sample])
    assert data["weight_versions"] == [["7"]] and data["routing_capture_present"] == [False]
    args.routing_agreement_interval = 0
    assert "weight_versions" not in builder.convert([sample])


@pytest.mark.parametrize("allgather", [True, False])
def test_sp_slices_after_cp_and_tail_padding(cpu, monkeypatch, allgather):
    # A = [1,1,1,2,2,tail], B = [7,7,8,8,tail]. CP zigzag pads
    # each to eight. Allgather CP instead pads the concatenated stream.
    args = _args(sequence_parallel=True, allgather_cp=allgather)
    batch = dict(
        unconcat_tokens=[torch.arange(6), torch.arange(5)],
        response_lengths=[3, 3],
        weight_versions=[["8"], ["8", "2"]],
    )
    expected = (
        [[1, 1, 1, 2, 2, 0, 7, 7], [8, 8, 0, 0, 0, 0, 0, 0]]
        if allgather
        else [[1, 1, 0, 0, 7, 7, 0, 0], [1, 2, 2, 0, 8, 8, 0, 0]]
    )
    for cp_rank in range(2):
        for rank in range(2):
            _layout(monkeypatch, tp=2, rank=rank, cp=2, cp_rank=cp_rank)
            assert prepare_buckets(args, batch, 8).tolist() == expected[cp_rank][rank * 4 : rank * 4 + 4]


def test_age_unknown_and_absent_capture(cpu, monkeypatch):
    _layout(monkeypatch)
    batch = dict(
        unconcat_tokens=[torch.arange(3)] * 7,
        response_lengths=[2] * 7,
        weight_versions=[["5", "4"], ["3"], ["1"], [], ["6"], ["invalid"], ["5"]],
        routing_capture_present=[True] * 6 + [False],
    )
    expected = [3, 4, 0, 5, 6, 0, 7, 8, 0] + [9, 10, 0] * 3 + [0] * 6
    assert prepare_buckets(_args(), batch, 5).tolist() == expected
    _layout(monkeypatch, tp=2, rank=1)
    collector = RoutingAgreement(_args(), 5, "cpu")
    collector.prepare(batch)
    assert collector.buckets is None


@pytest.mark.parametrize("pre", [True, False])
def test_softmax_means_worst_and_jsonl(tmp_path, pre):
    args = _args(save=str(tmp_path))
    collector = RoutingAgreement(args, 5, "cpu")
    router = Namespace(layer_number=1, score_function="softmax", config=Namespace(moe_router_pre_softmax=pre))
    # Two real rows, an all-zero capture hole, and a packed pad.
    collector.buckets = torch.tensor([1, 2, 1, 0])
    weights = torch.tensor([[0.5, 0.3, 0.15, 0.05]] * 4)
    scores = weights if pre else weights.log() - 500
    natural = torch.tensor([[0, 1]] * 4)
    replay = torch.tensor([[1, 0], [0, 2], [0, 0], [2, 3]])
    collector.observe(router, scores, natural, replay, scores.gather(1, replay))
    router.layer_number = 3
    replay[:2] = torch.tensor([2, 3])
    collector.observe(router, scores, natural, replay, scores.gather(1, replay))
    report = collector.report(6, 13)
    groups = json.loads((tmp_path / "routing_agreement.jsonl").read_text())["groups"]
    first = groups["all"]["layers"]["1"]
    assert first["tokens"] == 2 and first["overlap"] == 0.75 and first["exact_match"] == 0.5
    assert first["gate_mass_ratio"] == pytest.approx((1 + 0.65 / 0.8) / 2, abs=1e-5)
    assert groups["age_0/prompt"]["layers"]["1"]["exact_match"] == 1
    assert groups["response"]["layers"]["1"]["overlap"] == 0.5
    assert report["train/routing_agreement/overlap"] == 0.375
    assert report["train/routing_agreement/exact_match"] == 0.25
    assert report["train/routing_agreement/gate_mass_ratio_worst"] == pytest.approx(0.25, abs=1e-5)
    assert report["train/routing_agreement/overlap_worst_layer"] == 3
    assert "2" not in groups["all"]["layers"]


def test_group_bias_checkpoint_bitwise_and_replay_only(cpu, monkeypatch):
    from torch.utils.checkpoint import checkpoint

    topk = pytest.importorskip("megatron.core.transformer.moe.moe_utils").topk_routing_with_score_function
    _layout(monkeypatch)

    class Router(torch.nn.Module):
        layer_number = 1
        score_function = "sigmoid"
        router_replay = None
        expert_bias = torch.tensor([0.0, 0.45, 0.0, 0.0])

        def forward(self, logits):
            probs, ids = topk(
                logits,
                2,
                num_groups=2,
                group_topk=1,
                score_function="sigmoid",
                expert_bias=self.expert_bias,
                router_replay=self.router_replay,
                dense_output=True,
            )
            return probs * (ids.float() + 1)

    router = Router()
    register_routing_replay(router)
    # Group scores are 1.45 and 1.40 after bias. Ungrouped top-k would
    # choose {0,2}. Without bias the selected group would be {2,3}.
    original = routing_replay._compute_topk_for_current_router
    calls = []

    def track(*args, **kwargs):
        calls.append((torch.is_grad_enabled(), kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(routing_replay, "_compute_topk_for_current_router", track)
    collector = RoutingAgreement(_args(), 0, "cpu")
    results = []
    for enabled in (False, True):
        router.routing_replay.clear()
        replay = torch.tensor([[0, 2], [1, 0], [2, 3], [2, 3]], dtype=torch.int32)
        router.routing_replay.record(replay)
        logits = torch.logit(torch.tensor([[0.9, 0.1, 0.75, 0.65]] * 4)).requires_grad_()
        # Old logprob pass outside the measured training scope.
        os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
        router(logits)
        RoutingReplay.clear_all_forward()
        with collector.activate() if enabled else nullcontext():
            if enabled:
                collector.prepare(
                    dict(unconcat_tokens=[torch.arange(3)], response_lengths=[2], weight_versions=[["0"]])
                )
            output = checkpoint(router, logits, use_reentrant=True)
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
            loss = output.square().sum()
            loss.backward()
            results.append((output, loss, logits.grad))
        RoutingReplay.assert_all_consumed()
        assert RoutingReplay.agreement is None
    for left, right in zip(*results, strict=True):
        assert torch.equal(left, right)
    assert calls == [(False, {"num_groups": 2, "group_topk": 1})]
    assert collector.totals[0, 1].tolist() == pytest.approx([1, 0.5, 0, 1.65])
    assert collector.totals[0, 2].tolist() == pytest.approx([1, 1, 1, 1])
    assert not collector.totals.requires_grad
    with pytest.raises(RuntimeError, match="interrupted"), collector.activate():
        raise RuntimeError("interrupted")
    assert RoutingReplay.agreement is None
