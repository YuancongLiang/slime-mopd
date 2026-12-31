"""CPU regressions for admission, logical attempt metrics and training reduction."""

from contextlib import ExitStack, closing
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from slime.data.attempts import record_segment_count
from slime.data.batch_builder import BatchBuilder
from slime.observability import train_metric_utils
from slime.utils.data import process_rollout_data
from slime.utils.ppo_utils import compute_policy_loss
from slime.utils.types import Sample

NUM_GPUS = 0


def builder(**kwargs):
    args = dict(
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        global_batch_size=4,
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=False,
        reward_key=None,
        use_rollout_logprobs=True,
        log_passrate=True,
        micro_batch_size=1,
        use_dynamic_batch_size=True,
        balance_by_flops=False,
        balance_data=False,
        max_tokens_per_gpu=5,
        rollout_data_transport="object-store",
        rollout_queue_run_id="attempts",
    )
    b = BatchBuilder(NS(**(args | kwargs)))
    b.train_parallel_config = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    return b


def row(slot, rid, score, seg=0, count=1, mask=(1,)):
    return Sample(
        group_index=slot,
        rollout_id=rid,
        index=rid,
        reward=score,
        status=Sample.Status.COMPLETED,
        response_length=len(mask),
        tokens=[10] + [5] * len(mask),
        loss_mask=list(mask),
        rollout_log_probs=[-0.5] * len(mask),
        weight_versions=["18"],
        metadata=dict(
            slot=slot,
            attempt=rid % 2 + 1,
            sample_id="same-question",
            score_rollout_id=rid,
            generation_segment=seg,
            episode_segments=count,
            run_id="train",
        ),
    )


def rows():
    return [row(2, 0, 1, 1, 2, (1, 1)), row(4, 2, 1), row(4, 3, 0), row(2, 1, 0), row(2, 0, 1, 0, 2, (1, 0))]


@pytest.mark.parametrize("suffix,transport", [("pt", "object-store"), ("straw.json", "straw")])
@pytest.mark.parametrize("ratio", [0.1, 0.5])
def test_debug_replay_keeps_the_whole_slot_through_training(tmp_path, monkeypatch, suffix, transport, ratio):
    import ray
    from megatron.core import mpu

    from slime.observability.rollout_data_utils import configure_debug_subsample, save_debug_rollout_data
    from slime.ray.rollout import RolloutManager

    template = str(tmp_path / f"rollout_{{rollout_id}}.{suffix}")
    b = builder(
        rollout_data_transport=transport,
        rollout_data_dir=str(tmp_path / "pool"),
        load_debug_rollout_data=template,
        load_debug_rollout_data_subsample=ratio,
        ci_test=False,
        log_multi_turn=False,
        log_correct_samples=False,
    )
    samples = [row(12 + i // 2, i, 1 - i % 2, j, n) for i, n in enumerate((3, 1, 1, 3)) for j in range(n)]
    samples[2].status = Sample.Status.TRUNCATED
    save_debug_rollout_data(template, samples, rollout_id=3, evaluation=False, args=b.args)
    configure_debug_subsample(b.args)
    assert (b.args.rollout_batch_size, b.args.global_batch_size) == (1, 2)
    monkeypatch.setattr(ray, "put", lambda value: value)
    monkeypatch.setattr(ray, "get", lambda value: value)
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args, manager.batch_builder = b.args, b
    b.rollout_id = 3
    with ExitStack() as stack:
        if transport == "straw":
            from slime.data.queue_data_source import RolloutQueueController
            from slime.data.transport import load_rollout_samples

            controller = stack.enter_context(closing(RolloutQueueController(b.args)))
            methods = ("begin_collection", "complete", "batch", "plan_batch", "ready_batch", "finish_batch")
            manager.controller = b.controller = NS(**{k: NS(remote=getattr(controller, k)) for k in methods})
        data, _ = manager._get_rollout_data(3)
        assert [s.rollout_id for s in data] == [0, 0, 0, 1]
        if transport == "straw":
            assert [s.rollout_id for s in load_rollout_samples(b.raw_ref)] == [0, 0, 0, 1]
        assert b.begin(data) is None
        converted = b.convert(data)
        assert converted["rollout_mask_sums"] == [3, 3, 3, 1]
        assert converted["rewards"] == [0.5, 0.5, 0.5, -0.5]
        assert converted["passrate_metrics"]["pass@1"] == 0.5
        assert converted["passrate_metrics"]["pass@2"] == 1
        refs = b.split_by_dp(converted)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
        monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda: True, raising=False)
        monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
        monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda **kw: 2, raising=False)
        captured = []
        monkeypatch.setattr(
            train_metric_utils,
            "gather_log_data",
            lambda name, args, step, metrics: captured.append(metrics) if name == "rollout" else None,
        )
        for rank in range(2):
            batch = process_rollout_data(refs, rank, 2)
            assert 0 in batch["rollout_ids"]  # The same successful attempt spans both DP ranks.
            train_metric_utils.log_rollout_data(3, b.args, batch)
            assert captured[rank]["raw_reward"] == captured[rank]["truncated"] == 0.5
            assert captured[rank]["rewards"] == 0
            assert captured[rank]["response_lengths"] == 2
        assert sum(d["segment/raw_reward"][0] for d in captured) == 3
        assert sum(d["segment/raw_reward"][1] for d in captured) == 4
        b.training_completed(3)


@pytest.mark.parametrize("transport", ["object-store", "straw"])
def test_shuffled_slots_split_by_dp_and_replayed_once(tmp_path, monkeypatch, transport):
    import ray

    b = builder(rollout_data_dir=str(tmp_path), rollout_data_transport=transport)
    samples = rows()
    samples[2].status = Sample.Status.TRUNCATED
    data = b.convert(samples)
    assert data["rollout_mask_sums"] == [3, 1, 1, 1, 3]
    assert data["rewards"] == [0.5, 0.5, -0.5, -0.5, 0.5]
    expected = data["passrate_metrics"]
    assert expected["slots"] == 2 and expected["scored_attempts"] == 4
    assert expected["pass@1"] == 0.5 and expected["pass@2"] == expected["question_pass@2"] == 1
    monkeypatch.setattr(ray, "put", lambda value: value)
    monkeypatch.setattr(ray, "get", lambda value: value)
    refs = b.split_by_dp(data)
    used = []
    for rank in range(2):
        batch = process_rollout_data(refs, rank, 2)
        used.extend(batch["partition"])
        assert batch["passrate_metrics"] == expected
        assert batch["local_raw_reward"] == [data["raw_reward"][i] for i in batch["partition"]]
    assert sorted(used) == list(range(5))
    from megatron.core import mpu

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    log = Mock()
    monkeypatch.setattr(train_metric_utils, "gather_log_data", log)
    train_metric_utils.log_passrate(9, b.args, batch)
    log.assert_called_once_with("passrate", b.args, 9, expected)


@pytest.mark.parametrize(
    "error",
    [
        "lost_tail",
        "duplicate",
        "missing_count",
        "wrong_slot",
        "wrong_episode",
        "wrong_score",
        "wrong_sample",
        "bad_mask",
        "bad_length",
        "nan_lp",
        "pending",
        "incomplete_group",
        "misbound_receipt",
        "conflict",
        "retry",
        "missing_score",
        "bad_run",
        "same_draw",
    ],
)
@pytest.mark.parametrize("hook", ["custom_reward_post_process_func", "custom_convert_samples_to_train_data_func"])
def test_invalid_attempt_fails_before_hooks(error, hook):
    b, data = builder(), rows()
    s = data[0]
    if error == "lost_tail":
        data.pop(0)
    elif error == "duplicate":
        data[-1] = deepcopy(s)
    elif error == "missing_count":
        del s.metadata["episode_segments"]
    elif error == "wrong_slot":
        s.metadata["slot"] = 4
    elif error == "wrong_episode":
        s.metadata["score_rollout_id"] = 3
    elif error == "wrong_score":
        s.reward = 0.5
    elif error == "wrong_sample":
        s.metadata["sample_id"] = "unrelated"
    elif error == "bad_mask":
        s.loss_mask = [1, 2]
    elif error == "bad_length":
        s.rollout_log_probs = [-1]
    elif error == "nan_lp":
        s.rollout_log_probs[-1] = float("nan")
    elif error == "pending":
        s.status = Sample.Status.PENDING
    elif error == "incomplete_group":
        data.pop(1)
    elif error in ("misbound_receipt", "conflict"):
        receipt = score_receipt()
        s.metadata["score_receipts"] = [receipt, dict(receipt, slot=4 if error == "misbound_receipt" else 2, score=0)]
    elif error == "retry":
        s.metadata["reward_valid"] = False
    elif error == "missing_score":
        data[1].reward = None
    elif error == "bad_run":
        data[1].metadata["run_id"] = "stale"
    elif error == "same_draw":
        data[2].metadata["attempt"] = data[1].metadata["attempt"]
    check = Mock(side_effect=AssertionError("invalid attempt reached a hook"))
    setattr(b, hook, check)
    with pytest.raises(ValueError):
        b.convert(data)
    check.assert_not_called()


def score_receipt():
    return dict(run_id="train", slot=2, attempt=1, sample_id="same-question", rollout_id=0, score=1, valid=True)


def test_scheduled_metrics_omit_a_dropped_attempt():
    from slime.observability.metric_utils import scheduled_attempt_metrics

    data = dict(
        rollout_ids=[4, 5, 4, 6], raw_reward=[1, 0, 1, 1], response_lengths=[10, 20, 30, 90], truncated=[0, 0, 0, 1]
    )
    metrics = scheduled_attempt_metrics(data, [[1, 2], [0]])
    assert metrics == {"raw_reward": 0.5, "response_lengths": 30, "truncated": 0}


def test_missing_entire_slot_and_partial_version_history():
    with pytest.raises(ValueError, match="prompt plan"):
        builder().convert([s for s in rows() if s.group_index == 2])
    samples = rows()
    samples[0].weight_versions = []
    with pytest.raises(ValueError, match="segment weight version"):
        builder().convert(samples)


def test_hook_cannot_change_only_one_segment_or_emit_nan():
    for bad in (2.0, float("nan")):
        b = builder()
        b.custom_reward_post_process_func = lambda args, data, bad=bad: (
            [s.reward for s in data],
            [bad] + [1.0] * (len(data) - 1),
        )
        with pytest.raises(ValueError, match="inconsistent segments|non-finite"):
            b.convert(rows())


def test_retransmission_partial_credit_and_partial_group_coverage():
    data = rows()
    receipt = score_receipt()
    data[0].metadata["score_receipts"] = [receipt, deepcopy(receipt)]
    data[1].metadata["raw_reward"] = 0.75
    data.pop(2)
    output = builder(allow_partial_rollout_groups=True).convert(data)
    metrics = output["passrate_metrics"]
    assert metrics["scored_attempts"] == 3 and metrics["partial_scores"] == 1
    assert metrics["pass@1"] == 0.25
    assert metrics["coverage@2"] == 0.5 and metrics["pass@2"] == 1
    assert output["rewards"][1] == 0


def test_mopd_diagnostic_gap_keeps_actions_and_reports_coverage():
    data = rows()
    for sample in data:
        sample.opd_target = {"teacher_id": "a"}
    data[2].metadata["reward_valid"] = False
    data[2].reward = None
    output = builder(use_opd=True, opd_objective="full_vocab_reverse_kl").convert(data)
    assert output["loss_masks"][2] == [1]
    assert output["passrate_metrics"]["missing_verdicts"] == 1
    assert output["passrate_metrics"]["coverage@2"] == 0.5


def test_count_is_sealed_before_filters_and_gspo_requires_explicit_scope():
    data = rows()
    for s in (data[0], data[-1]):
        del s.metadata["episode_segments"]
    record_segment_count([data[-1], data[0]])
    assert data[0].metadata["episode_segments"] == 2
    with pytest.raises(ValueError, match="GSPO"):
        builder(advantage_estimator="gspo").convert(data)
    converted = builder(advantage_estimator="gspo", gspo_ratio_scope="segment").convert(data)
    with pytest.raises(ValueError, match="GSPO"):
        builder(advantage_estimator="gspo").replay_converted(converted, None)
    with pytest.raises(ValueError, match="Incomplete rollout"):
        builder().convert(data[1:])


def test_grpo_split_and_unsplit_gradients():
    from slime.backends.megatron_utils import cp_utils

    def grad(parts):
        batch = builder(rollout_batch_size=1).convert([*parts, row(2, 1, 0)])
        x = torch.tensor([0.1, -0.1, 0.4, 0.9, 0.05], requires_grad=True)
        total = 0
        for i, kl in enumerate(x.split(batch["response_lengths"])):
            pg, _ = compute_policy_loss(kl, torch.full_like(kl, batch["rewards"][i]), 0.2, 0.28)
            reducer = cp_utils.get_sum_of_sample_mean(
                [len(kl) + 1],
                [len(kl)],
                [torch.tensor(batch["loss_masks"][i])],
                [torch.tensor(batch["rollout_mask_sums"][i])],
            )
            total = total + reducer(pg) / 2
        return torch.autograd.grad(total, x)[0]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cp_utils.mpu, "get_context_parallel_world_size", lambda: 1)
        whole = grad([row(2, 0, 1, mask=(1, 0, 1, 1))])
        split = grad([row(2, 0, 1, 0, 2, (1, 0)), row(2, 0, 1, 1, 2, (1, 1))])
    torch.testing.assert_close(split, whole, atol=0, rtol=0)
