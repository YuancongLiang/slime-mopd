import json
from types import SimpleNamespace as Args

import pytest

from slime.data.publication import Publisher, attempt_end, verify_snapshot
from slime.observability.update_journal import UpdateJournal, rollout_statistics
from slime.rollout.quarantine import bind_group, checkpoint_receipts, isolate, validate_receipts
from slime.utils.actor_layout import actor_world_size, parse_actor_layout, rank_layout, writer_layout
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.types import Sample


def test_nonuniform_rank_and_ipc_layout():
    spec = parse_actor_layout("10.0.0.2=2,10.0.0.1=1")
    assert actor_world_size(Args(actor_node_gpus=spec)) == 3
    assert actor_world_size(Args(actor_num_nodes=2, actor_num_gpus_per_node=2)) == 4
    gpu_ids = [("10.0.0.1", 1), ("10.0.0.2", 5), ("10.0.0.2", 4)]
    assert [i for i, _, _ in rank_layout(spec, gpu_ids)] == [2, 1, 0]
    assert writer_layout(spec, 3, 2) == (2, 1, True, [0, 2])
    with pytest.raises(ValueError, match="assignment"):
        rank_layout(parse_actor_layout("10.0.0.2=1,10.0.0.1=2"), gpu_ids)
    with pytest.raises(ValueError, match="IPC"):
        rank_layout(spec, gpu_ids, 2)
    spec["10.0.0.1"] = 2
    assert len(rank_layout(spec, gpu_ids + [("10.0.0.1", 0)], 2)) == 4
    with pytest.raises(ValueError, match="IPC"):
        rank_layout(spec, gpu_ids + [("10.0.0.1", 4)], 2)
    with pytest.raises(ValueError):
        parse_actor_layout("10.0.0.2=2,10.0.0.2=1")


def test_logical_batch_denominators_after_split():
    args = Args(
        allow_short_rollout_step=True,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=80,
        balance_by_flops=False,
        balance_data=True,
        hidden_size=16,
        num_attention_heads=2,
        num_query_groups=2,
        vocab_size=32,
        ffn_hidden_size=64,
        num_experts=None,
        num_layers=2,
        kv_channels=8,
    )
    cfg = dict(dp_size=3, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    rids = [0, 1, 2, 3, 4, 4, 5]
    lengths = [4, 3, 9, 6, 10, 14, 6]
    parts, mbs, counts, sizes = build_dp_schedule(args, cfg, lengths, global_batch_size=4, rollout_indices=rids)
    assert sizes == [4, 2]
    assert counts == [1, 1]
    assert sorted(i for part in parts for i in part) == list(range(7))
    stats = rollout_statistics(
        dict(total_lengths=lengths, response_lengths=[2] * 7, weight_versions=[["3"]] * 4 + [["2", "3"], [], ["2"]]),
        parts,
        mbs,
        counts,
    )
    assert stats[1] == dict(
        segments=3, total_tokens=30, response_tokens=6, policy_versions=["2", "3"], unknown_versions=1
    )
    *_, shifted = build_dp_schedule(args, cfg, lengths[:-1], global_batch_size=4, rollout_indices=rids[:-1])
    assert shifted == [3, 2]
    with pytest.raises(ValueError, match="too few"):
        build_dp_schedule(args, cfg, lengths[:-2], global_batch_size=4, rollout_indices=rids[:-2])


def test_quarantine_preserves_whole_draws_and_evidence(tmp_path):
    args = Args(reward_key=None, save=tmp_path, load=tmp_path, n_samples_per_prompt=3, rollout_batch_size=1)

    def sample(i, **kw):
        return Sample(index=i, group_index=7, rollout_id=i, reward=0.0, status=Sample.Status.TRUNCATED, metadata=kw)

    kept, receipt = isolate(args, [[sample(1), sample(1, rollout_error="tool")], sample(2), [sample(3), sample(3)]])
    assert receipt["failed"][0]["reason"] == "tool"
    assert receipt["actual"] == 2
    bind_group(kept, receipt, [{"slot": 4}])
    samples = [kept[0], *kept[1]]
    receipts = validate_receipts(samples, 3, 1)
    assert receipts[0]["replaces"] == [{"slot": 4}]
    assert [s.metadata["original_draw"] for s in samples] == [1, 2, 2]
    with pytest.raises(ValueError, match="segments"):
        validate_receipts(samples[:-1], 3, 1)
    checkpoint_receipts(args, 3, receipts)
    checkpoint_receipts(args, 3)
    args.n_samples_per_prompt += 1
    with pytest.raises(ValueError):
        checkpoint_receipts(args, 3)


def test_update_journal_replay_skip_resume(tmp_path):
    args = Args(
        start_rollout_id=0,
        update_metrics_dir=tmp_path / "journal",
        save=tmp_path,
        load=tmp_path,
        num_rollout=50,
        attempt_end_step=1,
    )
    assert attempt_end(args) == 1 and args.num_rollout == 50

    def event(before, batch):
        return dict(
            before=before,
            after=before + batch,
            applied=bool(batch),
            applied_lr=[0.1, 0.2] if batch else [],
            batch_size=batch or 5,
            train={"grad": 1 if batch else float("nan")},
        )

    records = [{"_update_records": [event(0, 5), event(5, 0), event(5, 3)]}]
    for t in [1, 2]:
        j = UpdateJournal(args)
        j.record(0, records, rollout_s=t)
    row = json.loads((args.update_metrics_dir / "rollout_0000000.json").read_text())
    assert row["perf"]["rollout_s"] == 1
    assert [e["update"] for e in row["events"]] == [1, None, 2]
    assert row["events"][1]["train"]["grad"] is None
    j.checkpoint(args, 0)
    args.start_rollout_id = 1
    with pytest.raises(ValueError):
        attempt_end(args)
    restored = UpdateJournal(args)
    restored.record(1, [{"_update_records": [event(8, 2)]}])
    assert restored.successes == 3 and restored.samples == 10
    with pytest.raises(ValueError, match="clock"):
        restored.record(2, [{"_update_records": [event(9, 2)]}])


def test_atomic_publication_failure_and_corruption(tmp_path, monkeypatch):
    from slime.data import publication

    src, dst = tmp_path / "nvme", tmp_path / "nfs"
    args = Args(save=src, checkpoint_publish_dir=dst)
    (src / "rollout").mkdir(parents=True)

    def prepare(i):
        (src / f"iter_{i:07d}").mkdir()
        (src / f"iter_{i:07d}/shard").write_bytes(b"model")
        (src / f"rollout/global_dataset_state_dict_{i}.pt").write_bytes(b"cursor")
        (src / "latest_checkpointed_iteration.txt").write_text(str(i))

    prepare(0)
    with Publisher(args) as publisher:
        publisher.submit(0)
    assert verify_snapshot(dst / "step_0000000") == 0
    prepare(1)
    with monkeypatch.context() as patch:
        patch.setattr(publication, "_digest", lambda _: "corrupt")
        with pytest.raises(IOError), Publisher(args) as publisher:
            publisher.submit(1)
    assert json.loads((dst / "latest.json").read_text())["step"] == 0
    assert not (dst / "step_0000001").exists() and not list(dst.glob(".stage*"))
    (dst / "step_0000000/iter_0000000/shard").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        verify_snapshot(dst / "step_0000000")


def test_single_tracker_call_per_success(monkeypatch, tmp_path):
    from slime.observability import logging_utils

    args = Args(use_wandb=True, use_tensorboard=False, update_metrics_dir=tmp_path, start_rollout_id=0)
    log = []
    monkeypatch.setattr(logging_utils.wandb, "log", log.append)
    with logging_utils.collect_update_metrics() as summary:
        logging_utils.log(args, {"rollout/step": 10, "perf/wait": 3}, step_key="rollout/step")
        logging_utils.log(args, {"train/step": 0}, step_key="train/step")
    assert not log
    updates = [
        dict(
            before=start,
            after=start + size,
            applied=bool(size),
            batch_size=size or 1,
            train={"train/loss": 1},
            elapsed_s=2,
            applied_lr=[0.1, 0.2],
        )
        for start, size in [(0, 2), (2, 0), (2, 3)]
    ]
    for _ in range(2):
        UpdateJournal(args).record(0, [{"_summary": summary, "_update_records": updates}], rollout_s=2)
    assert [x["train/step"] for x in log] == [1, 2]
    assert log[-1]["rollout/step"] == 2 and log[-1]["train/skipped_updates"] == 1
    assert log[-1]["train/lr-pg_1"] == 0.2 and log[-1]["perf/wait"] == 3


def test_distributed_checkpoint_extent_check(tmp_path):
    import torch
    import torch.distributed.checkpoint as dcp

    from slime.data.publication import _validate_distcp

    dcp.save({"model": torch.rand(3, 4)}, checkpoint_id=tmp_path)
    _validate_distcp(tmp_path)
    shard = next(tmp_path.glob("*.distcp"))
    shard.write_bytes(shard.read_bytes()[:10])
    with pytest.raises(ValueError, match="truncated"):
        _validate_distcp(tmp_path)


def test_stop_without_regular_save_interval(tmp_path):
    from slime.data.publication import validate_attempt

    args = Args(
        num_rollout=100,
        start_rollout_id=10,
        attempt_end_step=12,
        save=tmp_path,
        save_interval=None,
        debug_rollout_only=False,
    )
    validate_attempt(args)
    assert args.save_interval == 12 and attempt_end(args) == 12 and args.num_rollout == 100
    args.checkpoint_publish_interval = 15
    with pytest.raises(ValueError, match="interval"):
        validate_attempt(args)
