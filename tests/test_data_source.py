"""Prompt group boundaries, shuffling and checkpoint recovery on CPU."""

import json
from types import SimpleNamespace

import pytest

from slime.data.data_source import RolloutDataSource, RolloutDataSourceWithBuffer
from slime.data.rewind import restore_dataset_cursor
from slime.utils.data import Dataset

NUM_GPUS = 0


def make_source(path, shuffle, *, buffered=False):
    args = SimpleNamespace(prompt_data=None, rollout_shuffle=shuffle, n_samples_per_prompt=2, buffer_filter_path=None)
    source = RolloutDataSourceWithBuffer(args) if buffered else RolloutDataSource(args)
    source.dataset = Dataset(str(path), None, None, None, prompt_key="prompt", seed=15)
    if shuffle:
        source.dataset.shuffle(0)
    return source


@pytest.fixture
def prompts(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(99)))
    return path


def ids(groups):
    return [[(s.prompt, s.index, s.group_index) for s in group] for group in groups]


@pytest.mark.parametrize("batch", [32, 99, 128, 256])
@pytest.mark.parametrize("shuffle", [False, True])
def test_cross_epoch(prompts, batch, shuffle):
    source = make_source(prompts, shuffle)
    reference = make_source(prompts, shuffle)
    for step in range(1, 7):
        groups = source.get_samples(batch)
        assert len(groups) == batch
        assert ids(groups) == ids([reference.get_samples(1)[0] for _ in range(batch)])
        epoch, last = divmod(step * batch - 1, 99)
        assert (source.epoch_id, source.sample_offset) == (epoch, last + 1)
        assert source.state_dict() == reference.state_dict()
        restored = make_source(prompts, shuffle)
        restored.load_state_dict(source.state_dict())
        source = restored


def test_empty_dataset_does_not_advance(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    source = make_source(path, False)
    initial = source.state_dict()
    assert source.get_samples(256) == []
    assert source.state_dict() == initial


def test_buffered_groups_do_not_advance_fresh_cursor(prompts, tmp_path):
    source = make_source(prompts, True, buffered=True)
    reference = make_source(prompts, True)
    previous = source.get_samples(99)
    reference.get_samples(99)
    source.add_samples(previous[-2:])
    source.args.save = tmp_path
    source.save(7)
    restored = make_source(prompts, True, buffered=True)
    restored.args.load = tmp_path
    restored.load(7)
    assert restored.get_samples(0) == []
    assert restored.sample_offset == 99 and restored.get_buffer_length() == 2
    groups = restored.get_samples(256)
    assert ids(groups) == ids(previous[-2:] + [reference.get_samples(1)[0] for _ in range(254)])
    assert restored.sample_group_index == 99 + 254
    assert restored.get_buffer_length() == 0


@pytest.mark.parametrize("queue", [False, True])
@pytest.mark.parametrize(("epoch", "offset", "issued"), [(1, 157, 198), (4, 116, 495)])
def test_legacy_short_read_resumes_at_first_unseen_group(prompts, queue, epoch, offset, issued, caplog):
    # Legacy requests of 256 once or 128 four times exhausted the second slice.
    source = make_source(prompts, True)
    reference = make_source(prompts, True)
    for _ in range(issued):
        reference.get_samples(1)
    state = dict(epoch_id=epoch, sample_offset=offset, sample_group_index=issued, sample_index=2 * issued, metadata={})
    if queue:
        effective = restore_dataset_cursor(source, state, shuffle=True)
        assert effective["sample_offset"] == 99
    else:
        source.load_state_dict(state)
    assert "Repairing legacy dataset cursor" in caplog.text
    assert state["sample_offset"] == offset
    assert source.state_dict() == reference.state_dict()
    assert ids(source.get_samples(256)) == ids([reference.get_samples(1)[0] for _ in range(256)])


@pytest.mark.parametrize("queue", [False, True])
def test_ambiguous_overflow_does_not_move_cursor(prompts, queue):
    source = make_source(prompts, True)
    source.get_samples(3)
    state = source.state_dict()
    broken = dict(state, epoch_id=1, sample_offset=157, sample_group_index=197)
    with pytest.raises(ValueError, match="offset exceeds"):
        if queue:
            restore_dataset_cursor(source, broken, shuffle=True)
        else:
            source.load_state_dict(broken)
    assert source.state_dict() == state


def test_weighted_cursor_is_an_absolute_draw_count(prompts):
    from slime.opd.sampling import DomainSampler

    def weighted():
        source = make_source(prompts, True)
        for sample in source.dataset.samples:
            sample.metadata["domain"] = "a" if int(sample.prompt) % 2 else "b"
        config = {
            "domain_key": "domain",
            "domains": {"a": {"sampling_weight": 1}, "b": {"sampling_weight": 2}},
            "sampling_fingerprint": "test",
        }
        source.opd_sampler = DomainSampler(source.dataset.samples, config, seed=15)
        return source

    source = weighted()
    assert len(source.get_samples(256)) == 256
    state = source.state_dict()
    restored = weighted()
    restored.load_state_dict(state)
    queued = weighted()
    restore_dataset_cursor(queued, state, shuffle=True)
    assert source.sample_offset == restored.sample_offset == queued.sample_offset == 256
    assert ids(source.get_samples(128)) == ids(restored.get_samples(128)) == ids(queued.get_samples(128))


@pytest.mark.parametrize(("size", "batch", "steps"), [(99, 128, 1), (99, 256, 1), (99, 99, 1), (99, 32, 3), (0, 32, 0)])
def test_epoch_schedule_allows_one_batch_to_span_the_dataset(size, batch, steps):
    from slime.ray.rollout import RolloutManager

    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.data_source = range(size)
    manager.args = SimpleNamespace(rollout_batch_size=batch)
    assert manager.get_num_rollout_per_epoch() == steps


def test_async_static_empty_dataset_stops_polling(tmp_path, monkeypatch):
    import asyncio

    import slime.rollout.fully_async_rollout as rollout

    path = tmp_path / "empty.jsonl"
    path.write_text("")
    source = make_source(path, True, buffered=True)
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    worker = rollout.AsyncRolloutWorker(source.args, source)
    worker.running = True
    with pytest.raises(ValueError, match="dataset is empty"):
        asyncio.run(asyncio.wait_for(worker._loop(), timeout=2))
