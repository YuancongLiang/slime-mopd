from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slime.observability.rollout_data_utils import (
    flatten_rollout_samples,
    load_debug_rollout_data,
    save_debug_rollout_data,
    subsample_debug_rollout,
    tensorize_rollout_data_for_training,
    validate_rollout_id_annotated,
    validate_rollout_routed_experts_for_replay,
)
from slime.utils.types import Sample

NUM_GPUS = 0


def _args():
    return SimpleNamespace(
        num_layers=6,
        moe_router_topk=2,
        num_experts=16,
        moe_layer_freq=[0, 0, 0, 1, 1, 1],
    )


def test_r3_validation_accepts_dense_zeros_and_complete_moe_routes():
    routes = torch.zeros((4, 6, 2), dtype=torch.uint8)
    routes[:, 3:, 1] = 7
    validate_rollout_routed_experts_for_replay([routes], _args())


def test_r3_validation_rejects_missing_pipeline_layers():
    routes = torch.zeros((4, 6, 2), dtype=torch.uint8)
    routes[:, 3, 1] = 7

    with pytest.raises(ValueError, match=r"all zero.*\[4, 5\]"):
        validate_rollout_routed_experts_for_replay([routes], _args())


def test_r3_validation_rejects_wrong_shape():
    routes = torch.zeros((4, 5, 2), dtype=torch.uint8)

    with pytest.raises(ValueError, match="Invalid rollout routed-experts shape"):
        validate_rollout_routed_experts_for_replay([routes], _args())


def test_r3_validation_rejects_partial_token_routes():
    routes = torch.zeros((4, 6, 2), dtype=torch.uint8)
    routes[:, 3:, 1] = 7
    routes[2, 4] = 0

    with pytest.raises(ValueError, match=r"token/layer pairs.*\(2, 4\)"):
        validate_rollout_routed_experts_for_replay([routes], _args())


def test_r3_validation_rejects_row_mismatch_and_expert_range():
    routes = torch.zeros((4, 6, 2), dtype=torch.int32)
    routes[:, 3:, 1] = 7
    with pytest.raises(ValueError, match=r"rows=4, expected=5"):
        validate_rollout_routed_experts_for_replay([routes], _args(), expected_rows=[5])

    routes[1, 5, 0] = 16
    with pytest.raises(ValueError, match=r"outside \[0, 15\].*16"):
        validate_rollout_routed_experts_for_replay([routes], _args())


def test_tensorize_rollout_data_for_training_normalizes_cpu_tensors():
    readonly_tokens = np.array([1, 2, 3])
    readonly_tokens.flags.writeable = False
    rollout_data = {
        "tokens": [readonly_tokens],
        "loss_masks": [[1, 0]],
        "multimodal_train_inputs": [
            {
                "pixel_values": torch.tensor([1.0], requires_grad=True),
                "metadata": "unchanged",
            }
        ],
        "rollout_mask_sums": [2],
    }

    tensorize_rollout_data_for_training(rollout_data)

    assert rollout_data["tokens"][0].dtype == torch.long
    assert rollout_data["loss_masks"][0].dtype == torch.int
    assert rollout_data["multimodal_train_inputs"][0]["metadata"] == "unchanged"
    assert not rollout_data["multimodal_train_inputs"][0]["pixel_values"].requires_grad
    assert rollout_data["rollout_mask_sums"].dtype == torch.float32


def test_save_and_load_debug_rollout_data_round_trip(tmp_path):
    path_template = str(tmp_path / "rollout_{rollout_id}.pt")
    samples = [
        Sample(index=1, rollout_id=3, prompt="question", response="answer", response_length=1),
    ]

    save_debug_rollout_data(path_template, samples, rollout_id=3, evaluation=False)
    loaded = load_debug_rollout_data(path_template, rollout_id=3)

    assert len(loaded) == 1
    assert loaded[0].index == 1
    assert loaded[0].rollout_id == 3
    assert loaded[0].prompt == "question"
    assert loaded[0].response == "answer"


def test_save_debug_eval_rollout_data_flattens_datasets(tmp_path):
    path_template = str(tmp_path / "rollout_{rollout_id}.pt")
    data = {
        "math": {"samples": [Sample(index=1)]},
        "code": {"samples": [Sample(index=2)]},
    }

    save_debug_rollout_data(path_template, data, rollout_id=4, evaluation=True)

    saved = torch.load(tmp_path / "rollout_eval_4.pt", weights_only=False)
    assert saved["rollout_id"] == 4
    assert [sample["index"] for sample in saved["samples"]] == [1, 2]


@pytest.mark.parametrize("ratio", [True, 0, -0.1, 1.01, float("nan"), float("inf")])
def test_replay_ratio_range(ratio):
    with pytest.raises(ValueError, match="subsample"):
        subsample_debug_rollout([Sample()], ratio)


def test_interleaved_replay_preserves_encounter_order_and_repeated_questions():
    slots = [9, 4, 9, 3, 7, 4, 9, 7, 3]
    samples = [
        Sample(group_index=g, index=i, rollout_id=rid, metadata={"sample_id": "same"})
        for i, (g, rid) in enumerate(zip(slots, [0, 2, 1, 4, 6, 3, 0, 7, 5], strict=True))
    ]
    assert [s.index for s in subsample_debug_rollout(samples, 0.5)] == [0, 2, 4, 6, 7]
    assert [s.index for s in subsample_debug_rollout(samples, 0.75)] == [0, 1, 2, 4, 5, 6, 7]
    assert subsample_debug_rollout(samples, 1.0) == samples
    with pytest.raises(ValueError, match="expected 5"):
        subsample_debug_rollout(samples, 0.5, expected_groups=5)
    samples[6].group_index = 4
    with pytest.raises(ValueError, match="multiple prompt groups"):
        subsample_debug_rollout(samples, 0.5)
    samples[6].group_index = None
    with pytest.raises(ValueError, match="group_index"):
        subsample_debug_rollout(samples, 0.5)


def test_legacy_replay_counts_attempts_before_positional_slots():
    data = [Sample(index=i) for i in [0, 0, 1, 2, 0, 3]]
    assert [s.index for s in subsample_debug_rollout(data, 0.5, n_samples_per_prompt=2)] == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="Incomplete positional"):
        subsample_debug_rollout(data[:-1], 0.5, n_samples_per_prompt=2)
    assert len(subsample_debug_rollout([Sample() for _ in range(4)], 0.1, n_samples_per_prompt=2)) == 2
    with pytest.raises(ValueError, match="rollout_id"):
        subsample_debug_rollout([Sample(metadata={"generation_segment": 0})], 0.5)
    with pytest.raises(ValueError, match="empty"):
        subsample_debug_rollout([], 0.5)
    slots = [Sample(index=i, metadata={"slot": 17 + i % 2}) for i in range(4)]
    assert [s.index for s in subsample_debug_rollout(slots, 0.5)] == [0, 2]


@pytest.mark.parametrize("interactive_first", [False, True])
def test_mixed_rollout_shapes_preserve_order_and_identity(interactive_first):
    ordinary = [Sample(index=0), Sample(index=1)]
    segments = [Sample(index=2, rollout_id=2), Sample(index=2, rollout_id=2)]
    groups = [[segments], ordinary] if interactive_first else [ordinary, [segments]]
    expected = segments + ordinary if interactive_first else ordinary + segments
    validate_rollout_id_annotated(groups)
    assert [id(s) for s in flatten_rollout_samples(groups)] == [id(s) for s in expected]
    assert flatten_rollout_samples([[], [[]]]) == []


@pytest.mark.parametrize("ids", [(None, None), (4, 5)])
def test_mixed_rollout_still_validates_nested_episode_ids(ids):
    # A leading ordinary Sample must not hide nested compact episodes.
    group = [Sample(index=0), [Sample(rollout_id=rid) for rid in ids]]
    with pytest.raises(AssertionError, match="rollout_id"):
        validate_rollout_id_annotated([group])


def test_flatten_rollout_rejects_non_sample_leaves():
    with pytest.raises(TypeError, match="unexpected rollout output node type"):
        flatten_rollout_samples([[Sample()], {"index": 1}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
