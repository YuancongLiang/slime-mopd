import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slime.data.attempts import attempt_key
from slime.data.tensor import TensorRef, materialize_tensor_refs
from slime.utils.routed_experts import validate_routed_experts_value
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

_ROLLOUT_DATA_TENSOR_DTYPES = {
    "tokens": torch.long,
    "loss_masks": torch.int,
    "rollout_log_probs": torch.float32,
    "rollout_topk_token_ids": torch.int32,
    "rollout_topk_log_probs": torch.float32,
    "rollout_top_p_token_ids": torch.int32,
    "rollout_top_p_token_offsets": torch.int32,
    "rollout_top_p_log_probs": torch.float32,
    "teacher_log_probs": torch.float32,
    "rollout_routed_experts": None,
}


def _cpu_tensor(value, dtype: torch.dtype | None = None) -> torch.Tensor:
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    tensor = torch.as_tensor(value, dtype=dtype) if dtype is not None else torch.as_tensor(value)
    return tensor.detach().cpu().contiguous()


def tensorize_rollout_data_for_training(rollout_data: dict[str, Any]) -> None:
    for key, dtype in _ROLLOUT_DATA_TENSOR_DTYPES.items():
        if key in rollout_data:
            rollout_data[key] = [
                value if isinstance(value, TensorRef) else _cpu_tensor(value, dtype=dtype)
                for value in rollout_data[key]
            ]

    if "multimodal_train_inputs" in rollout_data:
        rollout_data["multimodal_train_inputs"] = [
            (
                {
                    key: _cpu_tensor(value) if isinstance(value, (np.ndarray, torch.Tensor)) else value
                    for key, value in mm_dict.items()
                }
                if mm_dict is not None
                else None
            )
            for mm_dict in rollout_data["multimodal_train_inputs"]
        ]

    if "rollout_mask_sums" in rollout_data:
        rollout_data["rollout_mask_sums"] = _cpu_tensor(
            rollout_data["rollout_mask_sums"],
            dtype=torch.float32,
        )


def validate_rollout_routed_experts_for_replay(
    routed_experts: list[torch.Tensor | TensorRef],
    args,
    expected_rows: list[int] | None = None,
) -> None:
    """Reject incomplete PP routing captures before R3 consumes them."""
    if not routed_experts:
        raise ValueError("R3 is enabled but no rollout routed-experts tensors were returned.")

    for sample_idx, experts in enumerate(routed_experts):
        validate_routed_experts_value(
            experts,
            args,
            sample_index=sample_idx,
            expected_rows=None if expected_rows is None else expected_rows[sample_idx],
        )


def validate_rollout_id_annotated(node, depth=0):
    """Walk the rollout function's nested output and validate ``rollout_id`` only
    when a compact / subagent pattern is detected.

    "Compact" = the rollout function wraps multiple training samples from one
    rollout execution into a ``list[Sample]``. In slime's convention the
    default rollout shape is ``list[list[Sample]]`` (depth-2: prompt × rollout)
    so its leaf ``list[Sample]`` lands at depth 1 and we skip validation,
    preserving backward compatibility. A compact rollout adds a third level:
    ``list[list[list[Sample]]]`` (prompt × rollout × samples-from-one-rollout),
    so the leaf ``list[Sample]`` lands at depth ≥ 2. At that point we require
    every sibling to carry a non-None ``rollout_id`` and to share the same
    value, so the loss reducer counts the rollout once instead of N times.
    """
    if isinstance(node, Sample):
        return
    assert isinstance(node, list), f"unexpected rollout output node type: {type(node).__name__}"
    if node and all(isinstance(item, Sample) for item in node):
        if depth >= 2 and len(node) > 1:
            rids = [sample.rollout_id for sample in node]
            missing = [i for i, rollout_id in enumerate(rids) if rollout_id is None]
            assert not missing, (
                f"Compact rollout returned {len(node)} samples but rollout_id is unset on "
                f"positions {missing}. Set Sample.rollout_id on every sibling so the loss "
                "reducer can aggregate them as one rollout instead of N."
            )
            assert len(set(rids)) == 1, f"Sibling samples from one compact rollout must share rollout_id; got {rids}."
        return
    for item in node:
        validate_rollout_id_annotated(item, depth + 1)


def flatten_rollout_samples(node) -> list[Sample]:
    """Flatten mixed ordinary Samples and per-episode segment lists in order."""
    if isinstance(node, Sample):
        return [node]
    if not isinstance(node, list):
        raise TypeError(f"unexpected rollout output node type: {type(node).__name__}")
    return [sample for item in node for sample in flatten_rollout_samples(item)]


def _subsample_size(count, ratio):
    if isinstance(ratio, bool) or not 0 < ratio <= 1:
        raise ValueError("--load-debug-rollout-data-subsample must be in (0, 1]")
    if count <= 0:
        raise ValueError("Cannot subsample an empty rollout")
    return max(1, int(count * ratio))


def configure_debug_subsample(args):
    """Align admission, reward hooks and the training schedule to the selected prompt plan."""
    ratio = getattr(args, "load_debug_rollout_data_subsample", None)
    if ratio is None:
        return
    if not args.load_debug_rollout_data:
        raise ValueError("--load-debug-rollout-data-subsample requires --load-debug-rollout-data")
    original = args.rollout_batch_size
    selected = _subsample_size(original, ratio)
    args._debug_source_groups = original
    args.rollout_batch_size = selected
    # Preserve the usual one-step plan. An explicitly smaller optimizer
    # batch still uses the configured short-step / divisibility policy.
    steps = getattr(args, "num_steps_per_rollout", None) or 1
    if args.global_batch_size is not None and args.global_batch_size * steps == original * args.n_samples_per_prompt:
        args.global_batch_size = selected * args.n_samples_per_prompt // steps
    logger.info("Debug replay selected %d of %d prompt groups", selected, original)


def subsample_debug_rollout(samples, ratio, *, n_samples_per_prompt=1, expected_groups=None):
    """Select whole prompt slots from both ends, preserving physical order and original IDs."""
    if type(n_samples_per_prompt) is not int or n_samples_per_prompt < 1:
        raise ValueError("Debug replay requires a positive n_samples_per_prompt")
    explicit = any(s.group_index is not None for s in samples)
    slots = any("slot" in (s.metadata or {}) for s in samples)
    by_attempt, positions = {}, {}
    for i, sample in enumerate(samples):
        key = attempt_key(sample, i)
        meta = sample.metadata or {}
        if key[0] == "position" and ("generation_segment" in meta or "episode_segments" in meta):
            raise ValueError("Segmented replay requires rollout_id or index")
        if explicit or slots:
            slot = sample.group_index if explicit else meta.get("slot")
            if slot is None or meta.get("slot", slot) != slot:
                raise ValueError("Missing or conflicting group_index/slot in debug replay")
        else:
            # Legacy flat archives have K consecutive attempts per prompt.
            # Several rows of a compact attempt must consume just one draw.
            slot = by_attempt.get(key, len(by_attempt) // n_samples_per_prompt)
        if by_attempt.setdefault(key, slot) != slot:
            raise ValueError(f"Rollout {key[1]} spans multiple prompt groups in debug replay")
        positions.setdefault(slot, []).append(i)
    if not explicit and not slots and len(by_attempt) % n_samples_per_prompt:
        raise ValueError("Incomplete positional prompt group in debug replay")
    if expected_groups is not None and len(positions) != expected_groups:
        raise ValueError(f"Debug replay expected {expected_groups} original prompt groups, got {len(positions)}")
    count = _subsample_size(len(positions), ratio)
    groups = list(positions)
    chosen = groups[: (count + 1) // 2] + groups[len(groups) - count // 2 :]
    keep = {i for group in chosen for i in positions[group]}
    result = [s for i, s in enumerate(samples) if i in keep]
    if slots and not explicit:
        # Promote legacy slot metadata for admission without editing the archive.
        result = [copy.copy(s) for s in result]
        for sample in result:
            sample.group_index = sample.metadata["slot"]
    logger.info("Replaying %d/%d prompt groups and %d/%d segments", count, len(groups), len(keep), len(samples))
    return result


def load_debug_rollout_data(
    path_template, *, rollout_id: int, subsample_ratio=None, n_samples_per_prompt=1, expected_groups=None
) -> list[Sample]:
    path = str(Path(path_template.format(rollout_id=rollout_id)).expanduser())
    if path.endswith(".straw.json"):
        from slime.data.archive import RolloutArchive

        with RolloutArchive(path) as archive:
            data = archive.load_samples()
    else:
        data = torch.load(path, weights_only=False)["samples"]
        data = [Sample.from_dict(sample) for sample in data]
    if subsample_ratio is not None:
        data = subsample_debug_rollout(
            data, subsample_ratio, n_samples_per_prompt=n_samples_per_prompt, expected_groups=expected_groups
        )
    return data


def save_debug_rollout_data(
    path_template, data, *, rollout_id: int, evaluation: bool, args=None, reference=None
) -> None:
    if path_template is None:
        return

    path = Path(path_template.format(rollout_id=("eval_" if evaluation else "") + str(rollout_id)))
    logger.info(f"Save debug rollout data to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    if str(path).endswith(".straw.json"):
        from slime.data.archive import RolloutArchive

        samples = [sample for info in data.values() for sample in info["samples"]] if evaluation else data
        RolloutArchive.save(
            path, samples, rollout_id=rollout_id, evaluation=evaluation, args=args, reference=reference
        )
        return

    if evaluation:
        samples = [sample.to_dict() for info in data.values() for sample in info["samples"]]
    else:
        samples = [sample.to_dict() for sample in data]

    for sample in samples:
        sample.pop("_queue_original_input", None)
    dump_data = {"rollout_id": rollout_id, "samples": samples}
    torch.save(materialize_tensor_refs(dump_data), path)
