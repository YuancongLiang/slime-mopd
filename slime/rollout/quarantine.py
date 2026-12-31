"""Explicit draw-level admission for synchronous interactive rollouts."""

import json
from pathlib import Path

from slime.rollout.retry import invalid_reason


def validate_quarantine(args):
    if not getattr(args, "quarantine_failed_attempts", False):
        return
    if (
        not args.allow_partial_rollout_groups
        or not args.allow_short_rollout_step
        or args.n_samples_per_prompt < 2
        or args.rollout_data_transport != "object-store"
        or args.use_opd
        or args.group_rm
        or args.partial_rollout
        or args.rollout_function_path != "slime.rollout.sglang_rollout.generate_rollout"
        or args.rollout_sample_filter_path
        or args.rollout_all_samples_process_path
        or not args.sync_policy_binding
        or args.advantage_estimator not in ("grpo", "gspo")
    ):
        raise ValueError(
            "Quarantine needs synchronous GRPO/GSPO object-store groups, K>=2, --sync-policy-binding, "
            "--allow-partial-rollout-groups and --allow-short-rollout-step, without batch hooks or group RM"
        )


def isolate(args, group):
    kept, failed, draws = [], [], []
    slot = None
    for position, attempt in enumerate(group):
        segments = attempt if isinstance(attempt, list) else [attempt]
        reason = None if segments else "empty_attempt"
        row = dict(draw=position, segments=len(segments))
        for sample in segments:
            if slot is None:
                slot = sample.group_index
            if slot is None or sample.group_index != slot:
                raise ValueError("Quarantine requires an unambiguous original prompt slot")
            meta = sample.metadata or {}
            rid = sample.rollout_id if sample.rollout_id is not None else sample.index
            draw = meta.get("attempt", position)
            if row.setdefault("id", rid) != rid or row.setdefault("attempt", draw) != draw:
                raise ValueError("Mixed attempts within one draw")
            if not reason:
                reason = invalid_reason(sample, args.reward_key)
                score = sample.reward
                if args.reward_key and isinstance(score, dict):
                    score = score.get(args.reward_key)
                if not reason and (meta.get("reward_valid", True) is not True or score is None):
                    reason = "invalid_verdict"
                if reason:
                    row["evidence"] = meta.get("rollout_record")
        if reason:
            failed.append(dict(row, reason=reason))
        else:
            kept.append(attempt)
            draws.append(row)
    return kept, dict(slot=slot, requested=len(group), actual=len(kept), valid=draws, failed=failed)


def bind_group(group, receipt, replacements):
    receipt = dict(receipt, replaces=list(replacements))
    for attempt, draw in zip(group, receipt["valid"], strict=True):
        for sample in attempt if isinstance(attempt, list) else [attempt]:
            sample.metadata = dict(sample.metadata or {}, admission=receipt, original_draw=draw["draw"])


def validate_receipts(samples, k, expected):
    receipts, observed = {}, {}
    for sample in samples:
        slot = sample.group_index
        meta = sample.metadata or {}
        receipt = meta.get("admission")
        if (
            not receipt
            or receipt["slot"] != slot
            or receipt["requested"] != k
            or receipts.setdefault(slot, receipt) != receipt
        ):
            raise ValueError("Missing or contradictory admission record")
        rid = sample.rollout_id if sample.rollout_id is not None else sample.index
        key = (slot, meta["original_draw"], rid)
        observed[key] = observed.get(key, 0) + 1
    if len(receipts) != expected:
        raise ValueError("Incomplete prompt admission plan")
    declared = {}
    for slot, receipt in receipts.items():
        valid = receipt["valid"]
        if (
            len(valid) != receipt["actual"]
            or len(valid) < 2
            or sorted(d["draw"] for d in valid + receipt["failed"]) != list(range(k))
            or any(not d.get("reason") for d in receipt["failed"])
        ):
            raise ValueError("Inconsistent attempted and effective K")
        for draw in valid:
            declared[slot, draw["draw"], draw["id"]] = draw["segments"]
    if declared != observed:
        raise ValueError("Training segments differ from admitted draws")
    return list(receipts.values())


def checkpoint_receipts(args, step, receipts=None):
    from slime.data.publication import write_atomic

    saving = receipts is not None
    path = Path(args.save if saving else args.load) / "rollout" / f"admission_{step}.json"
    if saving:
        write_atomic(path, dict(step=step, groups=receipts))
        return
    state = json.loads(path.read_text())
    if state["step"] != step or len(state["groups"]) != args.rollout_batch_size:
        raise ValueError("Invalid checkpoint admission boundary")
    for receipt in state["groups"]:
        if (
            receipt["requested"] != args.n_samples_per_prompt
            or len(receipt["valid"]) != receipt["actual"]
            or receipt["actual"] + len(receipt["failed"]) != receipt["requested"]
        ):
            raise ValueError("Invalid checkpoint admission counts")
