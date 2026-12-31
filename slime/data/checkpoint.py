"""Commit and validate model/source boundaries for in-place Straw recovery."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from straw.protocol import RecordSetRef


# Only scalar policy choices can be changed while retaining the source cursor,
# model, optimizer, scheduler and RNG. Never waive a missing or unknown field.
_SYNC_FORK_FIELDS = {
    "eps_clip", "eps_clip_high", "eps_clip_c", "value_clip", "clip_grad",
    "rollout_temperature", "rollout_top_p", "rollout_top_k",
    "rewards_normalization", "grpo_std_normalization", "normalize_advantages",
    "entropy_coef", "kl_loss_coef", "tis_clip", "tis_clip_low",
}


def _legacy_sync_configuration(args):
    """The original binding, needed to verify old manifests during an explicit migration."""
    keys = (
        "rollout_batch_size",
        "global_batch_size",
        "num_steps_per_rollout",
        "advantage_estimator",
        "gspo_ratio_scope",
        "reward_key",
        "custom_reward_post_process_path",
        "custom_convert_samples_to_train_data_path",
        "optimizer",
        "use_stateless_adam",
        "reset_optimizer_states",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "weight_decay",
        "lr",
        "min_lr",
        "lr_decay_style",
        "lr_decay_iters",
        "lr_warmup_iters",
        "lr_warmup_fraction",
        "override_opt_param_scheduler",
        "use_checkpoint_opt_param_scheduler",
        "use_precision_aware_optimizer",
        "exp_avg_dtype",
        "exp_avg_sq_dtype",
    )
    values = {**_initial_configuration(args), **{key: getattr(args, key, None) for key in keys}}
    for key in ("allow_short_rollout_step", "policy_head_chunk_tokens", "quarantine_failed_attempts"):
        if getattr(args, key, None):
            values[key] = getattr(args, key)
    if getattr(args, "rollout_length_pools", False):
        for key in ("rollout_length_pools", "rollout_pool_reserve_tokens", "rollout_backup_delay_s",
                    "rollout_repeat_count", "rollout_repeat_period"):
            values[key] = getattr(args, key)
    # Normalize dtype objects, paths and sequences exactly as the manifest will store them.
    return json.loads(json.dumps(values, default=str))


def _sync_configuration(args):
    """Freeze policy, sampler, input and scheduler settings before Megatron mutates args."""
    from slime.utils.ppo_utils import get_pg_loss_type

    keys = _SYNC_FORK_FIELDS | {
        "loss_type", "custom_loss_function_path", "calculate_per_token_loss",
        "compute_advantages_and_returns", "custom_advantage_function_path",
        "custom_pg_loss_reducer_function_path", "gamma", "lambd", "num_critic_only_steps",
        "kl_coef", "kl_loss_type", "use_kl_loss", "use_unbiased_kl", "ref_update_interval", "ref_ckpt_step",
        "use_rollout_logprobs", "use_rollout_routing_replay", "use_tis", "custom_tis_function_path",
        "custom_megatron_before_log_prob_hook_path", "custom_megatron_before_train_step_hook_path",
        "only_train_params_name_list", "freeze_params_name_list", "enable_mtp_training", "mtp_loss_scaling_factor",
        "use_score_centering", "score_centering_top_k", "use_opsm", "opsm_delta",
        "use_opd", "opd_objective", "opd_type", "opd_teacher_load", "opd_kl_coef",
        "apply_chat_template_kwargs", "multimodal_keys", "data_source_path", "tokenizer_model", "tokenizer_type",
        "rollout_max_prompt_len", "rollout_max_context_len", "rollout_max_response_len", "rollout_stop",
        "rollout_stop_token_ids", "rollout_skip_special_tokens", "over_sampling_batch_size",
        "dynamic_sampling_filter_path", "rollout_sample_hook_path", "rollout_sample_filter_path",
        "rollout_all_samples_process_path", "sglang_enable_deterministic_inference",
        "allow_partial_rollout_groups", "allow_rollout_tail_drop", "rm_type", "group_rm",
        "seed", "num_rollout", "num_epoch", "lr_warmup_init", "lr_wsd_decay_iters",
        "start_weight_decay", "end_weight_decay", "weight_decay_incr_style",
    }
    values = _legacy_sync_configuration(args)
    values.update({key: getattr(args, key, None) for key in keys})
    values.update(schema=2, pg_loss_type=get_pg_loss_type(args))
    # Compare effective defaults, including those resolved after checkpoint selection.
    if values["eps_clip_high"] is None:
        values["eps_clip_high"] = values["eps_clip"]
    if values["n_samples_per_prompt"] == 1:
        values["grpo_std_normalization"] = False
    if values["over_sampling_batch_size"] is None:
        values["over_sampling_batch_size"] = values["rollout_batch_size"]
    if values["rollout_max_prompt_len"] is None and values["rollout_max_context_len"] is not None:
        values["rollout_max_prompt_len"] = values["rollout_max_context_len"] - 1

    # A path alone does not detect an in-place replacement. Keep arbitrary
    # plugin/role configuration contents out of the published manifest.
    extras = {k: getattr(args, k) for k in getattr(args, "_sync_custom_keys", ()) if k not in values}
    for name, obj in (("custom_config", extras), ("rm_url", getattr(args, "rm_url", None))):
        encoded = json.dumps(obj, sort_keys=True, default=str, allow_nan=False).encode()
        values[f"{name}_sha256"] = hashlib.sha256(encoded).hexdigest()
    for name in ("prompt_data", "megatron_config_path", "opd_domain_config"):
        path = getattr(args, name, None)
        if path and name == "prompt_data":
            from slime.utils.data import _parse_generalized_path

            path, _ = _parse_generalized_path(str(path))
        digest = None
        if path and Path(path).is_file():
            with open(path, "rb") as stream:
                checksum = hashlib.sha256()
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    checksum.update(chunk)
                digest = checksum.hexdigest()
        values[f"{name}_sha256"] = digest
    return json.loads(json.dumps(values, default=str, allow_nan=False))


def _changed_fields(current, saved):
    # Python compares True == 1, including inside chat template kwargs.
    return sorted(
        key
        for key in current.keys() | saved.keys()
        if key not in current
        or key not in saved
        or json.dumps(current[key], sort_keys=True) != json.dumps(saved[key], sort_keys=True)
    )


def _verify_sync_configuration(args, state):
    saved = state.get("sync_configuration")
    current = args._sync_resume_configuration
    if not isinstance(saved, dict):
        raise ValueError("Missing synchronous training configuration")
    if "schema" not in saved:
        if not getattr(args, "allow_legacy_sync_checkpoint", False):
            raise ValueError(
                "Legacy synchronous checkpoint lacks policy and sampling settings. "
                "Audit the original launch arguments before using --allow-legacy-sync-checkpoint."
            )
        current = _legacy_sync_configuration(args)
        logging.getLogger(__name__).warning("Migrating legacy synchronous checkpoint with unverified policy settings")
        args._sync_resume_exception = {"legacy": True}
    changed = _changed_fields(current, saved)
    if not changed:
        return
    allowed = set(getattr(args, "sync_resume_allow_changes", None) or ())
    if saved.get("schema") != 2 or not set(changed) <= allowed <= _SYNC_FORK_FIELDS or saved.keys() != current.keys():
        raise ValueError(f"Synchronous restart changes training configuration: {', '.join(changed)}")
    changes = {k: {"from": saved[k], "to": current[k]} for k in changed}
    logging.getLogger(__name__).warning("Starting a modified synchronous run with explicit changes %s", changes)
    args._sync_resume_exception = {"changes": changes}


def _sync_manifest_fields(args):
    fields = {"sync_configuration": getattr(args, "_sync_resume_configuration", None) or _sync_configuration(args)}
    if exception := getattr(args, "_sync_resume_exception", None):
        fields["sync_resume_exception"] = exception
    return fields


def _sync_checkpoint_files(root, step):
    """Bind the publication to the model shards and the exact data-source cursor."""
    directory = root / f"iter_{step:07d}"
    payloads = [p for p in directory.rglob("*") if p.is_file()]
    if not payloads:
        raise ValueError(f"Missing synchronous model checkpoint {directory}")
    payloads.append(root / "rollout" / f"global_dataset_state_dict_{step}.pt")
    admission = root / "rollout" / f"admission_{step}.json"
    if admission.exists():
        payloads.append(admission)
    files = {}
    for path in payloads:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Missing or unsafe synchronous checkpoint component {path}")
        entry = {"size": path.stat().st_size}
        if path.name in (".metadata", "common.pt", "opt_param_scheduler.pt") or path.parent == root / "rollout":
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            entry["sha256"] = digest.hexdigest()
        files[str(path.relative_to(root))] = entry
    return files


def _save_sync_boundary(args, step, version):
    from slime.utils.staleness import require_version

    root = Path(args.save).resolve()
    manifest = {
        "schema": 1,
        "rollout_id": step,
        "weight_version": require_version(version, source="checkpoint"),
        **_sync_manifest_fields(args),
        "files": _sync_checkpoint_files(root, step),
        "resumable": not args.no_save_rng and (not args.no_save_optim or getattr(args, "use_stateless_adam", False)),
    }
    if getattr(args, "update_metrics_dir", None):
        cursor = root / "rollout" / f"updates_{step}.json"
        manifest["update_cursor_sha256"] = hashlib.sha256(cursor.read_bytes()).hexdigest()
    path = root / "rollout" / f"sync_policy_{step}.json"
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(manifest, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _restore_sync_boundary(args):
    from slime.utils.staleness import require_version

    if not getattr(args, "load", None) or getattr(args, "finetune", False):
        return
    root = Path(args.load).resolve()
    tracker = root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        if getattr(args, "ckpt_step", None) is not None or any((root / "rollout").glob("sync_policy_*.json")):
            raise ValueError(f"Missing synchronous checkpoint tracker under {root}")
        return
    step = getattr(args, "ckpt_step", None)
    if step is None:
        step = int(tracker.read_text().strip())
    path = root / "rollout" / f"sync_policy_{step}.json"
    if not path.is_file():
        raise ValueError(f"No verified synchronous publication boundary for step {step}: {path}")
    state = json.loads(path.read_text())
    _verify_sync_configuration(args, state)
    if "update_cursor_sha256" in state:
        cursor = root / "rollout" / f"updates_{step}.json"
        if hashlib.sha256(cursor.read_bytes()).hexdigest() != state["update_cursor_sha256"]:
            raise ValueError("Optimizer journal differs from the saved synchronous boundary")
    if (
        state.get("schema") != 1
        or state.get("rollout_id") != step
        or not state.get("resumable")
        or getattr(args, "no_load_rng", False)
        or (getattr(args, "no_load_optim", False) and not getattr(args, "use_stateless_adam", False))
        or state.get("files") != _sync_checkpoint_files(root, step)
        or getattr(args, "start_rollout_id", None) not in (None, step + 1)
    ):
        raise ValueError(f"Inconsistent synchronous checkpoint or cursor at step {step}")
    args.update_weight_start_version = require_version(state.get("weight_version"), source="checkpoint")
    args.ckpt_step, args.start_rollout_id = step, step + 1


@dataclass(frozen=True)
class RestorePlan:
    """Startup decisions, separate from CLI configuration and live queue state."""

    mode: Literal["new", "resume", "rewind", "empty"] = "new"
    root: str | None = None
    expected_session: str | None = None
    session: dict | None = None
    queue_id: str | None = None
    dataset_cursor: str | None = None


@dataclass(frozen=True)
class SourceRestore:
    """Result of restoring a source, consumed by the training batch builder."""

    queue_reset: bool = False
    source_ref: RecordSetRef | None = None


def save_checkpoint(args, rollout_id, actor_model, critic_model, rollout_manager, *, actor_trains):
    """Save training and rollout state, publishing a joint boundary for straw."""
    import ray

    from slime.ray.training_recovery import training_recovery_enabled

    straw_checkpoint = (
        args.rollout_data_transport == "straw"
        and actor_trains
        and not args.debug_train_only
        and not args.debug_rollout_only
    )
    recoverable = training_recovery_enabled(args)
    bound = actor_trains and getattr(args, "sync_policy_binding", False)
    # A recovery boundary must wait for async model writes to finish before it
    # can declare earlier batches safe to discard.
    force_sync = bound or straw_checkpoint or recoverable or args.release_train or rollout_id == args.num_rollout - 1
    if getattr(args, "checkpoint_publish_dir", None) or rollout_id + 1 == getattr(args, "attempt_end_step", None):
        force_sync = True
    if getattr(args, "opd_objective", None) == "full_vocab_reverse_kl":
        force_sync = True
    if straw_checkpoint and (Path(args.save) / "rollout" / f"committed_{rollout_id}.json").exists():
        raise FileExistsError("Refusing to overwrite a committed straw checkpoint")
    if actor_trains:
        actor_model.save_model(rollout_id, force_sync=force_sync)
    if args.use_critic:
        critic_model.save_model(rollout_id, force_sync=force_sync)
    ray.get(rollout_manager.save.remote(rollout_id))
    if bound:
        version = ray.get(rollout_manager.checkpoint_policy_version.remote())
        if not straw_checkpoint:
            _save_sync_boundary(args, rollout_id, version)
    if straw_checkpoint:
        # Failed saves raise above; publish only after all saves return.
        model_args = [actor_model.args]
        if args.use_critic:
            model_args.append(critic_model.args)
        weight_version = version if bound else ray.get(rollout_manager.get_weight_version.remote())
        commit_checkpoint(args, rollout_id, model_args=model_args, weight_version=weight_version)
    if actor_trains and recoverable:
        # Notify recovery last. Any model, rollout, or joint-commit failure above
        # must leave the previous boundary and its replay batches intact.
        ray.get(rollout_manager.checkpoint_committed.remote(rollout_id))


def commit_checkpoint(args, rollout_id, *, model_args, weight_version=None):
    """Publish the boundary after synchronous model saves and rollout snapshots.

    The driver waits for those calls; a save exception prevents this call.
    Model configurations supply the paths and optimizer/RNG retention policy.
    """
    from straw.reporting import write_report

    root = Path(args.save).resolve()
    path = root / "rollout" / f"committed_{rollout_id}.json"
    if getattr(args, "sync_policy_binding", False):
        from slime.utils.staleness import require_version

        weight_version = require_version(weight_version, source="checkpoint")
    if path.exists():
        raise FileExistsError(f"Committed checkpoints are immutable: {path}")
    files = {}
    resumable = True
    for config in model_args:
        model = Path(config.save).resolve() / f"iter_{rollout_id:07d}"
        stateless = getattr(config, "use_stateless_adam", False)
        if stateless and not (model / "opt_param_scheduler.pt").is_file():
            raise ValueError(f"Missing stateless Adam scheduler checkpoint: {model}")
        resumable &= (stateless or not getattr(config, "no_save_optim", False)) and not getattr(
            config, "no_save_rng", False
        )
        if not model.is_relative_to(root):
            raise ValueError("Model checkpoint must be inside --save")
        payloads = [p for p in model.rglob("*") if p.is_file()]
        if not payloads:
            raise ValueError(f"Missing model checkpoint payloads: {model}")
        for item in payloads:
            if item.is_symlink():
                raise ValueError(f"Checkpoint payload must not be a symlink: {item}")
            with item.open("rb") as stream:
                os.fsync(stream.fileno())
                entry = {"size": os.fstat(stream.fileno()).st_size}
                if item.name.endswith(".json") or item.name == ".metadata" or (
                    getattr(args, "sync_policy_binding", False) and item.name in ("common.pt", "opt_param_scheduler.pt")
                ):
                    entry["sha256"] = hashlib.sha256(stream.read()).hexdigest()
            files[str(item.relative_to(root))] = entry
        for directory in sorted(
            {model, model.parent, *(p.parent for p in payloads)}, key=lambda p: len(p.parts), reverse=True
        ):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    names = ["queue_state", "builder_state"]
    if getattr(args, "update_metrics_dir", None):
        names.append("updates")
    if getattr(args, "opd_objective", None) == "full_vocab_reverse_kl":
        names.append("opd_state")
    for name in names:
        item = root / "rollout" / f"{name}_{rollout_id}.json"
        if not item.exists():
            raise ValueError(f"Missing {name} checkpoint")
        files[str(item.relative_to(root))] = {
            "size": item.stat().st_size,
            "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
        }
    sync = {}
    if getattr(args, "sync_policy_binding", False):
        sync = {
            "sync_policy_binding": True,
            **_sync_manifest_fields(args),
        }
    write_report(
        path,
        {
            "version": 1,
            "rollout_id": rollout_id,
            "files": files,
            "resumable": bool(resumable),
            **sync,
            # Manual restarts publish an extra initial sync, so the serving
            # version can advance independently of the training rollout ID.
            "weight_version": rollout_id + 1 if weight_version is None else weight_version,
            "rollout_data_dir": str(Path(args.rollout_data_dir).resolve()),
            "run_id": getattr(args, "rollout_queue_run_id", None) or "rollout",
        },
    )
    write_report(root / "latest_checkpointed_iteration.txt", rollout_id)


def _read_checkpoint(root, step, *, allow_missing_rollout=False):
    """Validate the joint commit, never infer completion from the model tracker."""
    path = root / "rollout" / f"committed_{step}.json"
    value = json.loads(path.read_text())
    if value.get("version") != 1 or value["rollout_id"] != step or not value["resumable"]:
        raise ValueError("Checkpoint is incompatible or omitted optimizer/RNG state")
    queue_state = f"rollout/queue_state_{step}.json"
    dataset_cursor = f"rollout/global_dataset_state_dict_{step}.pt"
    builder_state = f"rollout/builder_state_{step}.json"
    rollout_valid = True
    for name, expected in value["files"].items():
        item = (root / name).resolve()
        if not item.is_relative_to(root):
            raise ValueError(f"Checkpoint component outside save directory: {name}")
        try:
            if item.stat().st_size != expected["size"]:
                raise ValueError(f"Checkpoint component missing or changed: {name}")
            if "sha256" in expected and hashlib.sha256(item.read_bytes()).hexdigest() != expected["sha256"]:
                raise ValueError(f"Checkpoint component changed: {name}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            if not allow_missing_rollout or name not in {queue_state, dataset_cursor, builder_state}:
                raise
            logging.getLogger(__name__).warning("Cannot restore rollout checkpoint %s: %s", item, error)
            rollout_valid = False
    source_kind = value.get("source_kind")
    if source_kind is None:
        source_kind = "queue" if queue_state in value["files"] else "dataset_cursor"
    source = queue_state if source_kind == "queue" else dataset_cursor
    if (
        source_kind not in {"queue", "dataset_cursor"}
        or source not in value["files"]
        or builder_state not in value["files"]
    ):
        if not allow_missing_rollout:
            raise ValueError("Checkpoint source/builder metadata is missing or invalid")
        logging.getLogger(__name__).warning("Rollout checkpoint metadata is incomplete at %s step %s", root, step)
        rollout_valid = False
    return {**value, "source_kind": source_kind if rollout_valid else None}


def _read_empty_checkpoint(root, step):
    """Require model files even when rollout state cannot be restored."""
    model = root / f"iter_{step:07d}"
    if not model.is_dir() or not any(path.is_file() for path in model.rglob("*")):
        raise FileNotFoundError(f"Requested model checkpoint does not exist: {model}")


def _select_checkpoint(root, step):
    """Honor an explicit step or older tracker; ignore incomplete later saves."""
    tracker = root / "latest_checkpointed_iteration.txt"
    commits = {int(path.stem.split("_")[-1]) for path in (root / "rollout").glob("committed_*.json")}
    if not tracker.exists():
        if step is not None or commits:
            raise FileNotFoundError(f"Missing model checkpoint tracker: {root}")
        return None  # Initial model load, before Slime has saved a checkpoint.
    if step is None:
        step = int(tracker.read_text().strip())
        if commits:
            step = min(step, max(commits))
    if step in commits:
        return root, step, _read_checkpoint(root, step, allow_missing_rollout=True)
    if commits and not (root / f"iter_{step:07d}").exists():
        raise ValueError(f"No committed model/source checkpoint for step {step} in {root}")
    _read_empty_checkpoint(root, step)
    return root, step, None


def _initial_configuration(args):
    """Bind pre-checkpoint WAL recovery to the original model and input stream."""
    return {
        key: getattr(args, key, None)
        for key in (
            "hf_checkpoint",
            "ref_load",
            "prompt_data",
            "input_key",
            "label_key",
            "metadata_key",
            "tool_key",
            "apply_chat_template",
            "n_samples_per_prompt",
            "rollout_seed",
            "rollout_shuffle",
            "rollout_function_path",
            "custom_generate_function_path",
            "custom_rm_path",
            "rollout_queue_run_id",
        )
    }


def resolve_checkpoint(args):
    """Select a model/source boundary without modifying any checkpoint files.

    A checkpoint restart rewinds the existing queue and writes to the requested
    save directory. Before the first checkpoint, recover the original WAL.
    Destructive cleanup is deferred until the controller holds the job lock.
    """
    args = copy.deepcopy(args)
    mode, dataset_cursor = "new", None
    allowed = set(getattr(args, "sync_resume_allow_changes", None) or ())
    legacy = getattr(args, "allow_legacy_sync_checkpoint", False)
    if allowed or legacy:
        if not getattr(args, "sync_policy_binding", False) or getattr(args, "finetune", False):
            raise ValueError("Synchronous resume options require --sync-policy-binding and a checkpoint restart")
        if allowed - _SYNC_FORK_FIELDS or (allowed and legacy):
            raise ValueError(
                "Unsupported synchronous restart exception. Only named policy changes or legacy migration are allowed"
            )
    vars(args).pop("_sync_resume_exception", None)
    if getattr(args, "load", None):
        source = Path(args.load).resolve()
        if source.name.startswith("step_") and (source / "manifest.json").is_file():
            from slime.data.publication import verify_snapshot

            published = verify_snapshot(source)
            if getattr(args, "ckpt_step", None) not in (None, published):
                raise ValueError("Selected step differs from immutable published checkpoint")
    if getattr(args, "sync_policy_binding", False):
        args._sync_resume_configuration = _sync_configuration(args)
    if getattr(args, "rollout_data_transport", None) != "straw":
        if getattr(args, "sync_policy_binding", False):
            _restore_sync_boundary(args)
        return args, RestorePlan()
    if any(getattr(args, key, False) for key in ("debug_train_only", "debug_rollout_only", "load_debug_rollout_data")):
        return args, RestorePlan()
    if not getattr(args, "save", None):
        if getattr(args, "sync_policy_binding", False) and getattr(args, "load", None):
            if (Path(args.load) / "latest_checkpointed_iteration.txt").exists() or Path(args.load).is_file():
                raise ValueError("Synchronous Straw checkpoint restoration needs a destination --save")
        return args, RestorePlan()
    save_root = Path(args.save).resolve()
    session_path = save_root / "rollout/session.json"
    expected_session = session_path.read_text() if session_path.exists() else None
    previous = json.loads(expected_session) if expected_session else None
    load = getattr(args, "load", None)
    if load is None and previous is not None:
        load = str(save_root)
    root = Path(load).resolve() if load else None
    step = getattr(args, "ckpt_step", None)
    direct_commit = root is not None and root.is_file() and root.name.startswith("committed_")
    if direct_commit:
        selected_step = int(root.stem.split("_")[-1])
        if step is not None and step != selected_step:
            raise ValueError("--ckpt-step differs from the explicit checkpoint marker")
        step, root = selected_step, root.parent.parent
    if root == save_root and previous and previous.get("rewind_pending") and step is None and not direct_commit:
        boundary = previous["restore"]
        root, step = Path(boundary["directory"]), boundary["step"]
    commits = list((root / "rollout").glob("committed_*.json")) if root else []
    if root == save_root and previous and not commits and step is None:
        if boundary := previous.get("restore"):
            root, step = Path(boundary["directory"]), boundary["step"]
        else:
            if previous["initial_configuration"] != _initial_configuration(args):
                raise ValueError("Initial model/input configuration differs from the interrupted run")
            bound = getattr(args, "sync_policy_binding", False)
            if bound or "sync_configuration" in previous:
                saved = previous.get("sync_configuration")
                if not bound or not isinstance(saved, dict):
                    raise ValueError("Missing synchronous training configuration in the Straw WAL or current run")
                if changed := _changed_fields(args._sync_resume_configuration, saved):
                    raise ValueError(
                        f"Synchronous restart changes configuration in the Straw WAL: {', '.join(changed)}"
                    )
            if args.rollout_data_dir is not None and Path(args.rollout_data_dir).resolve() != Path(previous["pool"]):
                raise ValueError("Interrupted run requires its original straw pool")
            args.load, args.save = previous["initial_load"], str(save_root)
            args.rollout_data_dir = previous["pool"]
            session = {**previous, "generation": uuid.uuid4().hex}
            return args, RestorePlan("resume", str(save_root), expected_session, session, session["queue_id"])
    selected = _select_checkpoint(root, step) if root is not None else None

    session = {
        "version": 1,
        "restore": None,
        "rewind_pending": selected is not None,
        "generation": uuid.uuid4().hex,
        "initial_load": getattr(args, "load", None),
        "initial_configuration": _initial_configuration(args),
        **(_sync_manifest_fields(args) if getattr(args, "sync_policy_binding", False) else {}),
        "queue_id": previous["queue_id"] if previous else f"run:{uuid.uuid4().hex}",
    }
    if selected is not None:
        root, step, value = selected
        if (
            getattr(args, "finetune", False)
            or getattr(args, "no_load_rng", False)
            or (getattr(args, "no_load_optim", False) and not getattr(args, "use_stateless_adam", False))
        ):
            raise ValueError("Checkpoint restoration requires model, scheduler, RNG and any stateful optimizer state")
        if args.start_rollout_id is not None and args.start_rollout_id != step + 1:
            raise ValueError("--start-rollout-id differs from the checkpoint")
        queue_snapshot = False
        cursor = root / "rollout" / f"global_dataset_state_dict_{step}.pt"
        dataset_cursor = str(cursor) if cursor.exists() else None
        if value is not None:
            if (getattr(args, "rollout_queue_run_id", None) or "rollout") != value["run_id"]:
                raise ValueError("Checkpoint belongs to another straw run")
            if (
                args.rollout_data_dir is not None
                and Path(args.rollout_data_dir).resolve() != Path(value["rollout_data_dir"]).resolve()
            ):
                raise ValueError("Checkpoint restoration requires the original shared straw pool")
            args.rollout_data_dir = value["rollout_data_dir"]
            queue_snapshot = value["source_kind"] == "queue"
        source = root / "rollout" / f"queue_state_{step}.json"
        if source.exists():
            try:
                queue_id = json.loads(source.read_text()).get("queue_id", "rollout")
                if not isinstance(queue_id, str) or not queue_id:
                    raise ValueError("Invalid queue identity")
                session["queue_id"] = queue_id
            except (OSError, ValueError, TypeError, AttributeError) as error:
                logging.getLogger(__name__).warning("Cannot read queue checkpoint %s: %s", source, error)
                queue_snapshot = False
        mode = "rewind" if queue_snapshot else "empty"
        if not queue_snapshot:
            logging.getLogger(__name__).warning(
                "Model checkpoint %s step %s has no usable queue snapshot: starting a new empty queue; %s",
                root,
                step,
                (
                    f"restore dataset cursor from {cursor}"
                    if cursor.exists()
                    else "dataset restarts at offset 0 (not exact data replay)"
                ),
            )
        args.ckpt_step, args.start_rollout_id, args.load = step, step + 1, str(root)
        # Also seed the counter when an older model has no queue snapshot.
        if getattr(args, "sync_policy_binding", False):
            if not value or not value.get("sync_policy_binding") or not queue_snapshot:
                raise ValueError("Synchronous RL requires a verified publication and complete Straw checkpoint")
            _verify_sync_configuration(args, value)
        if (
            getattr(args, "max_rollout_staleness", None) is not None or getattr(args, "sync_policy_binding", False)
        ) and value is not None:
            from slime.utils.staleness import require_version

            args.update_weight_start_version = require_version(value.get("weight_version"), source="checkpoint")
        else:
            args.update_weight_start_version = value["weight_version"] if value is not None else step + 1
        session["restore"] = {"directory": str(root), "step": step}
    args.save = str(save_root)
    return args, RestorePlan(mode, str(save_root), expected_session, session, session["queue_id"], dataset_cursor)
