"""Bounded three-pool MOPD coordinator with checkpoint-safe single-batch prefetch."""

import time

import ray

from slime.data.checkpoint import save_checkpoint
from slime.data.publication import Publisher, attempt_end
from slime.observability.update_journal import UpdateJournal
from slime.observability.logging_utils import configure_logger
from slime.observability.opd_metrics import PipelineMetrics
from slime.opd.config import enabled
from slime.ray.placement_group import create_training_models
from slime.utils.arguments import parse_args
from slime.utils.misc import should_run_periodic_action


def should_prefetch(config, rollout_id, num_rollout, checkpoint_due):
    # A checkpoint must not save a sampler cursor that has already consumed the next batch.
    return config["prefetch_rollouts"] and rollout_id + 1 < num_rollout and not checkpoint_due


def submit_rollout(manager, actor, config, rollout_id, *, evaluation=False):
    if config["sync_policy_binding"]:
        return manager.generate_sync_mopd.remote(rollout_id, actor.get_opd_policy_version(), evaluation=evaluation)
    method = manager.eval if evaluation else manager.generate
    return method.remote(rollout_id)


def validate_coordinator(args):
    config = args.opd_resolved
    if args.offload_train or args.offload_rollout or args.release_train:
        raise ValueError("Three-pool MOPD uses resident actors; offload/release are not supported by this coordinator")
    if getattr(args, "update_weights_interval", 1) != 1:
        raise ValueError("The bounded MOPD coordinator publishes weights after every rollout batch")
    if args.rollout_function_path != "slime.rollout.sglang_rollout.generate_rollout":
        raise ValueError("This coordinator currently supports the standard completed-trajectory SGLang rollout")
    if config["sync_policy_binding"]:
        from slime.opd.synchronous_policy import validate_sync_config

        validate_sync_config(args)


def train_loop(args, pgs, rollout_manager, per_epoch):
    with Publisher(args) as publisher:
        return _run(args, pgs, rollout_manager, per_epoch, publisher)


def _run(args, pgs, rollout_manager, num_rollout_per_epoch, publisher):
    config = args.opd_resolved
    per_epoch = num_rollout_per_epoch
    opd_metrics = PipelineMetrics(args)
    actor, _ = create_training_models(args, pgs, rollout_manager)
    end = attempt_end(args)
    journal = UpdateJournal(args)
    actor.update_weights()
    ray.get(rollout_manager.training_ready.remote())
    pending = prefetched = None
    try:
        if args.eval_interval is not None and not args.skip_eval_before_train:
            ray.get(submit_rollout(rollout_manager, actor, config, args.start_rollout_id, evaluation=True))
        for rollout_id in range(args.start_rollout_id, end):
            step_start = time.perf_counter()
            opd_metrics.begin()
            if prefetched is None:
                current = ray.get(submit_rollout(rollout_manager, actor, config, rollout_id))
            else:
                current, prefetched = prefetched, None
            rollout_ready = time.perf_counter()
            checkpoint_due = should_run_periodic_action(rollout_id, args.save_interval, per_epoch, args.num_rollout)
            checkpoint_due |= getattr(args, "attempt_end_step", None) == rollout_id + 1
            if should_prefetch(config, rollout_id, end, checkpoint_due):
                pending = rollout_manager.generate.remote(rollout_id + 1)
            learner_results = ray.get(actor.async_train(rollout_id, current))
            ray.get(rollout_manager.training_completed.remote(rollout_id))
            trained = time.perf_counter()
            excluded_s = 0.0
            journal.record(rollout_id, learner_results, rollout_s=rollout_ready - step_start, learner_s=trained - rollout_ready)
            if checkpoint_due:
                publisher.wait()
                journal.checkpoint(args, rollout_id)
                save_checkpoint(args, rollout_id, actor, None, rollout_manager, actor_trains=True)
                publisher.submit(rollout_id)
                excluded_s = time.perf_counter() - trained
            # Finish student generation before publishing; teacher prefill is frozen and may continue.
            if pending is not None:
                prefetched = ray.get(pending)
                pending = None
            publication_start = time.perf_counter()
            actor.update_weights()
            published = time.perf_counter()
            workload = ray.get(rollout_manager.pop_opd_metrics.remote(rollout_id))
            # Wall times include synchronization across all participants. With
            # prefetch, admission only measures the exposed wait for this step.
            workload = dict(workload or {})
            workload.update({
                "perf/opd_rollout_wait_s": rollout_ready - step_start,
                "perf/opd_train_wall_s": trained - rollout_ready,
                "perf/opd_prefetch_join_s": publication_start - trained - excluded_s,
                "perf/opd_update_weights_s": published - publication_start,
                "perf/opd_checkpoint_s": excluded_s,
                "perf/opd_step_wall_s": published - step_start,
                "opd/row_selection": config.get("row_selection", "auto"),
                "opd/routing_replay": bool(getattr(args, "use_rollout_routing_replay", False)),
            })
            opd_metrics.finish(rollout_id, learner_results, workload, excluded_s)
            if should_run_periodic_action(rollout_id, args.eval_interval, per_epoch):
                ray.get(submit_rollout(rollout_manager, actor, config, rollout_id, evaluation=True))
    finally:
        if pending is not None:
            ray.cancel(pending)


if __name__ == "__main__":
    from train import main

    args, restore_plan = parse_args(return_restore_plan=True)
    if not enabled(args):
        raise ValueError("train_mopd.py requires --use-opd --opd-objective full_vocab_reverse_kl")
    configure_logger()
    main(args, restore_plan)
