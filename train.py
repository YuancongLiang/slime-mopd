import logging
import time

import ray

from slime.data.checkpoint import save_checkpoint
from slime.data.publication import Publisher, attempt_end
from slime.observability.update_journal import UpdateJournal
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.observability.opd_metrics import PipelineMetrics
from slime.opd.config import enabled as full_vocab_opd
from slime.ray.placement_group import create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.cleanup import Cleanup
from slime.utils.misc import should_run_periodic_action


def train(args, pgs, rollout_manager, num_rollout_per_epoch, restore_plan):
    if full_vocab_opd(args):
        from train_mopd import train_loop

        return train_loop(args, pgs, rollout_manager, num_rollout_per_epoch)

    with Publisher(args) as publisher:
        return _run(args, pgs, rollout_manager, num_rollout_per_epoch, publisher)


def _run(args, pgs, rollout_manager, num_rollout_per_epoch, publisher):
    opd_metrics = PipelineMetrics(args)
    release_train = args.release_train

    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)
    end = attempt_end(args)
    journal = UpdateJournal(args)

    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())

    # Always push actor weights to rollout once weights are loaded.
    actor_model.update_weights()
    # Reattached async producers stay paused until restored weights are installed.
    # This startup notification resumes them once, before entering the train loop.
    ray.get(rollout_manager.training_ready.remote())

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    # train loop.
    for rollout_id in range(args.start_rollout_id, end):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        opd_metrics.begin()
        started = time.perf_counter()
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        ready = time.perf_counter()
        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if release_train:
            actor_model.create()

        learner_results = []
        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains:
                learner_results = ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            learner_results = ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        # Runtime completion releases queue capacity, without claiming that the
        # model/optimizer or this data progress have a durable joint checkpoint.
        ray.get(rollout_manager.training_completed.remote(rollout_id))

        journal.record(rollout_id, learner_results, rollout_s=ready - started, learner_s=time.perf_counter() - ready)
        excluded_s = 0.0
        last_save = getattr(args, "attempt_end_step", None) == rollout_id + 1
        if last_save or release_train or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        ):
            save_start = time.perf_counter()
            publisher.wait()
            journal.checkpoint(args, rollout_id)
            save_checkpoint(
                args,
                rollout_id,
                actor_model,
                critic_model,
                rollout_manager,
                actor_trains=actor_trains,
            )

            publisher.submit(rollout_id)
            excluded_s = time.perf_counter() - save_start

        offload_train(actor_trains)
        if args.offload_rollout and not release_train:
            ray.get(rollout_manager.onload_weights.remote())
        was_paused = ray.get(rollout_manager.pause_rollout_admission.remote())
        actor_model.update_weights()
        if getattr(args, "check_final_weight_update_equal", False) and rollout_id + 1 == end:
            # Admission stays paused until the trained weights are fully restored.
            # The startup snapshot only covers the original HF checkpoint.
            ray.get(rollout_manager.check_weights.remote(action="snapshot"))
            ray.get(rollout_manager.check_weights.remote(action="reset_tensors"))
            actor_model.update_weights()
            ray.get(rollout_manager.check_weights.remote(action="compare"))
            logging.getLogger(__name__).info("Final actor weight equality check passed after rollout %s", rollout_id)
        # Final evaluation uses the synchronized engines directly. Keep training
        # producers paused when no later rollout will consume their new work.
        if rollout_id + 1 < end:
            ray.get(rollout_manager.resume_rollout_admission.remote(was_paused))

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if getattr(args, "use_opd", False) and not args.debug_rollout_only:
            workload = ray.get(rollout_manager.pop_opd_metrics.remote(rollout_id))
            opd_metrics.finish(rollout_id, learner_results, workload, excluded_s)

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))


def main(args, restore_plan):
    """Own the attempt's exit policy; actors only clean up their own resources."""
    if full_vocab_opd(args):
        from train_mopd import validate_coordinator

        validate_coordinator(args)
    with Cleanup() as cleanup:
        init_tracking(args)
        startup = None
        try:
            # Create or reattach rollout resources, then run this training attempt.
            startup = create_rollout_manager(args, restore_plan=restore_plan)
            train(
                startup.args, startup.placements, startup.manager, startup.num_rollout_per_epoch, startup.restore_plan
            )
        except BaseException:
            # Failures and interruptions retain serving and replay data for a manual
            # restart. Detach this driver's trainers instead of disposing the session.
            if startup is not None:
                try:
                    startup.close(failed=True)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to clean up training attempt")
            raise
        else:
            startup.close(failed=False)
        finally:
            # Finish this driver's tracking on success, startup failure, or interruption.
            cleanup.run("finish driver tracking", finish_tracking, args)


if __name__ == "__main__":
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan)
