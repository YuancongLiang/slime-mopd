"""Student-only routing replay for synchronous, full-vocabulary MOPD."""

import os
from contextlib import contextmanager

from slime.observability.opd_metrics import get_collector
from slime.utils.routing_replay import RoutingReplay

from .megatron import head_forward


def _recomputed_routers(args):
    """One flag per local router. Full-vocabulary MOPD requires PP=1, no VPP."""
    freq = args.moe_layer_freq
    if isinstance(freq, int) and freq > 0:
        layers = range(0, args.num_layers, freq)
    elif isinstance(freq, (list, tuple)) and len(freq) == args.num_layers:
        layers = [i for i, enabled in enumerate(freq) if enabled]
    else:
        raise ValueError(f"Invalid MOPD moe_layer_freq: {freq}")
    if not layers or len(layers) != len(RoutingReplay.all_routing_replays):
        raise RuntimeError(
            f"MOPD expected {len(layers)} MoE layers, registered {len(RoutingReplay.all_routing_replays)} routers"
        )
    granularity = getattr(args, "recompute_granularity", None)
    if granularity == "full":
        limit = args.recompute_num_layers if args.recompute_method == "block" else args.num_layers
        return [i < limit for i in layers]
    # Selective moe_act/shared_experts recompute does not run the router.
    recompute = granularity == "selective" and "moe" in (args.recompute_modules or [])
    return [recompute] * len(layers)


def check_replay_progress(args, completed):
    """Check cumulative per-layer cursors, including rollouts with multiple updates."""
    for i, (router, recompute) in enumerate(
        zip(RoutingReplay.all_routing_replays, _recomputed_routers(args), strict=True)
    ):
        expected = (completed, completed if recompute else 0)
        actual = (router.forward_index, router.backward_index)
        if actual != expected:
            raise RuntimeError(f"MOPD router {i} replay (forward, recompute)={actual}, expected {expected}")


def _record_student_routes(actor, data_iterator, num_microbatches):
    """R2 needs the pre-update student backbone, without teacher I/O or vocab projection."""
    from slime.backends.megatron_utils.model import forward_only

    def skip_head(layer, input_, *args, **kwargs):
        return input_.new_zeros((*input_.shape[:-1], 1)), None

    def discard(output, **kwargs):
        return output.new_zeros(()), {}

    os.environ["ROUTING_REPLAY_STAGE"] = "record"
    student = actor.model[0]
    was_training = student.training
    try:
        with head_forward(student, skip_head):
            forward_only(discard, actor.args, actor.model, data_iterator, num_microbatches)
    finally:
        # forward_only normally switches back from eval on the success path.
        if student.training != was_training:
            student.train(was_training)


@contextmanager
def student_replay(actor, data_iterator, num_microbatches, rollout_data):
    """Prepare routes before EP target prefetch and release them on every exit."""
    if os.environ.get("ENABLE_ROUTING_REPLAY") != "1":
        raise RuntimeError("MOPD routing replay was requested but not enabled on the learner")
    args = actor.args
    previous_stage = os.environ.get("ROUTING_REPLAY_STAGE")
    total = sum(num_microbatches)
    RoutingReplay.clear_all()
    try:
        backward_count = sum(_recomputed_routers(args))
        if args.use_rollout_routing_replay:
            actor.fill_routing_replay(
                data_iterator, num_microbatches, rollout_data, backward_consumer_count=backward_count
            )
            RoutingReplay.begin_lazy_pass("backward" if backward_count else "forward")
        else:
            with get_collector().time("routing_record"):
                _record_student_routes(actor, data_iterator, num_microbatches)
        for i, router in enumerate(RoutingReplay.all_routing_replays):
            if len(router.top_indices_list) != total:
                raise RuntimeError(f"MOPD router {i} recorded {len(router.top_indices_list)} batches, expected {total}")
        for iterator in data_iterator:
            iterator.reset()
        # train_one_step switches to replay_forward for the original forward.
        os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
        yield
        check_replay_progress(args, total)
        get_collector().add("routing_replay_microbatches", total)
    finally:
        if previous_stage is None:
            os.environ.pop("ROUTING_REPLAY_STAGE", None)
        else:
            os.environ["ROUTING_REPLAY_STAGE"] = previous_stage
        RoutingReplay.clear_all()
