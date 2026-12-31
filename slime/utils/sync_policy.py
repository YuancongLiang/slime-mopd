"""Strict publication clock for synchronous RL. No dependency on OPD or a step counter."""

from slime.utils.staleness import fully_async_metrics_enabled, require_version


def enabled(args):
    return getattr(args, "sync_policy_binding", False)


def validate_config(args):
    if not enabled(args):
        return
    if getattr(args, "opd_objective", None) == "full_vocab_reverse_kl":
        raise ValueError("Use opd.sync_policy_binding for full-vocabulary MOPD")
    if fully_async_metrics_enabled(args) or getattr(args, "max_rollout_staleness", None) is not None:
        raise ValueError("--sync-policy-binding is incompatible with asynchronous rollout")
    for key in ("partial_rollout", "load_debug_rollout_data", "debug_train_only", "debug_rollout_only"):
        if getattr(args, key, False):
            raise ValueError(f"--sync-policy-binding requires live complete rollouts, got {key}")


def learner_publication(versions):
    clocks = {require_version(value, source="learner") for value in versions}
    if len(clocks) != 1:
        raise ValueError(f"Learner ranks disagree on the published policy: {versions}")
    return clocks.pop()


def engine_snapshot(servers, version, timeout):
    """Read live membership from the serving owner. Missing engines must never be filtered out."""
    import ray

    active = [s for s in servers.values() if s.update_weights]
    if len(active) != 1:
        raise ValueError("Synchronous RL requires exactly one updatable model")
    server = active[0]
    engines = server.engines
    if not engines or server.num_new_engines or any(e is None for e in server.all_engines):
        raise ValueError("Missing or unpublished synchronous rollout engine")
    expected = require_version(version, source="learner")
    refs = [e.get_weight_version.remote() for e in engines] + [e.get_url.remote() for e in engines]
    replies = ray.get(refs, timeout=timeout)
    versions, urls = replies[: len(engines)], replies[len(engines) :]
    if len(urls) != len(engines) or any(not url for url in urls) or len(set(urls)) != len(engines):
        raise ValueError(f"Missing or duplicate synchronous engine endpoint: {urls}")
    if any(require_version(v) != expected for v in versions):
        raise ValueError(f"Engine versions {versions} differ from learner publication {expected}")
    return tuple(sorted((url, engine._actor_id.hex()) for url, engine in zip(urls, engines, strict=True)))


def validate_histories(histories, version, size):
    expected = require_version(version, source="learner")
    if not histories or len(histories) != size:
        raise ValueError("Synchronous batch is missing sample weight versions")
    for i, history in enumerate(histories):
        if not isinstance(history, (list, tuple)) or not history:
            raise ValueError(f"Missing weight_versions on synchronous training segment {i}")
        if any(require_version(v, source=f"segment {i}") != expected for v in history):
            raise ValueError(f"Segment {i} versions {history} differ from learner publication {expected}")
