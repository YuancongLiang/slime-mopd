"""Start frozen-teacher prefill while subsequent student rollouts are generated."""

import asyncio
import time
from concurrent.futures import Future

import aiohttp

from .protocol import ROW_SELECTION, encode_rows, request_id, selection_flags

# Share only the capability result across callers, never an event loop or HTTP session.
_ROW_SELECTION: dict[str, Future] = {}


async def _supports_rows(session, endpoint):
    cached = _ROW_SELECTION.get(endpoint)
    if cached is not None and cached.done():
        return cached.result()
    probe = Future()
    pending = _ROW_SELECTION.setdefault(endpoint, probe)
    if pending is not probe:
        return await asyncio.shield(asyncio.wrap_future(pending))
    try:
        async with session.get(endpoint + "/info") as response:
            response.raise_for_status()
            info = await response.json()
        supported = ROW_SELECTION in (info.get("features") or [])
    except BaseException as exc:
        _ROW_SELECTION.pop(endpoint, None)
        probe.set_exception(exc)
        raise
    probe.set_result(supported)
    return supported


def _selected_rows(sample):
    """Supervised prediction rows. A missing mask trains on every response token."""
    length = sample.response_length
    mask = getattr(sample, "loss_mask", None)
    if mask is None:
        return [[0, length]]
    if len(mask) != length:
        raise ValueError(f"MOPD loss_mask length {len(mask)} != response length {length}")
    return encode_rows(selection_flags(mask))


async def reward_func(args, sample, **kwargs):
    if isinstance(sample, list):
        return await asyncio.gather(*(reward_func(args, item, **kwargs) for item in sample))
    # Evaluation retains its dataset-specific reward hooks; this hook has no task reward.
    cfg = args.opd_resolved
    domain = (sample.metadata or {}).get(cfg["domain_key"])
    if domain not in cfg["domains"]:
        raise ValueError(f"No MOPD teacher configured for domain {domain!r}")
    teacher_id = cfg["domains"][domain]["teacher"]
    teacher = cfg["teachers"][teacher_id]
    has_media = any(value is not None for value in (sample.multimodal_inputs or {}).values())
    if has_media or sample.multimodal_train_inputs:
        raise ValueError("Full-vocabulary MOPD currently supports text only")
    if len(sample.tokens) > cfg["max_context_tokens"]:
        raise ValueError("MOPD trajectory exceeds max_context_tokens; refusing silent truncation")
    endpoint = teacher["endpoints"][(sample.index or 0) % len(teacher["endpoints"])].rstrip("/")
    mode = cfg.get("row_selection", "auto")
    length = sample.response_length
    started = time.perf_counter()
    # Every sample reports every key, so the logged means are fractions/averages over the batch.
    metrics = {"teacher_response_rows": length, "teacher_skipped": 0, "teacher_row_selection_fallback": 0}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=cfg["timeout_seconds"])) as session:
        rows = None
        if mode != "off":
            if await _supports_rows(session, endpoint):
                rows = _selected_rows(sample)
            elif mode == "required":
                raise ValueError(f"Teacher {teacher_id} at {endpoint} does not support row selection")
            else:
                metrics["teacher_row_selection_fallback"] = 1
        target = {
            "teacher_id": teacher_id,
            "domain": domain,
            "version": teacher["version"],
            "endpoint": endpoint,
            "request_id": request_id(teacher_id, teacher["version"], sample.tokens, length, rows),
        }
        if rows is not None:
            target["rows"] = rows
        metrics["teacher_selected_rows"] = length if rows is None else sum(end - start for start, end in rows)
        deferred = 0
        if rows == []:
            # Fully masked: the learner reads no teacher rows, so skip prefill entirely.
            metrics["teacher_skipped"] = 1
        else:
            payload = target | {"tokens": sample.tokens, "response_length": length}
            async with session.post(endpoint + "/submit", json=payload) as response:
                # A full teacher cache must not stall completion of the global rollout batch.
                # The learner resubmits deferred requests as it consumes and releases earlier targets.
                if response.status != 429:
                    response.raise_for_status()
                    result = await response.json()
                    if result.get("request_id") != target["request_id"]:
                        raise ValueError("Teacher returned a mismatched request id")
                deferred = int(response.status == 429)
    sample.metadata = sample.metadata or {}
    if hasattr(sample, "reward") and sample.reward is None:
        # When used as the RM, zero only satisfies the legacy numeric API.
        # A teacher submission supplies no task verdict for pass@k.
        sample.metadata["reward_valid"] = False
    sample.metadata.setdefault("opd_metrics", {}).update(
        metrics, teacher_submit_s=time.perf_counter() - started, teacher_deferred=deferred
    )
    sample.opd_target = target
    return 0.0
