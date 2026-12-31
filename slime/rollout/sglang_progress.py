"""Observe SGLang token versions without treating time in the queue as generation."""

import asyncio
import json
import uuid
from contextvars import ContextVar

from slime.utils.staleness import generation_versions, require_version

# One custom generator may issue several /generate requests before returning
# its list of segments. Preserve the spans even for single-version adapters.
request_histories = ContextVar("rollout_request_histories", default=None)


def stream_payload(payload, progress):
    # SGLang emits the first token, sparse progress updates and a complete
    # terminal snapshot (including R3). Do not request one frame per token.
    # Cumulative frames repeat every preceding logprob. Bound their number
    # even for 128K contexts. Incremental frames only carry new tokens.
    interval = 256
    if not getattr(progress.guard.args, "sglang_incremental_streaming_output", False):
        interval = max(interval, (payload["sampling_params"].get("max_new_tokens") or 0) // 8)
    return {
        **payload,
        "rid": payload.get("rid") or uuid.uuid4().hex,
        "stream": True,
        "sampling_params": {**payload["sampling_params"], "stream_interval": interval},
    }


async def _aiohttp_frames(content):
    # aiohttp's line reader rejects frames above its high-water mark. R3
    # and top-p metadata can make the terminal frame several MiB long.
    pending = bytearray()
    async for chunk in content.iter_any():
        parts = chunk.split(b"\n")
        for part in parts[:-1]:
            pending.extend(part)
            yield pending.decode()
            pending.clear()
        pending.extend(parts[-1])
    if pending:
        yield pending.decode()


async def read_generation(lines, progress):
    """Restore the normal /generate response for cumulative and incremental SSE."""
    incremental = getattr(progress.guard.args, "sglang_incremental_streaming_output", False)
    pairs, ids, text = [], [], []
    seen = 0
    first_version = None
    if hasattr(lines, "iter_any"):
        lines = _aiohttp_frames(lines)
    async for line in lines:
        if isinstance(line, bytes):
            line = line.decode()
        line = line.strip()
        if not line:
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            break
        data = json.loads(line)
        meta = data.get("meta_info") or {}
        if not meta:
            raise ValueError(f"SGLang stream lacks generation metadata: {list(data)}")
        if incremental:
            pairs.extend(meta.get("output_token_logprobs") or [])
            ids.extend(data.get("output_ids") or [])
            text.append(data.get("text") or "")
        count = len(pairs) if incremental else len(meta.get("output_token_logprobs") or [])
        if count < seen:
            raise ValueError("SGLang streaming token count regressed")
        if count > seen:
            if not seen:
                first_version = meta.get("weight_version")
            progress.observe(meta.get("weight_version"), count - seen)
            if not meta.get("finish_reason") and hasattr(progress, "stop"):
                captured = pairs if incremental else meta["output_token_logprobs"]
                if progress.stop(captured[seen:count]):
                    meta["finish_reason"] = {"type": "repetition"}
            seen = count
        if meta.get("finish_reason"):
            if count and "weight_versions" not in meta and str(meta.get("weight_version")) != str(first_version):
                raise ValueError("SGLang changed weight version without returning token version spans")
            # Coalesced frames may hide a policy change before the first
            # visible token. The terminal snapshot has exact version spans.
            if count and "weight_versions" in meta:
                oldest = min(map(int, generation_versions(meta, count)))
                if oldest < require_version(first_version, source="in-flight"):
                    progress.observe(oldest, 0)
            if incremental:
                meta["output_token_logprobs"] = pairs
                if "output_ids" in data:
                    data["output_ids"] = ids
                data["text"] = "".join(text)
            if meta.get("completion_tokens", count) != count:
                raise ValueError("SGLang streaming token count differs from captured log probabilities")
            return data
    raise RuntimeError("SGLang stream ended before its terminal snapshot")


async def tracked_post(post, client, url, payload, progress, **kwargs):
    early = progress.guard.early
    if early:
        payload = stream_payload(payload, progress)
    try:
        output = await post(client, url, payload, progress=progress if early else None, **kwargs)
        meta = output["meta_info"]
        count = len(meta.get("output_token_logprobs") or [])
        if count:
            versions = generation_versions(meta, count)
            if (histories := request_histories.get()) is not None:
                histories.append(versions)
        return output
    except asyncio.CancelledError:
        if early:
            from slime.agent.adapters.common import _abort_sglang_request
            from slime.utils.http_utils import logger

            await _abort_sglang_request(url.removesuffix("/generate"), payload["rid"], logger)
        raise
    except ValueError as error:
        # Some environment adapters turn protocol errors into FAILED samples.
        # A missing version must still reach the collector as a hard error.
        progress.error = error
        raise


def restore_generation_versions(result, histories):
    """Recover all spans from adapters that only retain request terminal versions."""
    segments = result if isinstance(result, list) else [result]
    if not histories or not segments:
        return

    # A single trajectory may combine many requests, including after a partial
    # retry. Preserve the prefix that predates this invocation. Do not infer
    # request-to-segment assignments for a many-to-many custom adapter.
    if len(segments) == 1:
        assignments = [(segments[0], histories)]
    elif len(segments) == len(histories):
        assignments = [(segment, [history]) for segment, history in zip(segments, histories, strict=True)]
    else:
        assignments = []
    for segment, requests in assignments:
        existing = segment.weight_versions
        if not isinstance(existing, (tuple, list)) or not existing:
            continue  # Missing histories remain invalid at admission.
        captured = [v for request in requests for v in request]
        if set(captured).issubset(map(str, existing)):
            continue
        terminal = [request[-1] for request in requests]
        if list(map(str, existing[-len(terminal):])) == terminal:
            segment.weight_versions = [*existing[:-len(terminal)], *captured]
        elif len(segments) == 1 and str(existing[-1]) == terminal[-1]:
            # Some adapters only store the last version of the whole turn.
            segment.weight_versions = [*existing[:-1], *captured]

    reported = {
        str(v) for segment in segments if isinstance(segment.weight_versions, (list, tuple))
        for v in segment.weight_versions
    }
    if any(v not in reported for history in histories for v in history):
        raise ValueError("Custom generator lost observed weight versions. Cannot safely determine rollout age")
