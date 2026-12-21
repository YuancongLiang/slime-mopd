"""Versioned, pickle-free hidden transport and model identity checks."""

import hashlib
import json
import math
from dataclasses import dataclass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


ROW_SELECTION = "row_selection"


def request_id(teacher_id, version, tokens, response_length, rows=None):
    # Legacy full-response targets keep their original digest.
    value = [teacher_id, version, tokens, response_length]
    if rows is not None:
        value.append({"rows": rows})
    return digest(value)


def selection_flags(mask):
    """Normalize a response loss mask to one 0/1 byte per prediction row."""
    if isinstance(mask, (bytes, bytearray)):
        flags = bytes(mask)
        if flags.count(0) + flags.count(1) != len(flags):
            raise ValueError("Row selection flags must be 0/1 bytes")
        return flags
    return bytes(1 if value else 0 for value in mask)


def encode_rows(flags):
    """Canonical, sorted, non-adjacent half-open runs of selected response rows."""
    rows, start, size = [], 0, len(flags)
    while start < size:
        first = flags.find(b"\x01", start)
        if first < 0:
            break
        end = flags.find(b"\x00", first)
        if end < 0:
            end = size
        rows.append([first, end])
        start = end
    return rows


def validate_rows(rows, response_length):
    """Return the selected row count. Only the canonical encoding is accepted,
    so equal selections always produce equal request ids."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of [start, end) ranges")
    count, previous = 0, -1
    for item in rows:
        if not isinstance(item, list) or len(item) != 2 or any(type(v) is not int for v in item):
            raise ValueError("rows must contain [start, end) integer pairs")
        start, end = item
        if not previous < start < end <= response_length:
            raise ValueError("rows must be sorted, nonempty, non-adjacent and inside the response")
        count += end - start
        previous = end
    return count


def rows_flags(rows, response_length):
    flags = bytearray(response_length)
    for start, end in rows:
        flags[start:end] = b"\x01" * (end - start)
    return bytes(flags)


@dataclass(frozen=True)
class Selection:
    request: dict  # Target to GET or submit; differs from the original after reselection.
    returned: int  # Rows in the teacher response.
    read: bytes | None  # Rows to keep from the response, or None to keep all.
    needed: int  # Rows the learner consumes.
    stale: str | None  # Original request id when its rows do not cover the final mask.


def resolve_selection(target, tokens, response_length, flags=None):
    """Bind a target to this trajectory and map the final mask to teacher rows.

    A final mask may only drop submitted rows, e.g. after a postprocessor.
    If it needs a row the teacher was not asked for, request the final mask.
    """
    rows = target.get("rows")
    if target["request_id"] != request_id(target["teacher_id"], target["version"], tokens, response_length, rows):
        raise ValueError("Teacher target does not match this token trajectory")
    if rows is None:
        if flags is None or flags.count(1) == response_length:
            return Selection(target, response_length, None, response_length, None)
        return Selection(target, response_length, flags, flags.count(1), None)
    submitted = validate_rows(rows, response_length)
    if flags is None:
        return Selection(target, submitted, None, submitted, None)
    needed = flags.count(1)
    kept = b"".join(flags[start:end] for start, end in rows)
    if kept.count(1) == needed:
        return Selection(target, submitted, None if needed == submitted else kept, needed, None)
    rows = encode_rows(flags)
    request = target | {
        "rows": rows,
        "request_id": request_id(target["teacher_id"], target["version"], tokens, response_length, rows),
    }
    return Selection(request, needed, None, needed, target["request_id"])


def model_identity(checkpoint):
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    config = getattr(config, "text_config", config)
    text = config.to_dict()
    for key in ("_name_or_path", "transformers_version", "torch_dtype", "dtype", "architectures"):
        text.pop(key, None)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    tokenization = {"vocab": tokenizer.get_vocab(), "special_tokens": tokenizer.special_tokens_map}
    if getattr(tokenizer, "is_fast", False):
        backend = json.loads(tokenizer.backend_tokenizer.to_str())
        backend.pop("padding", None)
        backend.pop("truncation", None)
        tokenization["backend"] = backend
    return {
        "model_hash": digest(text),
        "tokenizer_hash": digest(tokenization),
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
    }


def verify_info(info, teacher_id, teacher, identity):
    if (
        info.get("protocol") != 1
        or info.get("teacher_id") != teacher_id
        or info.get("version") != teacher["version"]
    ):
        raise ValueError("Teacher protocol/id/version mismatch")
    # Width belongs to the frozen model. A different architecture still
    # requires its own model hash and identical token semantics.
    if type(info.get("hidden_size")) is not int or info["hidden_size"] <= 0:
        raise ValueError(f"Teacher {teacher_id} hidden_size mismatch")
    expected = identity | {"model_hash": teacher.get("model_hash", identity["model_hash"])}
    if type(info.get("vocab_size")) is not int or info["vocab_size"] <= 0:
        raise ValueError("Teacher vocab_size mismatch")
    if teacher.get("model_hash"):
        expected.pop("hidden_size", None)
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"Teacher {teacher_id} {key} mismatch: {info.get(key)!r} != {value!r}")
    limit = info.get("padded_vocab_size", info["vocab_size"])
    if type(limit) is not int or limit < info["vocab_size"]:
        raise ValueError("Teacher padded_vocab_size cannot cover the valid vocabulary")
    if info.get("head_dtype", "BF16") != "BF16":
        raise ValueError("Teacher head_dtype must be BF16")
    if "head_shard_v1" in info.get("features", ()) and not {"padded_vocab_size", "head_dtype"} <= info.keys():
        raise ValueError("Missing head_shard_v1 capabilities")
    digest = info.get("head_hash")
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
        raise ValueError("Teacher response has no valid head hash")


def _unique_fields(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError("Duplicate safetensors field")
        result[key] = value
    return result


def read_bf16(readinto, content_length, name, shape, max_bytes, destination, mask=None):
    """Read one contiguous BF16 safetensor. Discard unselected runs in bounded scratch."""
    length = int(content_length)
    size = math.prod(shape) * 2
    if length > max_bytes or length < 8 + size:
        raise ValueError("Teacher tensor exceeds its declared byte budget or is truncated")

    def read(view):
        while view:
            n = readinto(view)
            if not n:
                raise ValueError("Truncated teacher tensor")
            view = view[n:]

    prefix = bytearray(8)
    read(memoryview(prefix))
    n = int.from_bytes(prefix, "little")
    if not 0 < n <= 65528 or length != 8 + n + size:
        raise ValueError("Invalid teacher safetensors header or content-length")
    header = bytearray(n)
    read(memoryview(header))
    meta = json.loads(header, object_pairs_hook=_unique_fields)
    if not isinstance(meta, dict) or set(meta) != {name} or not isinstance(meta[name], dict):
        raise ValueError(f"Expected one teacher {name} tensor")
    item = meta[name]
    if (
        item.get("dtype") != "BF16"
        or item.get("shape") != list(shape)
        or item.get("data_offsets") != [0, size]
        or any(type(v) is not int for v in item["shape"] + item["data_offsets"])
    ):
        raise ValueError(f"Invalid teacher {name} tensor shape/dtype/offsets")
    if mask is None:
        if len(destination) != size:
            raise ValueError("Invalid teacher tensor buffer size")
        read(destination)
        return
    if len(mask) != shape[0] or len(destination) != mask.count(1) * shape[1] * 2:
        raise ValueError("Invalid teacher selection size")
    stride = shape[1] * 2
    skip = None
    offset = start = 0
    while start < len(mask):
        keep = mask[start]
        end = mask.find(b"\x00" if keep else b"\x01", start)
        if end < 0:
            end = len(mask)
        count = (end - start) * stride
        if keep:
            read(destination[offset : offset + count])
            offset += count
        else:
            if skip is None:
                skip = memoryview(bytearray(min(65536, size)))
            while count:
                read(skip[:count])
                count -= min(count, len(skip))
        start = end


def read_tensor_response(response, name, shape, max_bytes, mask=None):
    """Compatibility reader for httpx. Only the current network chunk is retained.

    With ``mask`` (0/1 bytes over the response rows), return only the kept rows.
    """
    import torch

    response.raise_for_status()
    size = math.prod(shape) * 2
    length = int(response.headers["content-length"])
    if length > max_bytes or length < 8 + size:
        raise ValueError("Teacher tensor exceeds its declared byte budget or is truncated")
    chunks = iter(response.iter_bytes())
    current = memoryview(b"")

    def readinto(out):
        nonlocal current
        if not current:
            current = memoryview(next(chunks, b""))
        count = min(len(out), len(current))
        out[:count] = current[:count]
        current = current[count:]
        return count

    rows = shape[0] if mask is None else mask.count(1)
    tensor = torch.empty((rows, *shape[1:]), dtype=torch.bfloat16, device="cpu")
    destination = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
    read_bf16(readinto, length, name, shape, max_bytes, destination, mask)
    if current or next(chunks, None):
        raise ValueError("Unexpected trailing teacher tensor data")
    return tensor


def download_metrics(headers, teacher_id, elapsed, polls, tokens, rows, selection=None):
    """Use the same counter and latency names on both transport paths."""
    if selection is not None and headers.get("X-OPD-Rows", str(selection.returned)) != str(selection.returned):
        raise ValueError("Teacher result row count differs from the requested selection")
    counters = {
        "hidden_ready_hits": int(polls == 1),
        "hidden_ready_misses": int(polls > 1),
        "hidden_ready_wait_s": elapsed,
        "hidden_download_bytes": int(headers["content-length"]),
        "teacher_input_tokens": tokens,
        "teacher_response_tokens": rows,
    }
    if selection is not None:
        counters.update(
            hidden_returned_rows=selection.returned,
            hidden_needed_rows=selection.needed,
            hidden_selection_resubmits=int(selection.stale is not None),
        )
    observations = {}
    for name in ("queue", "prefill", "d2h_wait", "serialize", "service"):
        value = headers.get(f"X-OPD-{name.replace('_', '-')}-S")
        if value is not None:
            observations[f"teacher_{name}_s"] = float(value)
            observations[f"teacher/{teacher_id}/{name}_s"] = float(value)
    peak = headers.get("X-OPD-Rank0-Peak-Allocated-Bytes")
    if peak is not None:
        observations["teacher_rank0_peak_allocated_gib"] = int(peak) / 1024**3
    return counters, observations
