"""Versioned, pickle-free hidden transport and model identity checks."""

import hashlib
import json
import math


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def request_id(teacher_id, version, tokens, response_length):
    return digest([teacher_id, version, tokens, response_length])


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
    if teacher.get("model_hash"):
        expected.pop("hidden_size", None)
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"Teacher {teacher_id} {key} mismatch: {info.get(key)!r} != {value!r}")
    if not isinstance(info.get("head_hash"), str) or len(info["head_hash"]) != 64:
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


def read_tensor_response(response, name, shape, max_bytes):
    """Compatibility reader for httpx. Only the current network chunk is retained."""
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

    tensor = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
    read_bf16(readinto, length, name, shape, max_bytes, memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
    if current or next(chunks, None):
        raise ValueError("Unexpected trailing teacher tensor data")
    return tensor


def download_metrics(headers, teacher_id, elapsed, polls, tokens, rows):
    """Use the same counter and latency names on both transport paths."""
    counters = {
        "hidden_ready_hits": int(polls == 1),
        "hidden_ready_misses": int(polls > 1),
        "hidden_ready_wait_s": elapsed,
        "hidden_download_bytes": int(headers["content-length"]),
        "teacher_input_tokens": tokens,
        "teacher_response_tokens": rows,
    }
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
