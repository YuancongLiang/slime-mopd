"""Teacher row selection: protocol, teacher store/HTTP and rollout submission (CPU only)."""

import asyncio
from argparse import Namespace

import httpx
import pytest
import torch
from aiohttp import web
from safetensors.torch import save

from slime.agent.aiohttp_threaded import run_app_in_thread
from slime.opd.protocol import (
    ROW_SELECTION,
    encode_rows,
    read_tensor_response,
    request_id,
    resolve_selection,
    rows_flags,
    selection_flags,
    validate_rows,
)
from slime.opd.rollout import _ROW_SELECTION, reward_func
from slime.opd.teacher_server import TargetStore, _job_rows, _prediction_rows, _response_hidden, build_app

NUM_GPUS = 0


def flags(*values):
    return bytes(values)


@pytest.mark.parametrize(
    ("mask", "rows"),
    [
        ([], []),
        ([0, 0, 0], []),
        ([1, 1, 1], [[0, 3]]),
        ([0, 1, 1, 0, 1], [[1, 3], [4, 5]]),
        ([1, 0, 1, 0, 1, 1], [[0, 1], [2, 3], [4, 6]]),
        ([2, 0, -1], [[0, 1], [2, 3]]),
    ],
)
def test_encode_rows_is_canonical(mask, rows):
    encoded = encode_rows(selection_flags(mask))
    assert encoded == rows
    assert validate_rows(encoded, len(mask)) == sum(1 for v in mask if v)
    assert rows_flags(encoded, len(mask)) == selection_flags(mask)


@pytest.mark.parametrize(
    "rows",
    [
        [[1, 1]],  # empty range
        [[2, 3], [0, 1]],  # unsorted
        [[0, 2], [1, 3]],  # overlapping
        [[0, 2], [2, 3]],  # adjacent ranges must be merged
        [[0, 6]],  # outside the response
        [[-1, 2]],
        [[0, True]],
        [[0.0, 2]],
        [(0, 2)],
        "0:2",
    ],
)
def test_validate_rows_rejects_non_canonical(rows):
    with pytest.raises(ValueError):
        validate_rows(rows, 5)


def test_selection_flags_rejects_non_binary_bytes():
    with pytest.raises(ValueError):
        selection_flags(b"\x00\x02")


def test_request_id_binds_rows_and_keeps_legacy_digest():
    tokens = [1, 2, 3, 4, 5]
    legacy = request_id("a", "v1", tokens, 3)
    assert legacy == request_id("a", "v1", tokens, 3, None)
    assert request_id("a", "v1", tokens, 3, [[0, 3]]) != legacy
    assert request_id("a", "v1", tokens, 3, [[0, 1]]) != request_id("a", "v1", tokens, 3, [[1, 2]])


def target(rows=None, tokens=(1, 2, 3, 4, 5, 6), length=4):
    key = request_id("a", "v1", list(tokens), length, rows)
    result = dict(teacher_id="a", version="v1", endpoint="http://t", request_id=key)
    if rows is not None:
        result["rows"] = rows
    return result


def test_resolve_legacy_target():
    tokens = [1, 2, 3, 4, 5, 6]
    full = resolve_selection(target(), tokens, 4, flags(1, 1, 1, 1))
    assert (full.returned, full.read, full.needed, full.stale) == (4, None, 4, None)
    part = resolve_selection(target(), tokens, 4, flags(0, 1, 1, 0))
    assert (part.returned, part.read, part.needed) == (4, flags(0, 1, 1, 0), 2)
    assert resolve_selection(target(), tokens, 4).returned == 4
    with pytest.raises(ValueError, match="does not match"):
        resolve_selection(target(), [9, 2, 3, 4, 5, 6], 4)


def test_resolve_selected_target_subset_equal_and_superset():
    tokens = [1, 2, 3, 4, 5, 6]
    submitted = target([[1, 3]])
    same = resolve_selection(submitted, tokens, 4, flags(0, 1, 1, 0))
    assert (same.request, same.returned, same.read, same.needed, same.stale) == (submitted, 2, None, 2, None)
    # A postprocessor dropped row 2: keep only the first returned row.
    subset = resolve_selection(submitted, tokens, 4, flags(0, 1, 0, 0))
    assert (subset.returned, subset.read, subset.needed, subset.stale) == (2, flags(1, 0), 1, None)
    # Row 3 was never computed: request exactly the final mask.
    superset = resolve_selection(submitted, tokens, 4, flags(0, 1, 1, 1))
    assert superset.request["rows"] == [[1, 4]]
    assert superset.request["request_id"] == request_id("a", "v1", tokens, 4, [[1, 4]])
    assert (superset.returned, superset.read, superset.needed) == (3, None, 3)
    assert superset.stale == submitted["request_id"]
    assert submitted["rows"] == [[1, 3]]  # The original descriptor is not mutated.
    # Rows were dropped from the target, e.g. forged or truncated in transit.
    forged = dict(submitted, rows=[[1, 2]])
    with pytest.raises(ValueError, match="does not match"):
        resolve_selection(forged, tokens, 4, flags(0, 1, 0, 0))


def test_resolve_skipped_target():
    tokens = [1, 2, 3, 4, 5, 6]
    skipped = target([])
    none = resolve_selection(skipped, tokens, 4, flags(0, 0, 0, 0))
    assert (none.returned, none.needed, none.stale) == (0, 0, None)
    needed = resolve_selection(skipped, tokens, 4, flags(0, 0, 1, 0))
    assert needed.request["rows"] == [[2, 3]] and needed.stale == skipped["request_id"]


INFO = {"teacher_id": "a", "version": "v1", "vocab_size": 20, "hidden_size": 8, "head_hash": "a" * 64}


def payload(tokens=(1, 2, 3, 4, 5, 6), length=4, rows=None):
    result = dict(teacher_id="a", version="v1", tokens=list(tokens), response_length=length)
    result["request_id"] = request_id("a", "v1", result["tokens"], length, rows)
    if rows is not None:
        result["rows"] = rows
    return result


def test_target_store_budgets_selected_rows():
    # Fits 1 selected row (16 bytes + overhead) but not the full response (64 bytes).
    overhead = 6 * 40 + 65536
    store = TargetStore(INFO, overhead + 2 * 8 * 2, 4, 100, 3600)
    with pytest.raises(ValueError, match="byte budget"):
        store.submit(payload())
    key = store.submit(payload(rows=[[1, 3]]))
    assert store.reserved == overhead + 2 * 8 * 2
    assert store.entries[key]["rows"] == 2
    assert store.entries[key]["payload"]["rows"] == [[1, 3]]
    (job_key, job), = store.next_lanes(0, 1)[0]
    assert job_key == key and _job_rows(job) == 2
    store.finish(key, b"x")
    assert store.counters["returned_rows"] == 2 and store.counters["response_tokens"] == 4


@pytest.mark.parametrize(
    ("rows", "match"),
    [([], "Empty row selection"), ([[1, 1]], "rows must"), ([[3, 5]], "rows must"), ([[0, 1], [1, 2]], "rows must")],
)
def test_target_store_rejects_invalid_rows(rows, match):
    store = TargetStore(INFO, 1 << 20, 4, 100, 3600)
    with pytest.raises(ValueError, match=match):
        store.submit(payload(rows=rows))


def test_target_store_rejects_digest_without_rows():
    store = TargetStore(INFO, 1 << 20, 4, 100, 3600)
    forged = payload(rows=[[1, 3]]) | {"request_id": request_id("a", "v1", [1, 2, 3, 4, 5, 6], 4)}
    with pytest.raises(ValueError, match="digest"):
        store.submit(forged)


def test_prediction_rows_match_full_response_rows():
    torch.manual_seed(0)
    hidden = torch.randn(1, 13, 8)
    totals, lengths = [6, 7], [4, 3]
    full = _response_hidden(hidden, totals, lengths)
    selections = [[[0, 1], [2, 4]], None]
    selected = _response_hidden(hidden, totals, lengths, selections)
    assert [t.shape[0] for t in selected] == [3, 3]
    assert torch.equal(selected[0], full[0][[0, 2, 3]])
    assert torch.equal(selected[1], full[1])
    assert _prediction_rows(hidden, totals, lengths, [[[3, 4]], [[0, 1]]]).shape == (2, 8)


def test_selected_rows_http_roundtrip():
    store = TargetStore(INFO, 1 << 20, 4, 100, 3600)
    handle = run_app_in_thread(build_app(store, torch.zeros(20, 8, dtype=torch.bfloat16)), host="127.0.0.1", port=0)
    url = f"http://127.0.0.1:{handle.port}"
    rows = torch.randn(2, 8, dtype=torch.bfloat16)
    try:
        with httpx.Client(trust_env=False) as client:
            job = payload(rows=[[1, 3]])
            assert client.post(url + "/submit", json=job).status_code == 202
            bad = payload(rows=[[1, 1]])
            assert client.post(url + "/submit", json=bad).status_code == 400
            key, _ = store.next()
            store.finish(key, save({"hidden": rows}))
            with client.stream("GET", url + "/result/" + key) as response:
                assert response.headers["X-OPD-Rows"] == "2"
                assert response.headers["X-OPD-Request-Id"] == key
                torch.testing.assert_close(read_tensor_response(response, "hidden", (2, 8), 65536), rows)
            # Learner-side subset read of the returned rows.
            with client.stream("GET", url + "/result/" + key) as response:
                kept = read_tensor_response(response, "hidden", (2, 8), 65536, flags(0, 1))
            torch.testing.assert_close(kept, rows[1:])
    finally:
        handle.stop()


class FakeTeacher:
    def __init__(self, features):
        self.features = features
        self.submissions = []
        self.infos = 0

    async def handle(self, req):
        if req.path == "/info":
            self.infos += 1
            return web.json_response(INFO | ({"features": self.features} if self.features is not None else {}))
        payload = await req.json()
        self.submissions.append(payload)
        return web.json_response({"request_id": payload["request_id"]}, status=202)


@pytest.fixture
def rollout_teacher(request):
    service = FakeTeacher(request.param)
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", service.handle)
    handle = run_app_in_thread(app, host="127.0.0.1", port=0)
    _ROW_SELECTION.clear()
    try:
        yield service, f"http://127.0.0.1:{handle.port}"
    finally:
        _ROW_SELECTION.clear()
        handle.stop()


def rollout_args(endpoint, mode="auto"):
    return Namespace(
        opd_resolved={
            "domain_key": "domain",
            "domains": {"math": {"teacher": "a"}},
            "teachers": {"a": {"version": "v1", "endpoints": [endpoint]}},
            "max_context_tokens": 100,
            "timeout_seconds": 5,
            "row_selection": mode,
        }
    )


def rollout_sample(mask, index=0):
    return Namespace(
        metadata={"domain": "math"},
        multimodal_inputs=None,
        multimodal_train_inputs=None,
        tokens=[1, 2, 3, 4, 5, 6],
        response_length=4,
        loss_mask=mask,
        index=index,
    )


@pytest.mark.parametrize("rollout_teacher", [[ROW_SELECTION]], indirect=True)
def test_rollout_submits_selected_rows_and_skips_masked(rollout_teacher):
    service, endpoint = rollout_teacher
    args = rollout_args(endpoint)
    sample = rollout_sample([0, 1, 1, 0])
    sample.reward = None
    assert asyncio.run(reward_func(args, sample)) == 0.0
    assert sample.metadata["reward_valid"] is False
    sent = service.submissions[-1]
    assert sent["rows"] == [[1, 3]] and sample.opd_target["rows"] == [[1, 3]]
    assert sent["request_id"] == sample.opd_target["request_id"] == request_id("a", "v1", sample.tokens, 4, [[1, 3]])
    metrics = sample.metadata["opd_metrics"]
    assert (metrics["teacher_selected_rows"], metrics["teacher_response_rows"]) == (2, 4)
    assert (metrics["teacher_skipped"], metrics["teacher_row_selection_fallback"]) == (0, 0)
    # Missing loss_mask means every response token is supervised.
    unmasked = rollout_sample(None, 1)
    asyncio.run(reward_func(args, unmasked))
    assert service.submissions[-1]["rows"] == [[0, 4]]
    # Fully masked: no submission, and an explicit empty selection for the learner.
    count = len(service.submissions)
    masked = rollout_sample([0, 0, 0, 0], 2)
    asyncio.run(reward_func(args, masked))
    assert len(service.submissions) == count
    assert masked.opd_target["rows"] == [] and masked.metadata["opd_metrics"]["teacher_skipped"] == 1
    assert service.infos == 1  # Capability lookups are cached per endpoint.
    with pytest.raises(ValueError, match="loss_mask length"):
        asyncio.run(reward_func(args, rollout_sample([1, 1])))


@pytest.mark.parametrize("rollout_teacher", [None], indirect=True)
def test_rollout_falls_back_for_legacy_teacher(rollout_teacher):
    service, endpoint = rollout_teacher
    sample = rollout_sample([0, 1, 1, 0])
    asyncio.run(reward_func(rollout_args(endpoint), sample))
    assert "rows" not in service.submissions[-1] and "rows" not in sample.opd_target
    assert sample.opd_target["request_id"] == request_id("a", "v1", sample.tokens, 4)
    assert sample.metadata["opd_metrics"]["teacher_row_selection_fallback"] == 1
    assert sample.metadata["opd_metrics"]["teacher_skipped"] == 0
    with pytest.raises(ValueError, match="does not support row selection"):
        asyncio.run(reward_func(rollout_args(endpoint, "required"), rollout_sample([0, 1, 1, 0])))


@pytest.mark.parametrize("rollout_teacher", [[ROW_SELECTION]], indirect=True)
def test_rollout_off_keeps_full_response(rollout_teacher):
    service, endpoint = rollout_teacher
    sample = rollout_sample([0, 1, 1, 0])
    asyncio.run(reward_func(rollout_args(endpoint, "off"), sample))
    assert "rows" not in service.submissions[-1] and service.infos == 0


@pytest.mark.parametrize("rollout_teacher", [[ROW_SELECTION]], indirect=True)
def test_concurrent_rollout_probes_once(rollout_teacher):
    service, endpoint = rollout_teacher
    args = rollout_args(endpoint)
    samples = [rollout_sample([1, 0, 1, 0], i) for i in range(16)]
    assert asyncio.run(reward_func(args, samples)) == [0.0] * len(samples)
    assert len(service.submissions) == len(samples)
    assert service.infos == 1
