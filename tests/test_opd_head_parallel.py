"""DP vocabulary ownership. Also runnable with torchrun --standalone --nproc-per-node=2/4."""

import json
import os
from argparse import Namespace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.opd.head_parallel import HeadParallel, HeadRows, _layout
from slime.opd.linear_kl import Workspace, fused_linear_reverse_kl
from slime.opd.megatron import _load_targets

NUM_GPUS = 0


def test_node_and_parameter_boundaries():
    dp = list(range(4))
    assert _layout(2, [(i % 2, dp, dp) for i in dp]) == [[0, 2], [1, 3]]
    with pytest.raises(ValueError, match="node-local"):
        _layout(2, [(int(i == 3), dp, dp) for i in dp])
    with pytest.raises(ValueError, match="divide DP"):
        _layout(3, [(0, dp, dp) for _ in dp])
    with pytest.raises(ValueError, match="subset"):
        _layout(2, [(0, dp, [i]) for i in dp])


def _check(hp, tp, device, dtype, tied, case):
    rank, world = hp.rank, hp.size
    vocab = 251
    count = hp.shard_size(vocab)
    start = rank * count
    padded = 256 if tied else vocab
    # Reversed local teacher order, missing teachers, and whole empty ranks.
    names = ("ba", "a", "b", "ab")[rank] if case == "mixed" else "ab"[rank % 2]
    teachers = {"a": 48, "b": 64}
    torch.manual_seed(379)
    weight = (torch.randn(padded, 32, device=device, dtype=dtype) * 0.03).requires_grad_()
    weight.zero_out_wgrad = True
    weight.main_grad = torch.zeros_like(weight)
    full = {k: torch.randn(256, h, dtype=dtype, device=device) * 0.03 for k, h in teachers.items()}
    # Invalid teacher columns have large values and must make no contribution.
    for w in full.values():
        w[vocab:].fill_(100)
    torch.manual_seed(150 + rank)
    samples, inputs, hidden, masks = [], [], {}, []
    for i, name in enumerate(names):
        key = str(i)
        samples.append(dict(teacher_id=name, version="1", request_id=key, endpoint="http://local"))
        mask = torch.arange(7) < (2 + rank + i)
        if case == "empty" or (case == "uneven" and rank == 0):
            mask.zero_()
        inputs.append((torch.arange(9), mask))
        masks.append(mask)
        hidden[key] = torch.randn(7, teachers[name], dtype=dtype)
    batch = dict(
        opd_targets=samples,
        _opd_cpu_inputs=inputs,
        total_lengths=[9] * len(names),
        response_lengths=[7] * len(names),
    )

    def head(t, shard, r, **kw):
        assert r == rank and len(shard) == count
        return full[t["teacher_id"]][start : start + count]

    runtime = Namespace(
        cfg=dict(teachers=teachers, head_parallel_size=world),
        identity=dict(vocab_size=vocab),
        teacher_hashes={(k, "1"): k * 64 for k in teachers},
        head_parallel=hp,
        head=head,
        # Targets.hidden returns only the rows selected by the final mask.
        hidden=lambda t, tokens, n, mask=None: hidden[t["request_id"]][
            torch.tensor(list(mask), dtype=torch.bool) if mask is not None else slice(None)
        ],
    )
    groups = _load_targets(runtime, batch, weight, tp, 0)
    assert [head.shape[1] for _, _, head, _ in groups] == [48, 64]
    length = len(names) * 9
    embedding_ids = torch.arange(length, device=device) + rank
    base = torch.randn(length, 32, device=device, dtype=dtype)
    scale = (torch.rand(length, device=device, dtype=dtype) + 0.1) / 4096
    ref_w = weight.detach().clone().requires_grad_()
    ref_h = base + ref_w[embedding_ids] if tied else base.detach().clone().requires_grad_()
    ref_h.retain_grad()
    expected = torch.zeros(length, device=device, dtype=dtype)
    for i, name in enumerate(names):
        sel = masks[i].nonzero().flatten()
        idx = (sel + i * 9 + 1).to(device)
        p = (ref_h[idx] @ ref_w[:vocab].t()).log_softmax(-1)
        q = (hidden[str(i)][sel].to(device) @ full[name][:vocab].t()).log_softmax(-1)
        expected = expected.index_copy(0, idx, (p.exp() * (p - q)).sum(-1))
    (expected * scale).sum().backward()
    dist.all_reduce(ref_w.grad)
    errors = torch.zeros(3, device=device, dtype=torch.float64)
    for eager in (True, False):
        weight.main_grad.zero_()
        weight.grad = None
        weight.grad_added_to_main_grad = False
        h = base + weight[embedding_ids] if tied else base.detach().clone().requires_grad_()
        h.retain_grad()
        actual = torch.zeros_like(expected)
        ws = Workspace()
        for idx, th, tw, partition in groups:
            entropy = {"student": None}
            values = fused_linear_reverse_kl(
                h[idx],
                weight,
                th,
                tw,
                vocab_size=vocab,
                chunk_tokens=3,
                head_rows=partition,
                workspace=ws,
                accumulate_main_grad=True,
                row_weights=scale[idx] if eager else None,
                entropy=entropy,
            )
            p = (h[idx].detach() @ weight.detach()[:vocab].t()).log_softmax(-1)
            torch.testing.assert_close(entropy["student"], -(p.exp() * p).sum(-1), atol=2e-5, rtol=1e-5)
            actual = actual.index_copy(0, idx, values)
        (actual * scale).sum().backward()
        assert weight.grad_added_to_main_grad
        assert not weight.main_grad[:start].count_nonzero()
        assert not weight.main_grad[start + count :].count_nonzero()
        assert not weight.main_grad[vocab:].count_nonzero()
        assert all(v["s"].shape[1] <= count for v in ws.buffers.values())
        # Mirror Megatron's tied-embedding hook and dense DP summation.
        if tied:
            weight.main_grad.add_(weight.grad)
        dist.all_reduce(weight.main_grad)
        for j, (a, b) in enumerate([(actual, expected), (h.grad, ref_h.grad), (weight.main_grad, ref_w.grad)]):
            errors[j] = torch.maximum(errors[j], (a.detach() - b.detach()).abs().max())
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            json.dumps(dict(world=world, dtype=str(dtype), case=case, tied=tied, max_abs=errors.tolist())),
            flush=True,
        )
    limits = [2e-6, 1e-8, 1e-9] if dtype == torch.float32 else [1e-12] * 3
    assert all(v < lim for v, lim in zip(errors.tolist(), limits, strict=True)), errors


def _check_upstream(hp, device):
    # A probe with gradients disabled may gather rows, but must not touch
    # main_grad. Only the row owner sees its altered upstream in backward.
    torch.manual_seed(100)
    weight = torch.randn(17, 8, device=device, requires_grad=True)
    weight.main_grad = torch.zeros_like(weight)
    weight.zero_out_wgrad = True
    n = hp.rank + 1
    h = torch.randn(n, 8, device=device, requires_grad=True)
    th = torch.randn(n, 12, device=device)
    tw = torch.randn(hp.shard_size(17), 12, device=device)
    w = torch.full((n,), 0.1 * n, device=device)
    options = dict(accumulate_main_grad=True, row_weights=w, head_rows=HeadRows(hp, tuple(range(1, hp.size + 1))))
    with torch.no_grad():
        probe = fused_linear_reverse_kl(h, weight, th, tw, **options)
        assert not weight.main_grad.count_nonzero()
    values = fused_linear_reverse_kl(h, weight, th, tw, **options)
    torch.testing.assert_close(values, probe, atol=0, rtol=0)
    written = weight.main_grad.clone()
    assert written.count_nonzero()
    if hp.rank == 0:
        with pytest.raises(RuntimeError, match="upstream mismatch"):
            values.backward(w * 2)
    else:
        values.backward(w)
    assert torch.equal(written, weight.main_grad)


def _check_tilelang(hp, device):
    # Exercise Megatron's BF16 projection / FP32 main_grad path and a
    # partially padded shard against g=1 with the same vocabulary padding.
    torch.manual_seed(870)
    vocab = 255
    n = hp.rank * 3
    counts = tuple(3 * r for r in range(hp.size))

    def rand(rows, width):
        return torch.randn(rows, width, dtype=torch.bfloat16, device=device) * 0.03

    weight = rand(256, 32).requires_grad_()
    weight.zero_out_wgrad = True
    teacher = rand(256, 96)
    torch.manual_seed(781 + hp.rank)
    h = rand(n, 32).requires_grad_()
    th = rand(n, 96)
    upstream = torch.rand(n, device=device) / 4096
    reports = []
    for parallel in [False, True]:
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        kl = fused_linear_reverse_kl(
            h,
            weight,
            th,
            teacher.chunk(hp.size)[hp.rank] if parallel else teacher,
            vocab_size=vocab,
            backend="tilelang",
            chunk_tokens=5,
            row_weights=upstream,
            accumulate_main_grad=True,
            head_rows=HeadRows(hp, counts) if parallel else None,
        )
        dh, _ = torch.autograd.grad(kl, (h, weight), upstream)
        dist.all_reduce(weight.main_grad)
        reports.append((kl, dh, weight.main_grad))
    errors = torch.stack(
        [
            (x.float() - y.float()).abs().max() if x.numel() else x.new_zeros((), dtype=torch.float32)
            for x, y in zip(*reports, strict=True)
        ]
    ).detach()
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    if hp.rank == 0:
        print("TileLang BF16 vs g=1 max_abs", errors.tolist(), flush=True)
    assert all(e <= lim for e, lim in zip(errors.tolist(), [2e-6, 1e-8, 1e-9], strict=True))


def _worker(rank, world, rendezvous, cuda):
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    try:
        control = dist.new_group(backend="gloo") if cuda else dist.group.WORLD
        hp = HeadParallel(dist.group.WORLD, control, None, rank, world)
        for r in range(world):
            singleton = dist.new_group([r], backend="gloo")
            if r == rank:
                tp = singleton
        with pytest.raises(ValueError, match="microbatch"):
            hp.check_schedule({"micro_batch_indices": [[]] * (rank + 1)})
        with pytest.raises(ValueError, match="microbatch"):
            hp.check_schedule({"micro_batch_indices": [[], []], "num_microbatches": [2] if rank else [1, 1]})
        with pytest.raises(RuntimeError, match="failed"):
            hp.align("injected" if rank == 0 else None, [], [])
        with pytest.raises(ValueError, match="hash"):
            hp.align(None, [rank], [0])
        _check_upstream(hp, device)
        for tied in [False, True]:
            for case in ["mixed", "uneven", "empty", "different"]:
                _check(hp, tp, device, torch.float32 if cuda else torch.float64, tied, case)
        if cuda:
            _check_tilelang(hp, device)
    finally:
        dist.destroy_process_group()


def test_head_parallel_gloo(tmp_path):
    mp.spawn(_worker, args=(2, "file://" + str(tmp_path / "head"), False), nprocs=2, join=True)


if __name__ == "__main__":
    _worker(int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]), "env://", True)
