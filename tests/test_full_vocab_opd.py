"""Full-vocabulary KL value, gradient, masking and workspace regression tests."""

import pytest
import torch

from slime.opd.linear_kl import Workspace, fused_linear_reverse_kl

NUM_GPUS = 0


@pytest.mark.parametrize("chunk", [1, 4, 32])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_dense_loss_and_gradients(chunk, temperature):
    torch.manual_seed(19)
    h = torch.randn(9, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(17, 5, dtype=torch.float64, requires_grad=True)
    th, tw = torch.randn_like(h), torch.randn_like(w)
    upstream = torch.randn(9, dtype=torch.float64)
    p = (h @ w[:13].t() / temperature).log_softmax(-1)
    q = (th @ tw[:13].t() / 1.3).log_softmax(-1)
    expected = (p.exp() * (p - q)).sum(-1)
    ref_grad = torch.autograd.grad((expected * upstream).sum(), (h, w))
    loss = fused_linear_reverse_kl(
        h, w, th, tw, vocab_size=13, chunk_tokens=chunk, student_temperature=temperature, teacher_temperature=1.3
    )
    grads = torch.autograd.grad((loss * upstream).sum(), (h, w))
    torch.testing.assert_close(loss, expected)
    for actual, ref in zip(grads, ref_grad, strict=True):
        torch.testing.assert_close(actual, ref)
    assert torch.count_nonzero(grads[1][13:]) == 0


def test_inflight_graphs_reuse_scratch_without_corruption():
    torch.manual_seed(8)
    w = torch.randn(11, 3, dtype=torch.float64, requires_grad=True)
    h = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    workspace = Workspace()
    teacher = torch.randn_like(w)
    a = fused_linear_reverse_kl(h, w, h.detach(), teacher, chunk_tokens=3, workspace=workspace)
    b = fused_linear_reverse_kl(h, w, h.detach(), teacher * 2, chunk_tokens=3, workspace=workspace)
    (a.sum() + b.sum()).backward()
    actual = w.grad.clone()
    w.grad = None
    p = (h @ w.t()).log_softmax(-1)
    q1 = (h.detach() @ teacher.t()).log_softmax(-1)
    q2 = (h.detach() @ (teacher * 2).t()).log_softmax(-1)
    (p.exp() * (2 * p - q1 - q2)).sum().backward()
    torch.testing.assert_close(w.grad, actual)
    assert len(workspace.buffers) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vocab,valid", [(2053, 2001), (4096, 4096), (512, 0)])
def test_tilelang_statistics_and_gradient(vocab, valid):
    from slime.opd.linear_kl import _gradient, _stats

    if valid == 0:
        s = torch.randn(5, vocab, device="cuda")
        t = torch.randn_like(s)
        actual, stats = _stats(s, t, valid, None, "torch")
        assert torch.isfinite(actual).all() and torch.isfinite(stats).all()
        return
    torch.manual_seed(7)
    s = torch.randn(5, vocab, device="cuda")
    t = torch.randn_like(s)
    ref, stats = _stats(s.clone(), t.clone(), valid, None, "torch")
    actual, actual_stats = _stats(s.clone(), t.clone(), valid, None, "tilelang")
    torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual_stats, stats, atol=2e-5, rtol=2e-5)
    upstream = torch.randn(5, device="cuda")
    ref_grad = _gradient(s.clone(), t.clone(), valid, stats, upstream, 0.7, "torch")
    grad = _gradient(s.clone(), t.clone(), valid, actual_stats, upstream, 0.7, "tilelang")
    torch.testing.assert_close(grad, ref_grad, atol=1e-7, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tilelang_linear_backward():
    torch.manual_seed(18)
    h = torch.randn(19, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(1027, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    th, tw = torch.randn_like(h), torch.randn_like(w)
    ref = fused_linear_reverse_kl(h, w, th, tw, vocab_size=1001, chunk_tokens=8)
    grad = torch.autograd.grad(ref.sum(), (h, w))
    actual = fused_linear_reverse_kl(h, w, th, tw, vocab_size=1001, chunk_tokens=8, backend="tilelang")
    actual_grad = torch.autograd.grad(actual.sum(), (h, w))
    torch.testing.assert_close(actual, ref, atol=1e-4, rtol=2e-5)
    for a, b in zip(actual_grad, grad, strict=True):
        torch.testing.assert_close(a, b, atol=0.03125, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend,bytes_per_logit", [("torch", 10), ("tilelang", 4)])
def test_bf16_workspace_and_temperature(backend, bytes_per_logit):
    torch.manual_seed(17)
    h = torch.randn(23, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1027, 64, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    th, tw = torch.randn_like(h), torch.randn_like(w) * 0.1
    upstream = torch.randn(23, device="cuda")
    p = ((h @ w.t())[:, :999].float() / 0.7).log_softmax(-1)
    q = ((th @ tw.t())[:, :999].float() / 1.3).log_softmax(-1)
    expected = (p.exp() * (p - q)).sum(-1)
    reference = torch.autograd.grad(expected, (h, w), upstream)
    workspace = Workspace()
    loss = fused_linear_reverse_kl(
        h,
        w,
        th,
        tw,
        vocab_size=999,
        student_temperature=0.7,
        teacher_temperature=1.3,
        backend=backend,
        workspace=workspace,
        chunk_tokens=8,
    )
    grads = torch.autograd.grad(loss, (h, w), upstream)
    torch.testing.assert_close(loss, expected, atol=3e-6, rtol=1e-5)
    for actual, ref in zip(grads, reference, strict=True):
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.03)
    assert not grads[1][999:].count_nonzero()
    (buffers,) = workspace.buffers.values()
    assert sum(t.nbytes for t in buffers.values()) == 8 * 1027 * bytes_per_logit


@pytest.mark.parametrize("backend", ["cpu", "torch", "tilelang"])
def test_fused_backward_matches_recompute_and_reuses_workspace(backend, monkeypatch):
    from slime.opd import linear_kl

    cuda = backend != "cpu"
    if cuda and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(13)
    device, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float64)
    h = torch.randn(23, 64, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(1024, 64, device=device, dtype=dtype) * 0.1).requires_grad_()
    th, tw = torch.randn_like(h), torch.randn_like(w) * 0.1
    seed = torch.randn_like(w, dtype=torch.float32 if cuda else dtype) * 1e-5
    upstream = torch.randn(23, device=device, dtype=seed.dtype) / 200
    upstream[::5] = 0
    w.zero_out_wgrad = True
    workspace = Workspace()
    projections = 0
    project = linear_kl._project

    def count_projections(*args):
        nonlocal projections
        projections += 1
        return project(*args)

    monkeypatch.setattr(linear_kl, "_project", count_projections)
    results = []
    for fused in (False, True):
        projections = 0
        w.main_grad = seed.clone()
        w.grad_added_to_main_grad = False
        kl = fused_linear_reverse_kl(
            h,
            w,
            th,
            tw,
            vocab_size=999,
            student_temperature=0.7,
            teacher_temperature=1.3,
            backend=backend if cuda else "torch",
            workspace=workspace,
            chunk_tokens=8,
            accumulate_main_grad=True,
            row_weights=upstream if fused else None,
        )
        assert projections == 6
        assert not w.grad_added_to_main_grad
        assert torch.equal(w.main_grad, seed) is not fused
        after_forward = w.main_grad.clone()
        dh, dummy = torch.autograd.grad(kl, (h, w), upstream)
        assert projections == (6 if fused else 12)
        assert w.grad_added_to_main_grad and not dummy.count_nonzero()
        assert dh.dtype == dtype and not dh[::5].count_nonzero()
        if fused:
            assert torch.equal(w.main_grad, after_forward)
        results.append((kl, dh, w.main_grad))
    for old, new in zip(*results, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    (buffers,) = workspace.buffers.values()
    assert sum(t.nbytes for t in buffers.values()) == 8 * 1024 * {"tilelang": 4, "torch": 10, "cpu": 16}[backend]


def test_fused_backward_guards_and_mismatched_upstream():
    h = torch.randn(3, 5, requires_grad=True)
    w = torch.randn(7, 5, requires_grad=True)
    w.main_grad = torch.zeros_like(w)
    th, tw = torch.randn_like(h), torch.randn_like(w)
    options = dict(accumulate_main_grad=True, row_weights=torch.full((3,), 1e-9))
    with torch.no_grad():
        fused_linear_reverse_kl(h, w, th, tw, **options)
    fused_linear_reverse_kl(h.detach(), w, th, tw, **options)
    assert not w.main_grad.count_nonzero()
    with pytest.raises(ValueError, match="row_weights"):
        fused_linear_reverse_kl(h, w, th, tw, accumulate_main_grad=True, row_weights=torch.ones(2))
    values = fused_linear_reverse_kl(h, w, th, tw, **options)
    assert w.main_grad.count_nonzero()
    accumulated = w.main_grad.clone()
    with pytest.raises(RuntimeError, match="upstream mismatch"):
        values.backward(torch.zeros_like(values))
    assert torch.equal(w.main_grad, accumulated) and w.grad is None and h.grad is None


def test_teacher_wider_than_student():
    torch.manual_seed(67)
    h = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
    w = torch.randn(64, 8, dtype=torch.float64, requires_grad=True)
    th = torch.randn(7, 24, dtype=torch.float64)
    tw = torch.randn(64, 24, dtype=torch.float64)
    weights = torch.randn(7, dtype=torch.float64)
    p, q = (h @ w[:61].T).log_softmax(-1), (th @ tw[:61].T).log_softmax(-1)
    expected = (p.exp() * (p - q)).sum(-1)
    dh, dw = torch.autograd.grad(expected, (h, w), weights)
    w.main_grad = torch.zeros_like(w)
    actual = fused_linear_reverse_kl(
        h, w, th, tw, vocab_size=61, chunk_tokens=3, accumulate_main_grad=True, row_weights=weights
    )
    actual.backward(weights)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(h.grad, dh)
    torch.testing.assert_close(w.main_grad, dw)
