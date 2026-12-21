import pytest
import torch

from slime.observability.train_metric_utils import reduce_train_step_metrics
from slime.opd.linear_kl import fused_linear_reverse_kl

NUM_GPUS = 0


@pytest.mark.parametrize("backend", ["cpu", "torch", "tilelang"])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("scale", [1, 100])
def test_exact_entropy(backend, fused, scale):
    if backend != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = "cpu" if backend == "cpu" else "cuda"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    torch.manual_seed(341)
    n, valid = 13, 1901

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    h, w = (rand(n, 64) * scale).requires_grad_(), rand(2048, 64).requires_grad_()
    th, tw = rand(n, 128), rand(2048, 128)
    w.detach()[valid:] = tw[valid:] = 1000
    w.zero_out_wgrad = True
    upstream = torch.rand(n, device=device)
    reference = {}
    for name, x, a, temp in (("student", h, w, 0.8), ("teacher", th, tw, 1.3)):
        z = (x.detach() @ a.detach().T).float()[:, :valid] / temp
        p = z.log_softmax(-1)
        reference[name] = -(p.exp() * p).sum(-1)
    for keys in [(), ("teacher",), ("student",), ("student", "teacher")]:
        w.main_grad = torch.zeros_like(w, dtype=torch.float32)
        metrics = dict.fromkeys(keys)
        kl = fused_linear_reverse_kl(
            h,
            w,
            th,
            tw,
            vocab_size=valid,
            chunk_tokens=5,
            backend="torch" if backend == "cpu" else backend,
            student_temperature=0.8,
            teacher_temperature=1.3,
            entropy=metrics or None,
            accumulate_main_grad=True,
            row_weights=upstream if fused else None,
        )
        dh, _ = torch.autograd.grad(kl, (h, w), upstream)
        assert torch.isfinite(kl).all()
        state = [kl.detach(), dh, w.main_grad, (w.detach().float() - 1e-4 * w.main_grad).to(dtype)]
        if not keys:
            initial = state
        else:
            for actual, expected in zip(state, initial, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            for name, vec in metrics.items():
                assert not vec.requires_grad
                torch.testing.assert_close(vec, reference[name], atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("empty", [False, True])
def test_token_reduction(monkeypatch, empty):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda values, group: values.mul_(2))
    entries = [
        dict(
            keys=["opd_reverse_kl", "opd_student_entropy_sum", "opd_entropy_tokens"],
            values=torch.tensor([0.0, 1.0, 0 if empty else total, 0 if empty else count]),
        )
        for count, total in ((0, 0), (1, 2), (4, 5))
    ]
    result = reduce_train_step_metrics(
        entries, calculate_per_token_loss=False, step_global_batch_size=6, cp_size=1, dp_with_cp_group=None
    )
    assert result["opd_reverse_kl"] == 1
    assert result["opd_entropy_valid"] == int(not empty)
    assert result["opd_entropy_tokens"] == (0 if empty else 10)
    assert result.get("opd_student_entropy") == (None if empty else 1.4)
