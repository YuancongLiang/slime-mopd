from types import SimpleNamespace

import pytest
import torch

from slime.backends.megatron_utils.policy_head import policy_head, response_statistics, validate_policy_head


def batch(device):
    return dict(
        total_lengths=[4, 2, 3],
        response_lengths=[2, 0, 1],
        unconcat_tokens=[torch.tensor(t, device=device) for t in ([1, 2, 4, 3], [3, 1], [2, 4, 0])],
        loss_masks=[torch.tensor(t, device=device) for t in ([1, 0], [], [1])],
    )


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_policy_main_grad(device, tied):
    torch.manual_seed(7)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    w = torch.nn.Parameter(torch.randn(16, 32, dtype=dtype, device=device))
    w.main_grad = torch.ones_like(w, dtype=torch.float32)
    w.zero_out_wgrad = tied
    h = torch.randn(11, 1, 32, dtype=dtype, device=device, requires_grad=True)
    data = batch(device)
    model = SimpleNamespace(
        share_embeddings_and_output_weights=tied,
        shared_embedding_or_output_weight=lambda: w,
        output_layer=SimpleNamespace(weight=None if tied else w, bias=None),
    )
    args = SimpleNamespace(vocab_size=13, policy_head_chunk_tokens=2, rollout_temperature=0.7)
    rows = [1, 2, 7]
    target = [4, 3, 0]
    x = h + w[:11, None] if tied else h
    z = (x[rows, 0] @ w[:13].T).float() / 0.7
    lp = z.log_softmax(-1)
    upstream = torch.tensor([0.2, 0.0, -0.7], device=device)
    ref = lp[range(3), target]
    dh, dw = torch.autograd.grad(ref @ upstream, (h, w), retain_graph=True)
    with policy_head(args, model, data):
        out, _ = model.output_layer.forward(x, weight=w if tied else None)
    assert not hasattr(model.output_layer, "forward")
    torch.testing.assert_close(ref, out.flatten(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(-(lp.exp() * lp).sum(-1), data["_policy_entropy"])
    (out.flatten() @ upstream).backward()
    assert w.grad_added_to_main_grad
    actual = w.main_grad - 1 + (w.grad.float() if tied else 0.0)
    torch.testing.assert_close(actual, dw.float(), atol=0.03 if device == "cuda" else 1e-6, rtol=0.01)
    torch.testing.assert_close(h.grad, dh, atol=0.016 if device == "cuda" else 1e-6, rtol=0.01)


def test_excludes_padding_and_rejects_invalid():
    w = torch.tensor([[-10001.0], [-10002.0], [100000.0]], requires_grad=True)
    h = torch.ones(2, 1, requires_grad=True)
    b = dict(
        total_lengths=[2], response_lengths=[1], unconcat_tokens=[torch.tensor([0, 0])], loss_masks=[torch.tensor([1])]
    )

    def run():
        return response_statistics(h, w, b, valid=2, chunk=1, temperature=1)

    stats = run()
    assert stats.log_probs.item() == pytest.approx(-0.31326166)
    assert stats.entropy.item() > 0
    b["unconcat_tokens"][0][-1] = 2
    with pytest.raises(ValueError, match="vocabulary"):
        run()
    b["loss_masks"][0].zero_()
    assert run().log_probs.item() == 0
    b.update(response_lengths=[0], loss_masks=[torch.empty(0)])
    run().log_probs.sum().backward()
    assert not h.grad.any() and not w.grad.any()


def test_policy_guard():
    args = SimpleNamespace(
        policy_head_chunk_tokens=7, rollout_temperature=1, use_rollout_logprobs=True, advantage_estimator="gspo"
    )
    validate_policy_head(args)
    for name, value in [
        ("use_opd", True),
        ("context_parallel_size", 2),
        ("use_score_centering", True),
        ("rollout_top_p", 0.9),
        ("entropy_coef", 0.01),
    ]:
        with pytest.raises(ValueError):
            validate_policy_head(SimpleNamespace(**vars(args), **{name: value}))
