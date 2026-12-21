"""Real CUDA/Megatron head tests without downloading a backbone checkpoint."""

import os
from argparse import Namespace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NUM_GPUS = 2


def _check_packed_targets(rank, group, weight):
    from slime.opd.megatron import _load_targets

    head_calls = []
    widths = {"a": 48, "b": 24}

    def head(target, weight, rank, *, reserved_bytes):
        head_calls.append(target["teacher_id"])
        assert reserved_bytes == (0 if target["teacher_id"] == "a" else weight.shape[0] * widths["a"] * 2)
        return weight.new_empty(weight.shape[0], widths[target["teacher_id"]])

    def hidden(target, tokens, length, *, mask):
        assert rank == 0
        values = torch.arange(tokens[0], tokens[0] + length, dtype=torch.bfloat16)
        return values[torch.tensor(list(mask), dtype=torch.bool)][:, None].expand(-1, widths[target["teacher_id"]])

    runtime = Namespace(
        head=head, hidden=hidden, cfg={"head_cache_bytes": 1 << 20, "teachers": {"a": {}, "b": {}}},
        teacher_hashes={("a", "1"): "a" * 64, ("b", "1"): "b" * 64},
    )
    masks = [torch.tensor([1, 0, 1]), torch.tensor([1, 0]), torch.tensor([0, 1])]
    inputs = [(torch.arange(4 * i, 4 * i + 4), mask) for i, mask in enumerate(masks)]
    batch = {
        "opd_targets": [dict(teacher_id=name, request_id=str(i), version="1") for i, name in enumerate("aba")],
        "_opd_cpu_inputs": inputs,
        "total_lengths": [4] * 3,
        "response_lengths": [3, 2, 2],
    }
    a, b = _load_targets(runtime, batch, weight, group, rank)
    assert head_calls == ["a", "b"]
    assert a[1].shape == (3, 48) and b[1].shape == (1, 24)
    assert a[0].tolist() == [0, 2, 10] and a[1][:, 0].tolist() == [0, 2, 9]
    assert b[0].tolist() == [5] and b[1][:, 0].tolist() == [4]
    for mask in masks:
        mask.zero_()
    groups = _load_targets(runtime, batch, weight, group, rank)
    assert all(len(rows) == len(values) == 0 for rows, values, _ in groups)
    widths["a"] += rank
    with pytest.raises(ValueError, match="Mismatched teacher"):
        _load_targets(runtime, batch, weight, group, rank)
    widths["a"] -= rank
    if rank:
        runtime.teacher_hashes["a", "1"] = "c" * 64
    with pytest.raises(ValueError, match="Mismatched teacher"):
        _load_targets(runtime, batch, weight, group, rank)
    runtime.teacher_hashes["a", "1"] = "a" * 64
    masks[0][0] = rank
    with pytest.raises(ValueError, match="Mismatched teacher"):
        _load_targets(runtime, batch, weight, group, rank)
    masks[0][0] = 0
    if rank == 0:
        runtime.hidden = None
    with pytest.raises(RuntimeError, match="target loading failed"):
        _load_targets(runtime, batch, weight, group, rank)


def _head_worker(rank, rendezvous, sp):
    torch.cuda.set_device(rank)
    from megatron.core import mpu
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.transformer_config import TransformerConfig
    from slime.opd.linear_kl import Workspace, fused_linear_reverse_kl
    from slime.opd.megatron import gather_hidden, head_forward

    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    mpu.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=sp,
            params_dtype=torch.bfloat16,
            bf16=True,
            use_cpu_initialization=True,
        )
        torch.manual_seed(44)
        layer = ColumnParallelLinear(32, 128, config=cfg, init_method=torch.nn.init.normal_, bias=False).cuda()
        full_weight = torch.randn(128, 32, device="cuda", dtype=torch.bfloat16)
        teacher_weight = torch.randn_like(full_weight)
        full_hidden = torch.randn(8, 1, 32, device="cuda", dtype=torch.bfloat16)
        teacher_hidden = torch.randn_like(full_hidden)
        layer.weight.data.copy_(full_weight.chunk(2)[rank])
        layer.weight.main_grad = torch.zeros_like(layer.weight, dtype=torch.float32)
        layer.weight.grad_added_to_main_grad = False
        layer.weight.zero_out_wgrad = True
        local_h = (full_hidden.chunk(2)[rank] if sp else full_hidden).clone().requires_grad_()
        model = Namespace(output_layer=layer)
        original_parameter = layer.weight
        original_state = set(layer.state_dict())

        def forward(head, input_, weight=None, **kwargs):
            h = gather_hidden(head, input_).squeeze(1)
            out = fused_linear_reverse_kl(
                h,
                head.weight,
                teacher_hidden.squeeze(1),
                teacher_weight.chunk(2)[rank].contiguous(),
                tp_group=mpu.get_tensor_model_parallel_group(),
                backend="tilelang",
                chunk_tokens=4,
                workspace=Workspace(),
                accumulate_main_grad=True,
                row_weights=torch.ones(h.shape[0], device=h.device),
            )
            return out, None

        with head_forward(model, forward):
            actual = layer(local_h)[0]
        actual.sum().backward()
        assert layer.weight is original_parameter
        assert set(layer.state_dict()) == original_state
        assert "forward" not in layer.__dict__
        assert layer.weight.grad_added_to_main_grad
        ref_h = full_hidden.squeeze(1).clone().requires_grad_()
        ref_w = full_weight.clone().requires_grad_()
        p = (ref_h @ ref_w.t()).float().log_softmax(-1)
        q = (teacher_hidden.squeeze(1) @ teacher_weight.t()).float().log_softmax(-1)
        expected = (p.exp() * (p - q)).sum(-1)
        dh, dw = torch.autograd.grad(expected.sum(), (ref_h, ref_w))
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(local_h.grad.squeeze(1), dh.chunk(2)[rank] if sp else dh, atol=0.063, rtol=0.04)
        torch.testing.assert_close(layer.weight.main_grad, dw.chunk(2)[rank].float(), atol=0.063, rtol=0.04)
        assert not layer.weight.grad.count_nonzero()
        if not sp:
            _check_packed_targets(rank, mpu.get_tensor_model_parallel_group(), layer.weight)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA GPUs required")
@pytest.mark.parametrize("sp", [False, True])
def test_megatron_main_grad_and_sp(tmp_path, sp):
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    mp.spawn(_head_worker, args=("file://" + str(tmp_path / "rendezvous"), sp), nprocs=2, join=True)


def test_mixed_teachers_and_scheduled_rollout_weights(monkeypatch):
    """Compare both paths through Slime's real reducer using interleaved teacher rows."""
    mpu = pytest.importorskip("megatron.core").mpu
    from slime.backends.megatron_utils.loss import loss_function
    from slime.opd.linear_kl import Workspace
    from slime.opd.megatron import distillation_head

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda with_context_parallel: 2)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    torch.manual_seed(19)
    layer = torch.nn.Linear(16, 128, bias=False)
    layer.sequence_parallel = False
    cfg = dict(
        teachers={"a": {}, "b": {}},
        backend="torch",
        head_cache_bytes=1 << 20,
        chunk_tokens=2,
        student_temperature=0.7,
        teacher_temperature=1.3,
        coefficient=1.7,
    )
    args = Namespace(
        opd_resolved=cfg,
        loss_type="full_vocab_opd",
        allgather_cp=False,
        calculate_per_token_loss=False,
        recompute_loss_function=False,
        context_parallel_size=1,
    )
    heads = {"a": torch.randn(128, 32) * 0.1, "b": torch.randn(128, 24) * 0.1}
    teacher = [torch.randn(3, heads[name].shape[1]) for name in "aba"]
    runtime = Namespace(
        cfg=cfg,
        identity={"vocab_size": 119},
        heads=heads,
        head=lambda target, w, rank, **kw: heads[target["teacher_id"]],
        # Targets.hidden returns only the rows selected by the final mask.
        hidden=lambda target, tokens, length, mask=None: teacher[tokens[0]][:length][
            torch.tensor(list(mask), dtype=torch.bool) if mask is not None else slice(None)
        ],
        workspace=Workspace(),
    )
    model = Namespace(output_layer=layer, share_embeddings_and_output_weights=False, _opd_targets=runtime)
    batch = dict(
        opd_targets=[dict(teacher_id=name) for name in "aba"],
        total_lengths=[5, 4, 6],
        response_lengths=[3, 2, 2],
        loss_masks=[torch.tensor([1, 0, 1]), torch.tensor([0, 1]), torch.tensor([1, 1])],
        unconcat_tokens=[torch.arange(n) + i for i, n in enumerate([5, 4, 6])],
        # The two 'a' fragments have additional siblings in another microbatch.
        rollout_mask_sums=torch.tensor([9, 1, 9]),
    )
    hidden = torch.randn(16, 1, 16, requires_grad=True)

    def scale(loss):
        return loss * torch.tensor([8.0])

    results = []
    accumulated = torch.randn_like(layer.weight) * 0.01
    for fused in (False, True):
        cfg["fused_backward"] = fused
        layer.weight.main_grad = accumulated.clone()
        with distillation_head(args, model, batch, num_microbatches=3, step_global_batch_size=7, grad_scale_func=scale):
            values, _ = layer(hidden)
        scheduled, normalizer, _ = loss_function(args, batch, 3, 7, values.transpose(0, 1))
        dh, _ = torch.autograd.grad(scale(scheduled / normalizer / 3), (hidden, layer.weight))
        results.append((values, dh, layer.weight.main_grad))
    for old, new in zip(*results, strict=True):
        assert old.count_nonzero()
        torch.testing.assert_close(new, old, atol=0, rtol=0)

    cfg.update(student_entropy_interval=2, teacher_entropy_interval=3)
    for step, keys in [(1, []), (2, ["student"]), (3, ["teacher"]), (6, ["student", "teacher"])]:
        args._opd_train_step = step
        layer.weight.main_grad = accumulated.clone()
        with distillation_head(args, model, batch, num_microbatches=3, step_global_batch_size=7, grad_scale_func=scale):
            values, _ = layer(hidden)
        scheduled, normalizer, report = loss_function(args, batch, 3, 7, values.transpose(0, 1))
        dh, _ = torch.autograd.grad(scale(scheduled / normalizer / 3), (hidden, layer.weight))
        for before, after in zip(results[0], (values, dh, layer.weight.main_grad), strict=True):
            torch.testing.assert_close(after, before, atol=0, rtol=0)
        if not keys:
            assert "_opd_entropy" not in batch
            continue
        assert batch["_opd_entropy"]["opd_entropy_tokens"] == 5
        assert set(report["keys"]) == {"opd_reverse_kl", "opd_entropy_tokens"} | {
            f"opd_{key}_entropy_sum" for key in keys
        }
    for mask in batch["loss_masks"]:
        mask.zero_()
    with torch.no_grad(), distillation_head(args, model, batch):
        layer(hidden)
    assert all(v == 0 for v in batch["_opd_entropy"].values())
    assert not any(t.requires_grad for t in batch["_opd_entropy"].values())
