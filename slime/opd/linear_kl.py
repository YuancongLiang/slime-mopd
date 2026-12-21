"""Chunked linear reverse KL with bounded vocabulary scratch and TP support."""

import math
import threading
from contextlib import contextmanager

import torch
import torch.distributed as dist

from slime.observability.opd_metrics import get_collector


class Workspace:
    """One synchronous compute stream; autograd saves no references to scratch."""

    def __init__(self):
        self.buffers = {}
        self.lock = threading.Lock()

    @contextmanager
    def lease(self, hidden, weight, chunk, backend="torch"):
        with self.lock:
            stream = torch.cuda.current_stream(hidden.device).cuda_stream if hidden.is_cuda else 0
            dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
            # TileLang converts BF16 to FP32 in registers while reducing each
            # tile. The projection buffers themselves can stay in BF16.
            if backend == "tilelang":
                dtype = hidden.dtype
            key = (hidden.device, hidden.dtype, dtype, weight.shape, chunk, stream)
            if key not in self.buffers:
                c, v = chunk, weight.shape[0]
                self.buffers[key] = {
                    "s": torch.empty(c, v, device=hidden.device, dtype=dtype),
                    "t": torch.empty(c, v, device=hidden.device, dtype=dtype),
                }
                if dtype != hidden.dtype:
                    self.buffers[key]["projection"] = torch.empty(c, v, device=hidden.device, dtype=hidden.dtype)
                get_collector().add("workspace_allocations", 1)
                get_collector().add(
                    "workspace_allocated_bytes",
                    sum(t.numel() * t.element_size() for t in self.buffers[key].values()),
                )
            yield self.buffers[key]


def _project(x, weight, out, temporary, temperature):
    if temporary is None:
        torch.mm(x, weight.t(), out=out)
    else:
        torch.mm(x, weight.t(), out=temporary)
        out.copy_(temporary)
    if temperature != 1.0:
        out.div_(temperature)


def _project_pair(hidden, weight, th, tw, scratch, ts, tt, backend):
    count = hidden.shape[0]
    s, t = scratch["s"][:count], scratch["t"][:count]
    temporary = scratch["projection"][:count] if "projection" in scratch else None
    # For TileLang, temperature division is fused into FP32 statistics/dZ.
    _project(hidden, weight, s, temporary, 1.0 if backend == "tilelang" else ts)
    _project(th, tw, t, temporary, 1.0 if backend == "tilelang" else tt)
    return s, t, temporary


def _reduce(tensor, op, group):
    if group is not None and dist.get_world_size(group) > 1:
        with get_collector().time("kl_tp_reduce", gpu=tensor.is_cuda):
            dist.all_reduce(tensor, op=op, group=group)


def _entropy(moments, outputs):
    # With x = logits - max(logits), H = log(sum(exp(x))) - E[x].
    for i, key in enumerate(outputs or ()):
        total = moments[0 if key == "student" else 1]
        outputs[key].copy_(total.log() - moments[3 + i] / total)


def _stats(s, t, valid, group, backend, ts=1.0, tt=1.0, *, keep_gradient_inputs=False, entropy=None):
    if valid == 0 and (group is None or dist.get_world_size(group) == 1):
        zeros = s.new_zeros(s.shape[0], dtype=torch.float32)
        for key in entropy or ():
            entropy[key].zero_()
        return zeros, s.new_zeros((4, s.shape[0]), dtype=torch.float32)
    if backend == "tilelang":
        from .tilelang_kl import statistics

        return statistics(s, t, valid, group, ts, tt, entropy)
    # Ignore padded columns entirely, including on an empty TP shard.
    s, t = s[:, :valid], t[:, :valid]
    if valid:
        maxima = torch.stack((s.amax(-1), t.amax(-1)))
    else:
        maxima = s.new_full((2, s.shape[0]), -torch.inf)
    _reduce(maxima, dist.ReduceOp.MAX, group)
    s.sub_(maxima[0, :, None])
    t.sub_(maxima[1, :, None])
    difference = s - t
    sum_s, sum_t = s.exp_().sum(-1), t.exp_().sum(-1)
    # Consume the teacher buffer first. xlogy(0, 0) is zero even when
    # exp underflows. No extra [chunk, vocab] tensor or projection.
    extra = []
    for key in entropy or ():
        p = t if key == "teacher" else s
        extra.append(torch.xlogy(p, p, out=t).sum(-1))
    if keep_gradient_inputs:
        # Reuse the consumed teacher projection for the centered logit
        # difference. The student buffer already holds exp(s - max_s).
        t.copy_(difference)
    moments = torch.stack((sum_s, sum_t, difference.mul_(s).sum(-1), *extra))
    _reduce(moments, dist.ReduceOp.SUM, group)
    _entropy(moments, entropy)
    mean = moments[2] / moments[0]
    kl = mean - moments[0].log() + moments[1].log()
    return kl, torch.stack((maxima[0], maxima[1], moments[0], mean))


def _gradient(s, t, valid, stats, upstream, temperature, backend, *, ts=1.0, tt=1.0, from_stats=False):
    if backend == "tilelang":
        from .tilelang_kl import gradient

        return gradient(s, t, valid, stats, upstream, temperature, ts, tt)
    if valid:
        a, b = s[:, :valid], t[:, :valid]
        if not from_stats:
            a.sub_(stats[0, :, None])
            b.sub_(stats[1, :, None]).neg_().add_(a)
            a.exp_()
        b.sub_(stats[3, :, None])
        a.div_(stats[2, :, None]).mul_(b).mul_(upstream[:, None] / temperature)
    if valid < s.shape[1]:
        s[:, valid:] = 0
    return s


def _linear_gradients(hidden, weight, dz, projection, dh, dw):
    if projection is not None:
        # Both projections have been consumed. Reuse the low-precision buffer for dZ.
        dz = projection.copy_(dz)
    if dh.dtype != dz.dtype:
        # Accumulate vocabulary partials in FP32, then round once at the row owner.
        torch.mm(dz, weight, out_dtype=dh.dtype, out=dh)
    else:
        torch.mm(dz, weight, out=dh)
    if dw is None:
        return
    if dw.dtype == dz.dtype:
        dw.addmm_(dz.t(), hidden)
    else:
        # Never round the weight-sized increment through BF16.
        from megatron.core.tensor_parallel.layers import fused_weight_gradient_mlp_cuda

        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(hidden, dz, dw)


def _dummy_wgrad(weight):
    # Set the flag at backward time, when DDP consumes this parameter.
    weight.grad_added_to_main_grad = True
    if not weight.is_cuda:
        return weight.new_zeros(()).expand_as(weight)
    from transformer_engine.pytorch.module.base import get_dummy_wgrad

    return get_dummy_wgrad(list(weight.shape), weight.dtype, zero=getattr(weight, "zero_out_wgrad", False))


def _student_shard(weight, dw, start, count):
    # Each vocabulary column j has exactly one owner per head group. That
    # owner writes sum_{r in group} dZ_r[:,j]^T H_r using the original DP
    # row weights. Summing these disjoint contributions over the parameter's
    # DP bucket recovers sum_{all r} without a factor of g. Megatron's usual
    # averaging/scaling still applies, including the local input-embedding
    # contribution for tied weights. Never clear the rest of main_grad.
    if start >= weight.shape[0]:
        return weight[:1], None  # Fully padded rank, still participates in reductions.
    part = slice(start, start + count)
    return weight[part], None if dw is None else dw[part]


def _hidden_partials(hidden, rows):
    if rows is not None and hidden.is_cuda and hidden.dtype == torch.bfloat16:
        return torch.empty_like(hidden, dtype=torch.float32)
    return torch.empty_like(hidden)


class _LinearReverseKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        teacher_hidden,
        teacher_weight,
        vocab_size,
        group,
        chunk,
        ts,
        tt,
        backend,
        workspace,
        accumulate_main_grad,
        row_weights,
        rows,
        entropy,
    ):
        rank = dist.get_rank(group) if group is not None else 0
        shard = teacher_weight.shape[0]
        valid = max(0, min(shard, vocab_size - rank * shard))
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        fused = row_weights is not None
        parameter, expected = weight, row_weights
        dw = parameter.main_grad if fused and parameter.requires_grad else None
        collector = get_collector()
        collector.add("head_loss_rows", hidden.shape[0])
        with collector.time("head_loss_forward", gpu=hidden.is_cuda):
            if rows is not None:
                weight, dw = _student_shard(parameter, dw, rank * shard, shard)
                teacher_weight = teacher_weight[:weight.shape[0]]
                hidden = rows.gather(hidden)
                teacher_hidden = rows.gather(teacher_hidden)
                if fused:
                    row_weights = rows.gather(row_weights)
            n = hidden.shape[0]
            loss = torch.empty(n, dtype=dtype, device=hidden.device)
            # Fixed order is part of the TP collective contract.
            outputs = {key: torch.empty_like(loss) for key in ("teacher", "student") if entropy and key in entropy}
            if fused:
                dh = _hidden_partials(hidden, rows)
            else:
                saved = torch.empty(4, n, dtype=dtype, device=hidden.device)
            with workspace.lease(hidden, weight, chunk, backend) as scratch:
                for start in range(0, n, chunk):
                    end = min(start + chunk, n)
                    s, t, projection = _project_pair(
                        hidden[start:end], weight, teacher_hidden[start:end], teacher_weight, scratch, ts, tt, backend
                    )
                    loss[start:end], stats = _stats(
                        s, t, valid, group, backend, ts, tt, keep_gradient_inputs=fused,
                        entropy={k: v[start:end] for k, v in outputs.items()} if outputs else None,
                    )
                    if fused:
                        dz = _gradient(
                            s, t, valid, stats, row_weights[start:end], ts, backend, ts=ts, tt=tt, from_stats=True
                        )
                        _linear_gradients(hidden[start:end], weight, dz, projection, dh[start:end], dw)
                    else:
                        saved[:, start:end] = stats
            if rows is not None:
                loss = loss[rows.local]
                if fused:
                    dh = rows.reduce_scatter(dh, hidden.dtype)
            elif fused:
                _reduce(dh, dist.ReduceOp.SUM, group)
        for key, values in outputs.items():
            entropy[key] = values if rows is None else values[rows.local]
        ctx.fused = fused
        if fused:
            ctx.save_for_backward(dh, parameter, expected)
            return loss
        ctx.save_for_backward(hidden, parameter, teacher_hidden, teacher_weight, saved)
        ctx.options = (valid, group, chunk, ts, tt, backend, workspace, accumulate_main_grad, rows, shard)
        return loss

    @staticmethod
    def backward(ctx, upstream):
        if ctx.fused:
            dh, weight, expected = ctx.saved_tensors
            with get_collector().time("head_loss_backward", gpu=dh.is_cuda):
                # A zero absolute tolerance matters for small per-token weights.
                if not torch.allclose(upstream, expected, rtol=1e-6, atol=0):
                    raise RuntimeError(
                        "MOPD fused backward upstream mismatch: main_grad may already contain an incorrect "
                        "update. Discard this step and check the loss scaling or set opd.fused_backward=false."
                    )
                dw = _dummy_wgrad(weight) if weight.requires_grad else None
            return (dh, dw) + (None,) * 13

        hidden, parameter, th, tw, saved = ctx.saved_tensors
        valid, group, chunk, ts, tt, backend, workspace, main_grad, rows, shard = ctx.options
        dh = _hidden_partials(hidden, rows)
        result = (parameter.main_grad if main_grad else torch.zeros_like(parameter)) if parameter.requires_grad else None
        weight, dw = parameter, result
        if rows is not None:
            weight, dw = _student_shard(parameter, result, rows.parallel.rank * shard, shard)
        with (
            get_collector().time("head_loss_backward", gpu=hidden.is_cuda),
            workspace.lease(hidden, weight, chunk, backend) as scratch,
        ):
            if rows is not None:
                upstream = rows.gather(upstream)
            for start in range(0, hidden.shape[0], chunk):
                end = min(start + chunk, hidden.shape[0])
                s, t, projection = _project_pair(
                    hidden[start:end], weight, th[start:end], tw, scratch, ts, tt, backend
                )
                dz = _gradient(s, t, valid, saved[:, start:end], upstream[start:end], ts, backend, ts=ts, tt=tt)
                _linear_gradients(hidden[start:end], weight, dz, projection, dh[start:end], dw)
            if rows is not None:
                dh = rows.reduce_scatter(dh, hidden.dtype)
            else:
                _reduce(dh, dist.ReduceOp.SUM, group)
        if main_grad and parameter.requires_grad:
            result = _dummy_wgrad(parameter)
        return (dh, result) + (None,) * 13


def fused_linear_reverse_kl(
    hidden,
    weight,
    teacher_hidden,
    teacher_weight,
    *,
    vocab_size=None,
    tp_group=None,
    chunk_tokens=256,
    student_temperature=1.0,
    teacher_temperature=1.0,
    backend="torch",
    workspace=None,
    accumulate_main_grad=False,
    row_weights=None,
    head_rows=None,
    entropy=None,
):
    """Pass row_weights for eager gradients. Optional entropy dict receives detached local rows in nats."""
    if entropy is not None and (not isinstance(entropy, dict) or entropy.keys() - {"teacher", "student"}):
        raise ValueError("entropy must be a dict keyed by student and/or teacher")
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("Expected hidden [rows,H] and head [local_vocab,H]")
    columns = weight.shape[0]
    if head_rows is not None:
        hp = head_rows.parallel
        if tp_group is not None:
            raise ValueError("Head parallelism requires TP=1")
        tp_group = hp.group
        vocab_size = weight.shape[0] if vocab_size is None else vocab_size
        if not 0 < vocab_size <= weight.shape[0] or hidden.shape[0] != head_rows.counts[hp.rank]:
            raise ValueError("Invalid head-parallel vocabulary or local row count")
        columns = hp.shard_size(vocab_size)
    if (
        teacher_hidden.ndim != 2 or teacher_weight.ndim != 2
        or teacher_hidden.shape[0] != hidden.shape[0] or teacher_weight.shape[0] != columns
        or teacher_hidden.shape[1] != teacher_weight.shape[1]
    ):
        raise ValueError("Teacher rows and vocabulary must match the student, and teacher hidden/head widths must agree")
    if any(x.device != hidden.device or x.dtype != hidden.dtype for x in (weight, teacher_hidden, teacher_weight)):
        raise ValueError("All linear KL inputs must share device and dtype")
    if teacher_hidden.requires_grad or teacher_weight.requires_grad:
        raise ValueError("Teacher tensors must be frozen")
    if (
        type(chunk_tokens) is not int
        or chunk_tokens < 1
        or any(not math.isfinite(t) or t <= 0 for t in (student_temperature, teacher_temperature))
    ):
        raise ValueError("Chunk size and temperatures must be positive")
    if backend not in {"torch", "tilelang"}:
        raise ValueError(f"Unknown linear KL backend: {backend}")
    if backend == "tilelang" and (not hidden.is_cuda or hidden.dtype != torch.bfloat16):
        raise ValueError("TileLang linear KL currently requires CUDA BF16 inputs")
    if backend == "tilelang" and torch.cuda.get_device_capability(hidden.device)[0] < 8:
        raise ValueError("TileLang linear KL requires an SM80 or newer GPU")
    size = dist.get_world_size(tp_group) if tp_group is not None else 1
    vocab_size = weight.shape[0] * size if vocab_size is None else vocab_size
    if not 0 < vocab_size <= weight.shape[0] * size:
        raise ValueError("Invalid global vocabulary size")
    # Autograd.Function.forward itself always runs under no_grad.
    if not torch.is_grad_enabled() or not hidden.requires_grad:
        row_weights = None
    if (
        torch.is_grad_enabled()
        and weight.requires_grad
        and accumulate_main_grad
        and getattr(weight, "main_grad", None) is None
    ):
        raise ValueError("Megatron main_grad buffer is required")
    if row_weights is not None:
        if weight.requires_grad and not accumulate_main_grad:
            raise ValueError("Fused backward requires accumulate_main_grad=True for trainable weights")
        if row_weights.shape != (hidden.shape[0],) or row_weights.device != hidden.device or row_weights.requires_grad:
            raise ValueError("row_weights must be detached, on the hidden device and contain one value per row")
        row_weights = row_weights.to(torch.float64 if hidden.dtype == torch.float64 else torch.float32)
    return _LinearReverseKL.apply(
        hidden,
        weight,
        teacher_hidden,
        teacher_weight,
        vocab_size,
        tp_group,
        chunk_tokens,
        student_temperature,
        teacher_temperature,
        backend,
        workspace if workspace is not None else Workspace(),
        accumulate_main_grad,
        row_weights,
        head_rows,
        entropy,
    )
