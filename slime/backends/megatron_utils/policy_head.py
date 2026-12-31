"""Response-only policy head for the single model-parallel rank case."""

import math
from contextlib import contextmanager
from typing import NamedTuple

import torch


def validate_policy_head(args):
    chunk = getattr(args, "policy_head_chunk_tokens", 0)
    if not chunk:
        return
    if chunk < 0 or not math.isfinite(args.rollout_temperature) or args.rollout_temperature <= 0:
        raise ValueError("Policy head needs positive chunk size and finite positive temperature")
    if any(
        getattr(args, key, 1) != 1
        for key in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "rollout_top_p",
        )
    ):
        raise ValueError("Chunked policy head requires TP=PP=CP=1 and rollout_top_p=1")
    if (
        not args.use_rollout_logprobs
        or args.advantage_estimator not in ("grpo", "gspo")
        or getattr(args, "loss_type", "policy_loss") != "policy_loss"
        or any(
            getattr(args, key, False)
            for key in (
                "use_critic",
                "use_opd",
                "use_score_centering",
                "enable_mtp_training",
                "entropy_coef",
                "kl_coef",
                "use_kl_loss",
                "use_opsm",
                "use_tis",
                "custom_loss_function_path",
                "overlap_moe_expert_parallel_comm",
                "defer_embedding_wgrad_compute",
                "fp8",
            )
        )
    ):
        raise ValueError("Chunked policy head supports plain GRPO/GSPO with rollout logprobs, zero entropy and KL only")


class PolicyStatistics(NamedTuple):
    log_probs: torch.Tensor
    entropy: torch.Tensor

    def split(self, lengths):
        return {name: list(value.split(lengths)) for name, value in self._asdict().items()}


class _ResponseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, valid, chunk, temperature):
        ctx.save_for_backward(hidden, weight, targets)
        ctx.options = valid, chunk, temperature
        probs = hidden.new_empty(len(hidden), dtype=torch.float32)
        entropy = torch.empty_like(probs)
        for i in range(0, len(hidden), chunk):
            sl = slice(i, i + chunk)
            # Slice before normalization. A finite sentinel can dominate real logits.
            z = (hidden[sl] @ weight[:valid].T).float().div_(temperature)
            lp = z.log_softmax(-1)
            probs[sl] = lp.gather(1, targets[sl, None]).flatten()
            entropy[sl] = -lp.exp().mul_(lp).sum(-1)
            del z, lp
        ctx.mark_non_differentiable(entropy)
        return probs, entropy

    @staticmethod
    def backward(ctx, grad, _):
        from slime.opd.linear_kl import _dummy_wgrad, _linear_gradients

        hidden, weight, targets = ctx.saved_tensors
        valid, chunk, temperature = ctx.options
        main = getattr(weight, "main_grad", None) if ctx.needs_input_grad[1] else None
        dw = main if main is not None else torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        if main is not None and (main.dtype != torch.float32 or main.shape != weight.shape):
            raise ValueError("Chunked policy head requires an unsharded FP32 main_grad")
        dh = torch.empty_like(hidden)
        for i in range(0, len(hidden), chunk):
            sl = slice(i, i + chunk)
            z = hidden[sl] @ weight[:valid].T
            dz = z.float().div_(temperature).softmax(-1).neg_()
            dz.scatter_add_(1, targets[sl, None], torch.ones_like(grad[sl, None]))
            dz.mul_(grad[sl, None]).div_(temperature)
            part = dw[:valid] if dw is not None else None
            if part is not None and part.dtype != z.dtype and not z.is_cuda:
                part.addmm_(dz.to(z.dtype).float().T, hidden[sl].float())
                part = None
            _linear_gradients(hidden[sl], weight[:valid], dz, z, dh[sl], part)
            del dz, z
        return dh, _dummy_wgrad(weight) if main is not None else dw, None, None, None, None


def response_statistics(hidden, weight, batch, *, valid, chunk, temperature):
    if not 0 < valid <= weight.size(0) or chunk < 1 or not 0 < temperature < math.inf:
        raise ValueError("Invalid policy projection configuration")
    parts, targets, masks = [], [], []
    end = 0
    for tokens, total, count, mask in zip(
        batch["unconcat_tokens"], batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], strict=True
    ):
        end += total
        if not 0 <= count < total or len(tokens) != total or len(mask) != count or end > len(hidden):
            raise ValueError("Invalid packed response boundaries")
        parts.append(hidden[end - count - 1 : end - 1])
        targets.append(tokens[total - count :])
        masks.append(mask)
    h = torch.cat(parts).contiguous()
    ids = torch.cat(targets).to(device=h.device, dtype=torch.long)
    bad = (ids < 0) | (ids >= valid)
    if (bad & torch.cat(masks).to(device=h.device, dtype=torch.bool)).any():
        raise ValueError("Supervised token outside the valid policy vocabulary")
    lp, entropy = _ResponseLinear.apply(h, weight, ids.masked_fill(bad, 0), valid, chunk, temperature)
    return PolicyStatistics(lp.masked_fill(bad, 0), entropy.masked_fill(bad, 0))


@contextmanager
def policy_head(args, model, batch):
    from slime.opd.megatron import head_forward, head_weight, unwrap

    module = unwrap(model)
    if module.output_layer.bias is not None or batch.get("multimodal_train_inputs") is not None:
        raise ValueError("Chunked policy head requires a bias-free text model")
    parameter = head_weight(module)

    def forward(layer, input_, weight=None, **kwargs):
        if input_.ndim != 3 or input_.shape[1] != 1 or (weight is not None and weight is not parameter):
            raise ValueError("Unexpected packed policy head input or shared parameter")
        stats = response_statistics(
            input_.squeeze(1),
            parameter,
            batch,
            valid=args.vocab_size,
            chunk=args.policy_head_chunk_tokens,
            temperature=args.rollout_temperature,
        )
        # Keep the differentiable output on the normal Megatron forward path.
        batch["_policy_entropy"] = stats.entropy
        return stats.log_probs[:, None, None], None

    with head_forward(module, forward):
        yield
