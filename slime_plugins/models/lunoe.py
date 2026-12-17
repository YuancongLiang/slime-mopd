"""Megatron spec for the hybrid LUNOE text model."""

import copy

from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from torch import nn

from .hf_attention import HuggingfaceAttention, _load_hf_config
from .lunoe_mla import MLAProjection, RMSNorm1p, gated_output, packed_positions
from .qwen3_5 import get_qwen3_5_spec


class LunoeAttention(HuggingfaceAttention):
    def __init__(self, args, config, layer_number, cp_comm_type="p2p", pg_collection=None, **kwargs):
        super().__init__(args, config, layer_number, cp_comm_type, pg_collection)
        cfg = self.hf_config
        self.input_layernorm = RMSNorm1p(cfg.hidden_size, cfg.rms_norm_eps)
        self.mla = MLAProjection(cfg)
        self.mla.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def hf_forward(self, hidden_states, packed_seq_params):
        from flash_attn import flash_attn_varlen_func

        cu = packed_seq_params.cu_seqlens_q
        max_len = packed_seq_params.max_seqlen_q
        x = self.input_layernorm(hidden_states.squeeze(0))
        q, k, v, gate = self.mla(x, packed_positions(cu, x.size(0)))
        attn = flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, dropout_p=0.0, causal=True)
        return self.mla.o_proj(gated_output(attn, gate)).unsqueeze(0)


def get_lunoe_spec(args, config, vp_stage=None):
    if getattr(args, "enable_mtp_training", False) or getattr(args, "mtp_num_layers", None):
        raise ValueError("LUNOE-2B checkpoint has no MTP weights")
    if getattr(args, "allgather_cp", False) and config.context_parallel_size > 1:
        raise ValueError("LUNOE requires zigzag context parallelism")
    hf = _load_hf_config(args.hf_checkpoint)
    full = [i for i, kind in enumerate(hf.layer_types) if kind == "full_attention"]
    if not hf.mla_enabled or full != hf.mla_layers or config.num_layers != len(hf.layer_types):
        raise ValueError("LUNOE layer layout does not match the HF checkpoint")
    spec = get_qwen3_5_spec(args, config, vp_stage)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
    for i, layer in enumerate(spec.layer_specs):
        if offset + i in full:
            layer = copy.deepcopy(layer)
            layer.submodules.self_attention = ModuleSpec(module=LunoeAttention, params={"args": args})
            spec.layer_specs[i] = layer
    return spec


def mask_vocab_padding(logits, vocab_size, tp_rank):
    # Padded embedding rows must have zero probability and zero gradient.
    # Keep a finite sentinel because the entropy calculation multiplies by logits.
    width = logits.size(-1)
    valid = max(0, vocab_size - tp_rank * width)
    if valid < width:
        logits[..., valid:] = -1e4
    return logits


def model_provider(pre_process=True, post_process=True, vp_stage=None):
    from megatron.core import mpu
    from megatron.training import get_args

    from slime.backends.megatron_utils.model_provider import _get_model_provider_func

    args = copy.copy(get_args())
    args.custom_model_provider_path = None
    model = _get_model_provider_func(args)(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    if post_process and args.padded_vocab_size > args.vocab_size:
        rank = mpu.get_tensor_model_parallel_rank()

        def mask_padding(module, inputs, output):
            logits, bias = output
            local_rank = 0 if logits.size(-1) == args.padded_vocab_size else rank
            return mask_vocab_padding(logits, args.vocab_size, local_rank), bias

        model.output_layer.register_forward_hook(mask_padding)
    return model
