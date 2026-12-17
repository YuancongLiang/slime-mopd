"""SGLang external model for unquantized LUNOE-2B with expanded KV cache."""

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import qwen3_5 as q35

from slime_plugins.models.lunoe_mla import MLAProjection, gated_output


class LunoeDecoderLayer(q35.Qwen3_5AttentionDecoderLayer):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if self.num_kv_heads != self.num_heads or self.kv_tp_size != self.attn_tp_size:
            raise ValueError("LUNOE requires expanded KV heads and decode context parallel size 1")
        del self.qkv_proj, self.q_norm, self.k_norm, self.rotary_emb
        self.mla = MLAProjection(config)

    def self_attention(self, positions, hidden_states, forward_batch):
        # Replicate the small latent projections. RadixAttention and o_proj
        # consume this TP rank's contiguous slice of the expanded heads.
        start = self.attn_tp_rank * self.num_heads
        q, k, v, gate = (
            x.narrow(1, start, self.num_heads).flatten(1).contiguous() for x in self.mla(hidden_states, positions)
        )
        attn = self.attn(q, k, v, forward_batch)
        return self.o_proj(gated_output(attn, gate))[0]


class LUNOEForCausalLM(q35.Qwen3_5ForCausalLM):
    decoder_layer_types = {**q35.ALL_DECODER_LAYER_TYPES, "attention": LunoeDecoderLayer}

    def __init__(self, config, quant_config=None, prefix=""):
        if quant_config is not None or not config.tie_word_embeddings:
            raise ValueError("LUNOE-2B requires unquantized tied embeddings")
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        if self.pp_group.world_size != 1:
            raise ValueError("LUNOE rollout requires pipeline parallel size 1")
        self.logits_processor = LogitsProcessor(config)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return None  # All LUNOE MLPs are dense.

    @property
    def lm_head(self):
        return self.embed_tokens

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        hidden = super().forward(input_ids, positions, forward_batch, input_embeds=input_embeds)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def load_weights(self, weights):
        # Updates can end between any two HF tensors. In particular q_proj is
        # interleaved with the gate and must bypass Qwen's stacked QKV loader.
        loaded = set()
        params = dict(self.named_parameters())

        def backbone_weights():
            for name, tensor in weights:
                name = name.removeprefix("model.")
                if ".self_attn." in name and not name.endswith(".o_proj.weight"):
                    target = name.replace(".self_attn.", ".mla.")
                    default_weight_loader(params[target], tensor)
                    loaded.add(target)
                else:
                    yield name, tensor

        return super().load_weights(backbone_weights()) | loaded


EntryClass = LUNOEForCausalLM
