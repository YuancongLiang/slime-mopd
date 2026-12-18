"""Read MoE dimensions from the selected Qwen3.5/3.6 HF model and emit shell-safe arguments."""

import os
import json
from pathlib import Path
from shlex import join


def preset(config):
    c = config.get("text_config", config)
    if c["model_type"] not in ("qwen3_5_moe", "qwen3_5_moe_text") or c["hidden_act"] != "silu":
        raise ValueError("Expected a Qwen3.5-family SiLU MoE model")
    if c.get("attention_bias") or not c.get("attn_output_gate"):
        raise ValueError("Unsupported attention layout")
    rope = c.get("rope_parameters", c)
    values = {
        "num-attention-heads": c["num_attention_heads"],
        "num-query-groups": c["num_key_value_heads"],
        "kv-channels": c["head_dim"],
        "num-layers": c["num_hidden_layers"],
        "hidden-size": c["hidden_size"],
        "ffn-hidden-size": c["moe_intermediate_size"],
        "norm-epsilon": c["rms_norm_eps"],
        "rotary-percent": rope["partial_rotary_factor"],
        "rotary-base": int(rope["rope_theta"]),
        "vocab-size": c["vocab_size"],
        "moe-ffn-hidden-size": c["moe_intermediate_size"],
        "moe-shared-expert-intermediate-size": c["shared_expert_intermediate_size"],
        "moe-router-topk": c["num_experts_per_tok"],
        "moe-layer-freq": str([1] * c["num_hidden_layers"]).replace(" ", ""),
        "num-experts": c["num_experts"],
    }
    static = """--spec slime_plugins.models.qwen3_5 get_qwen3_5_spec --disable-bias-linear --qk-layernorm
 --group-query-attention --use-gated-attention --normalization RMSNorm --apply-layernorm-1p
 --position-embedding-type rope --swiglu --moe-router-score-function softmax --moe-token-dispatcher-type alltoall
 --moe-grouped-gemm --moe-token-drop-policy probs --moe-router-dtype fp32 --moe-permute-fusion
 --moe-aux-loss-coeff 0 --attention-output-gate --moe-shared-expert-gate""".split()
    if not c["tie_word_embeddings"]:
        static.append("--untie-embeddings-and-output-weights")
    return static + [v for k, x in values.items() for v in ("--" + k, str(x))]


if __name__ == "__main__":
    print(
        "MODEL_ARGS=("
        + join(preset(json.loads((Path(os.environ["STUDENT"]) / "config.json").read_text())))
        + ")"
    )
