import re

from .qwen3_5 import convert_qwen3_5_to_hf


def convert_lunoe_to_hf(args, name, param):
    name = re.sub(r"^(?:module\.)+", "", name)
    match = re.fullmatch(r"decoder\.layers\.(\d+)\.self_attention\.mla\.(.+)", name)
    if match:
        return [(f"model.layers.{match[1]}.self_attn.{match[2]}", param)]
    if name == "output_layer.weight" and not getattr(args, "untie_embeddings_and_output_weights", False):
        return []
    pairs = convert_qwen3_5_to_hf(args, "module.module." + name, param)
    return [(key.replace("model.language_model.", "model.", 1), value) for key, value in pairs]
