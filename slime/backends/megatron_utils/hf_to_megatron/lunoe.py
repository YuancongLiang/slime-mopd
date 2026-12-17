import re

from .common import strip_mcore_wrappers
from .qwen3_5 import qwen3_5_hf_tensor


class _TextReader:
    def __init__(self, reader):
        self.reader = reader

    def get_tensor(self, name):
        return self.reader.get_tensor(name.replace("model.language_model.", "model.", 1))


def lunoe_hf_tensor(name, reader, hf_config):
    name = strip_mcore_wrappers(name)
    match = re.fullmatch(r"decoder\.layers\.(\d+)\.self_attention\.mla\.(.+)", name)
    if match:
        return reader.get_tensor(f"model.layers.{match[1]}.self_attn.{match[2]}")
    return qwen3_5_hf_tensor(name, _TextReader(reader), hf_config)
