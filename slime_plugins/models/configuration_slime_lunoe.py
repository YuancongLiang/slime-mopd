"""Read the supplied text config without importing transformers 5.17 model code."""

from transformers import PretrainedConfig


class LUNOEConfig(PretrainedConfig):
    model_type = "lunoe"
