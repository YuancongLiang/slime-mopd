"""Create a separate SGLang model view. Never write through HF symlinks."""

import argparse
import json
from pathlib import Path

import yaml


def prepare(source: Path, target: Path, gpus: int, tp: int):
    source = source.resolve()
    target = target.resolve()
    if target == source or source in target.parents:
        raise ValueError("Create the views outside the source checkpoint")
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] != "lunoe" or config["architectures"] != ["LUNOEForCausalLM"]:
        raise ValueError("Expected a LUNOE checkpoint")
    if tp < 1 or gpus < 1 or gpus % tp or config["num_attention_heads"] % tp:
        raise ValueError("Invalid GPU count or rollout tensor parallel size")
    target.mkdir(parents=True, exist_ok=False)
    learner = target / "learner"
    learner.mkdir()
    # Slime's transformers 5.12 lacks remap_legacy_layer_types, imported by
    # the official config. Use a data-only config class for AutoTokenizer.
    adapter = Path(__file__).resolve().parents[2] / "slime_plugins/models/configuration_slime_lunoe.py"
    (learner / adapter.name).symlink_to(adapter)
    learner_config = dict(config, auto_map={"AutoConfig": "configuration_slime_lunoe.LUNOEConfig"})
    (learner / "config.json").write_text(json.dumps(learner_config, indent=2))
    # SGLang selects the GDN state allocator by config class before importing
    # the external model. Keep the LUNOE architecture for registry dispatch.
    config.pop("auto_map", None)
    config.update(
        model_type="qwen3_5_text",
        num_key_value_heads=config["num_attention_heads"],
        rope_theta=config["rope_parameters"]["rope_theta"],
        num_experts=0,
        mtp_num_hidden_layers=0,
    )
    target = target / "rollout"
    target.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.name not in ("config.json", "modeling_lunoe.py", "configuration_lunoe.py"):
            (target / path.name).symlink_to(path)
            (learner / path.name).symlink_to(path)
    (target / "config.json").write_text(json.dumps(config, indent=2))
    server = dict(
        name="actor",
        model_path=str(target),
        update_weights=True,
        num_gpus_per_engine=tp,
        server_groups=[dict(worker_type="regular", num_gpus=gpus)],
    )
    (target / "sglang.yaml").write_text(yaml.safe_dump({"sglang": [server]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()
    prepare(args.source, args.target, args.gpus, args.tp)
