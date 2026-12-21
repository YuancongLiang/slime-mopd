"""Strict configuration for the opt-in MOPD path; no GPU imports."""

import hashlib
import json
import logging
import math

import yaml


def enabled(args):
    return getattr(args, "use_opd", False) and getattr(args, "opd_objective", "sampled") == "full_vocab_reverse_kl"


def _keys(value, allowed, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {where} keys: {sorted(unknown)}")


def _positive(value, name, integer=False, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not zero and value == 0) or (integer and not isinstance(value, int)):
        raise ValueError(f"Invalid {name}: {value}")


def load_config(path):
    with open(path) as f:
        raw = yaml.safe_load(f)
    _keys(raw, {"schema_version", "opd"}, "root")
    if raw.get("schema_version") != 1:
        raise ValueError("OPD schema_version must be 1")
    cfg = raw.get("opd")
    defaults = {
        "backend": "tilelang",
        "chunk_tokens": 256,
        "student_entropy_interval": 0,
        "teacher_entropy_interval": 0,
        "fused_backward": True,
        "student_temperature": 1.0,
        "teacher_temperature": 1.0,
        "coefficient": 1.0,
        "domain_key": "domain",
        "head_cache_bytes": 8 * 1024**3,
        "head_parallel_size": 1,
        "timeout_seconds": 1800,
        "max_context_tokens": 32768,
        "prefetch_rollouts": False,
        "sync_policy_binding": False,
        "ep_share_heads": True,
        "dense_share_heads": False,
        "hidden_prefetch": True,
        "hidden_prefetch_bytes": 512 * 1024**2,
        "hidden_prefetch_per_endpoint": 4,
        "row_selection": "auto",
        "ep_align_microbatches": False,
        "max_policy_lag_optimizer_steps": 1,
    }
    if isinstance(cfg, dict) and "ep_prefetch_hidden" in cfg:
        if "hidden_prefetch" in cfg:
            raise ValueError("Use only hidden_prefetch, replacing ep_prefetch_hidden")
        logging.getLogger(__name__).warning("ep_prefetch_hidden is deprecated; use hidden_prefetch")
        cfg["hidden_prefetch"] = cfg.pop("ep_prefetch_hidden")
    _keys(cfg, {*defaults, "teachers", "domains", "placement"}, "opd")
    cfg = defaults | cfg
    if cfg["backend"] not in {"torch", "tilelang"}:
        raise ValueError("OPD backend must be torch or tilelang")
    # PyYAML reads unquoted off as False. Normalize before fingerprinting.
    if cfg["row_selection"] is False:
        cfg["row_selection"] = "off"
    if cfg["row_selection"] not in ("auto", "required", "off"):
        raise ValueError("row_selection must be auto, required or off")
    for key in (
        "chunk_tokens", "head_cache_bytes", "head_parallel_size", "max_context_tokens",
        "hidden_prefetch_bytes", "hidden_prefetch_per_endpoint",
    ):
        _positive(cfg[key], key, integer=True)
    for key in ("student_entropy_interval", "teacher_entropy_interval"):
        _positive(cfg[key], key, integer=True, zero=True)
    _positive(cfg["max_policy_lag_optimizer_steps"], "max_policy_lag_optimizer_steps", integer=True, zero=True)
    for key in ("fused_backward", "ep_share_heads", "dense_share_heads", "hidden_prefetch", "ep_align_microbatches"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if type(cfg["prefetch_rollouts"]) is not bool:
        raise ValueError("prefetch_rollouts must be a boolean")
    if type(cfg["sync_policy_binding"]) is not bool:
        raise ValueError("sync_policy_binding must be a boolean")
    if cfg["sync_policy_binding"] and cfg["prefetch_rollouts"]:
        raise ValueError("sync_policy_binding requires prefetch_rollouts=false")
    if cfg["prefetch_rollouts"] and cfg["max_policy_lag_optimizer_steps"] == 0:
        raise ValueError("Prefetched rollouts require at least one optimizer step of allowed policy lag")
    for key in ("student_temperature", "teacher_temperature", "timeout_seconds"):
        _positive(cfg[key], key)
    _positive(cfg["coefficient"], "coefficient", zero=True)
    if not isinstance(cfg["domain_key"], str) or not cfg["domain_key"]:
        raise ValueError("domain_key must be a nonempty string")
    for key in ("teachers", "domains"):
        if not isinstance(cfg.get(key), dict) or not cfg[key]:
            raise ValueError(f"{key} must be a nonempty mapping")
    for name, teacher in cfg["teachers"].items():
        _keys(teacher, {"version", "endpoints", "model_hash"}, f"teacher {name}")
        if "model_hash" in teacher:
            value = teacher["model_hash"]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Teacher {name} model_hash must be a lowercase SHA256 digest")
        if not isinstance(name, str) or not isinstance(teacher.get("version"), str) or not teacher["version"]:
            raise ValueError("Teacher id and immutable version must be strings")
        urls = teacher.get("endpoints")
        if (
            not isinstance(urls, list)
            or not urls
            or any(not isinstance(url, str) or not url.startswith(("http://", "https://")) for url in urls)
        ):
            raise ValueError(f"Teacher {name} requires HTTP endpoints")
    for name, domain in cfg["domains"].items():
        _keys(domain, {"teacher", "sampling_weight"}, f"domain {name}")
        if not isinstance(name, str) or domain.get("teacher") not in cfg["teachers"]:
            raise ValueError(f"Invalid teacher for domain {name}")
        _positive(domain.get("sampling_weight"), f"{name}.sampling_weight", zero=True)
    if sum(d["sampling_weight"] for d in cfg["domains"].values()) <= 0:
        raise ValueError("Domain sampling weights must have a positive sum")
    if "placement" in cfg:
        _keys(cfg["placement"], {"learner_nodes", "rollout_nodes"}, "placement")
        for role in ("learner_nodes", "rollout_nodes"):
            nodes = cfg["placement"].get(role)
            if not isinstance(nodes, list) or not nodes or any(not isinstance(n, str) for n in nodes):
                raise ValueError(f"placement.{role} must list Ray node IP addresses")
        if set(cfg["placement"]["learner_nodes"]) & set(cfg["placement"]["rollout_nodes"]):
            raise ValueError("MOPD learner and rollout nodes must be disjoint")
    cfg["fingerprint"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    semantics = {
        "domains": cfg["domains"],
        "domain_key": cfg["domain_key"],
        "teachers": {name: item["version"] for name, item in cfg["teachers"].items()},
    }
    model_hashes = {name: item["model_hash"] for name, item in cfg["teachers"].items() if "model_hash" in item}
    if model_hashes:
        semantics["teacher_model_hashes"] = model_hashes
    cfg["sampling_fingerprint"] = hashlib.sha256(json.dumps(semantics, sort_keys=True).encode()).hexdigest()
    return cfg


def _configure_routing_replay(args, cfg):
    if getattr(args, "use_rollout_routing_replay", False):
        # Also normalize direct callers and overrides applied after CLI parsing.
        args.use_routing_replay = True
    if not getattr(args, "use_routing_replay", False):
        return
    if cfg["prefetch_rollouts"]:
        raise ValueError("Synchronous MOPD routing replay requires prefetch_rollouts=false")
    experts = getattr(args, "num_experts", None)
    topk = getattr(args, "moe_router_topk", None)
    if not experts or not topk or not 1 <= topk <= experts:
        raise ValueError("MOPD routing replay requires an MoE student with 1 <= moe_router_topk <= num_experts")
    if getattr(args, "moe_router_fusion", False):
        raise ValueError("MOPD routing replay requires unfused router top-k. Disable --moe-router-fusion")
    balancing = getattr(args, "moe_router_load_balancing_type", None) or []
    if "sinkhorn" in balancing or "quantile_balancing" in balancing:
        raise ValueError("MOPD routing replay requires a replayable top-k router")
    capacity = getattr(args, "moe_expert_capacity_factor", None)
    if capacity is not None and capacity >= 0:
        raise ValueError("MOPD routing replay requires dropless MoE. Remove --moe-expert-capacity-factor")
    if getattr(args, "routing_replay_prefetch_microbatches", 0) < 0:
        raise ValueError("--routing-replay-prefetch-microbatches must be non-negative")


def configure(args):
    if not enabled(args):
        if getattr(args, "opd_objective", "sampled") == "full_vocab_reverse_kl":
            raise ValueError("--opd-objective full_vocab_reverse_kl requires --use-opd")
        if getattr(args, "opd_config", None):
            raise ValueError("--opd-config requires --use-opd --opd-objective full_vocab_reverse_kl")
        return
    if not getattr(args, "opd_config", None):
        raise ValueError("Full-vocabulary OPD requires --opd-config")
    cfg = load_config(args.opd_config)
    if cfg["head_parallel_size"] > 1 and getattr(args, "tensor_model_parallel_size", 1) != 1:
        raise ValueError("MOPD head_parallel_size > 1 requires TP=1")
    if getattr(args, "opd_type", None) is not None or getattr(args, "opd_teacher_load", None) is not None:
        raise ValueError("Full-vocabulary OPD uses the teacher registry, not --opd-type/--opd-teacher-load")
    if getattr(args, "loss_type", "policy_loss") not in {"policy_loss", "full_vocab_opd"}:
        raise ValueError("Full-vocabulary OPD cannot be combined with another loss type")
    for name in (
        "use_critic",
        "use_kl_loss",
        "keep_old_actor",
        "enable_mtp_training",
        "allgather_cp",
        "calculate_per_token_loss",
        "colocate",
        "recompute_loss_function",
        "tp_comm_overlap",
        "use_megatron_fsdp",
        "use_torch_fsdp2",
        "partial_rollout",
    ):
        if getattr(args, name, False):
            raise ValueError(f"Full-vocabulary OPD does not yet support {name}")
    for name in ("pipeline_model_parallel_size", "context_parallel_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"Full-vocabulary OPD requires {name}=1")
    if getattr(args, "virtual_pipeline_model_parallel_size", None) not in (None, 1):
        raise ValueError("Full-vocabulary OPD does not support VPP")
    if getattr(args, "kl_coef", 0) != 0:
        raise ValueError("Full-vocabulary OPD requires --kl-coef 0")
    if not getattr(args, "bf16", False):
        raise ValueError("Full-vocabulary OPD currently requires --bf16")
    if getattr(args, "fp8", None):
        raise ValueError("Full-vocabulary OPD does not support FP8")
    if getattr(args, "custom_reward_post_process_path", None) is not None:
        raise ValueError("Pure MOPD cannot use a sampled-OPD reward postprocessor")
    if getattr(args, "train_backend", "megatron") != "megatron":
        raise ValueError("Full-vocabulary MOPD currently requires the Megatron training backend")
    _configure_routing_replay(args, cfg)
    if getattr(args, "opd_resolved", None) != cfg:
        logging.getLogger(__name__).info(
            "Resolved full-vocabulary OPD configuration: %s", json.dumps(cfg, sort_keys=True)
        )
    args.opd_resolved = cfg
    args.loss_type = "full_vocab_opd"
    args.compute_advantages_and_returns = False
    args.rewards_normalization = False
    if getattr(args, "custom_rm_path", None) not in (None, "slime.opd.rollout.reward_func"):
        raise ValueError("Pure MOPD requires its hidden-target reward hook")
    args.custom_rm_path = "slime.opd.rollout.reward_func"
    return cfg
