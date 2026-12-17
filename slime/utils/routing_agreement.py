"""Rollout-scoped MoE route diagnostics for the actor training forward."""

import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from slime.utils.routing_replay import RoutingReplay
from slime.utils.staleness import version_staleness

_AGES = ("age_0", "age_1", "age_2", "age_3plus", "age_unknown")
_PARTS = ("prompt", "response")
_METRICS = ("overlap", "exact_match", "gate_mass_ratio")


def prepare_buckets(args, batch, version):
    """Pack one metadata column through the very same CP/SP slicer as disk and resident R3."""
    from slime.backends.megatron_utils.cp_utils import prepare_routed_experts_for_routing_replay

    tokens = batch["unconcat_tokens"]
    histories = batch.get("weight_versions") or [None] * len(tokens)
    present = batch.get("routing_capture_present") or [True] * len(tokens)
    columns = []
    for ids, response, history, captured in zip(tokens, batch["response_lengths"], histories, present, strict=True):
        age = version_staleness(history, version)
        bucket = 1 + 2 * (4 if age is None else min(age, 3))
        # R3 captures router inputs 0..T-2. The last prompt input still
        # belongs to prefill, even though its logit predicts the first answer.
        column = torch.zeros((len(ids) - 1, 1, 1), dtype=torch.int8, device="cpu")
        if captured:
            prompt = len(ids) - response
            column[:prompt] = bucket
            column[prompt:] = bucket + 1
        columns.append(column)

    # The R3 filler is arange % num_experts. Modulo one makes every
    # per-sample tail, CP gap and packing pad land in the discard bin 0.
    packed = prepare_routed_experts_for_routing_replay(
        columns,
        tokens,
        num_experts=1,
        data_pad_size_multiplier=args.data_pad_size_multiplier,
        sequence_parallel=args.sequence_parallel,
        allgather_cp=args.allgather_cp,
    )
    return packed.flatten()


def _mass_ratio(router, scores, natural, replayed, selected):
    # Compare masses before the separate top-k renormalizations. Reuse the
    # replay gather read-only, even when its dtype is already FP32.
    expected = scores.gather(1, natural).float()
    actual = selected.float()
    if router.score_function == "softmax":
        if not router.config.moe_router_pre_softmax:
            # The full softmax denominator cancels. Only exponentiate 2k logits.
            shift = torch.maximum(expected.amax(1, keepdim=True), actual.amax(1, keepdim=True))
            expected = (expected - shift).exp()
            actual = (actual - shift).exp()
    elif router.expert_bias is not None:
        # Sigmoid/sqrtsoftplus bias influences selection only, never gate mass.
        bias = router.expert_bias.float().expand_as(scores)
        expected = expected - bias.gather(1, natural)
        actual = actual - bias.gather(1, replayed)
    return actual.sum(1) / expected.sum(1).clamp_min(1e-30)


class RoutingAgreement:
    def __init__(self, args, version, device):
        self.args = args
        self.version = version
        self.buckets = None
        # Global layer numbers give every PP stage the same reduction shape.
        # FP64 avoids losing small contributions in large, highly skewed bins.
        self.totals = torch.zeros(
            (args.num_layers, 1 + len(_AGES) * len(_PARTS), 4), dtype=torch.float64, device=device
        )

    @contextmanager
    def activate(self):
        # Scope to actor training only. The old-policy logprob pass may
        # independently walk the same replay_forward cursors before training.
        if RoutingReplay.agreement is not None:
            raise RuntimeError("Nested routing agreement collection")
        RoutingReplay.agreement = self
        try:
            yield self
        finally:
            RoutingReplay.agreement = None
            self.buckets = None

    def prepare(self, batch):
        from megatron.core import mpu

        # Without SP all TP ranks see the same rows. Count each exactly once.
        if not self.args.sequence_parallel and mpu.get_tensor_model_parallel_rank() != 0:
            return
        self.buckets = prepare_buckets(self.args, batch, self.version).to(
            device=self.totals.device, dtype=torch.long, non_blocking=True
        )

    @torch.no_grad()
    def observe(self, router, scores, natural, replayed, selected):
        if self.buckets.numel() != scores.size(0):
            raise RuntimeError(f"Routing agreement expected {self.buckets.numel()} rows, got {scores.size(0)}")
        layer = router.layer_number
        if layer is None or not 1 <= layer <= self.args.num_layers:
            raise ValueError(f"Invalid global MoE layer number {layer}")
        k = natural.size(1)
        hits = (natural.unsqueeze(2) == replayed.unsqueeze(1)).any(2).sum(1)
        ratio = _mass_ratio(router, scores, natural, replayed, selected)
        bins = self.buckets
        if k > 1:
            # Ordinary RL permits a few uncaptured rows represented by all zeros.
            # For k=1, expert zero is a legitimate selection.
            bins = bins.masked_fill((replayed == 0).all(1), 0)
        values = torch.stack((torch.ones_like(ratio), hits.float() / k, hits == k, ratio), 1)
        self.totals[layer - 1].index_add_(0, bins, values.double())

    def reduce(self):
        if dist.is_initialized():
            dist.all_reduce(self.totals)

    def report(self, rollout_id, step):
        """One host transfer on the logging rank after the final optimizer step."""
        counts = self.totals.cpu()[:, 1:].reshape(self.args.num_layers, len(_AGES), len(_PARTS), 4)
        groups = {"all": counts.sum((1, 2))}
        for i, age in enumerate(_AGES):
            groups[age] = counts[:, i].sum(1)
            for j, part in enumerate(_PARTS):
                groups[f"{age}/{part}"] = counts[:, i, j]
        for j, part in enumerate(_PARTS):
            groups[part] = counts[:, :, j].sum(1)

        log = {}
        record = {"rollout_id": rollout_id, "step": step, "weight_version": self.version, "groups": {}}
        for group, rows in groups.items():
            layers = {
                i: {"tokens": int(n), **{key: value / n for key, value in zip(_METRICS, sums, strict=True)}}
                for i, (n, *sums) in enumerate(rows.tolist(), start=1)
                if n
            }
            if not layers:
                continue
            summary = {"layer_tokens": sum(layer["tokens"] for layer in layers.values())}
            for key in _METRICS:
                worst = min(layers, key=lambda i: layers[i][key])
                summary[key] = sum(layer[key] for layer in layers.values()) / len(layers)
                summary[f"{key}_worst"] = layers[worst][key]
                summary[f"{key}_worst_layer"] = worst
            record["groups"][group] = {"summary": summary, "layers": layers}
            # Detailed joint bins stay in JSONL to bound tracking cardinality.
            if "/" not in group:
                prefix = "train/routing_agreement/" + ("" if group == "all" else group + "/")
                log.update(
                    {prefix + k: v for k, v in summary.items() if group == "all" or not k.endswith("_layer")}
                )

        directory = getattr(self.args, "opd_metrics_dir", None) or getattr(self.args, "save", None) or "."
        path = Path(
            getattr(self.args, "routing_agreement_jsonl", None) or Path(directory) / "routing_agreement.jsonl"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
        return log
