"""Benchmark OPD head+loss forward/backward on fixed hidden states, without backbones."""

import argparse
import json
import os
import statistics
import tempfile

import torch
import torch.distributed as dist

from .linear_kl import Workspace, fused_linear_reverse_kl


def sampled_policy_loss(logits, labels, old_log_probs, teacher_log_probs, *, chunk_tokens=256):
    """Slime's zero-task-reward OPD advantages and clipped policy loss, including entropy logging."""
    from slime.utils.ppo_utils import calculate_log_probs_and_entropy, compute_policy_loss

    log_probs, entropy = calculate_log_probs_and_entropy(
        logits, labels, None, with_entropy=True, chunk_size=chunk_tokens, with_entropy_grad=False
    )
    log_probs = log_probs.flatten()
    old_log_probs, teacher_log_probs = old_log_probs.flatten(), teacher_log_probs.flatten()
    advantages = -(old_log_probs - teacher_log_probs)
    losses, _ = compute_policy_loss(old_log_probs - log_probs, advantages, 0.2, 0.2)
    return losses, entropy


def _measure(runs, iterations, rounds):
    for run in runs.values():
        run()
        run()
    torch.cuda.synchronize()
    stats = {name: {"rounds_ms": [], "peak_allocated_gib": 0, "incremental_peak_gib": 0} for name in runs}
    for index in range(rounds):
        # Alternate the order to reduce bias from other workloads on the same GPUs.
        for name in (reversed(runs) if index % 2 else runs):
            entry = stats[name]
            if dist.is_initialized():
                dist.barrier()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                value = runs[name]()
            end.record()
            end.synchronize()
            peak = torch.cuda.max_memory_allocated()
            ms = torch.tensor(start.elapsed_time(end) / iterations, device="cuda")
            if dist.is_initialized():
                dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            entry["rounds_ms"].append(ms.item())
            entry["peak_allocated_gib"] = max(entry["peak_allocated_gib"], peak / 1024**3)
            entry["incremental_peak_gib"] = max(entry["incremental_peak_gib"], (peak - baseline) / 1024**3)
            entry["mean_objective"] = value.float().mean().item()
            del value
    for entry in stats.values():
        entry["forward_backward_ms"] = statistics.median(entry["rounds_ms"])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=248320)
    parser.add_argument("--chunk-tokens", type=int, default=256)
    parser.add_argument("--backend", choices=["torch", "tilelang"], default="tilelang")
    backward = parser.add_mutually_exclusive_group()
    backward.add_argument("--fused-backward", action=argparse.BooleanOptionalAction, default=True)
    backward.add_argument("--compare-backward", action="store_true", help="Compare recomputation and eager gradients")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1, help="Report the median over this many timed rounds")
    parser.add_argument(
        "--objective", choices=["full_vocab_reverse_kl", "sampled", "both"], default="full_vocab_reverse_kl"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.compare_backward and args.objective != "full_vocab_reverse_kl":
        parser.error("--compare-backward requires --objective full_vocab_reverse_kl")
    if min(args.rows, args.hidden_size, args.vocab_size, args.chunk_tokens, args.iterations, args.rounds) <= 0:
        parser.error("All dimensions and iteration counts must be positive")
    rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if args.objective != "full_vocab_reverse_kl" and world != 1:
        parser.error("The sampled head microbenchmark currently supports TP=1 only; use replay for TP comparisons")
    torch.cuda.set_device(rank)
    rendezvous = tempfile.TemporaryDirectory()
    if world > 1:
        dist.init_process_group("nccl")
    elif args.objective != "full_vocab_reverse_kl":
        dist.init_process_group("nccl", init_method=f"file://{rendezvous.name}/store", rank=0, world_size=1)
    group = dist.group.WORLD if world > 1 else None
    try:
        torch.manual_seed(args.seed)
        local_vocab = (args.vocab_size + world - 1) // world
        h = torch.randn(args.rows, args.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        th = torch.randn_like(h)
        torch.manual_seed(args.seed + 1 + rank)
        w = (torch.randn(local_vocab, args.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
        tw = torch.randn_like(w) * 0.02
        w.main_grad = torch.zeros_like(w, dtype=torch.float32)
        w.grad_added_to_main_grad = False

        def reset_grad():
            h.grad = w.grad = None
            w.main_grad.zero_()

        result = vars(args) | {"gpu": torch.cuda.get_device_name(), "tp": world, "rank": rank}
        measured = {}
        if args.objective != "full_vocab_reverse_kl":
            from megatron.core.tensor_parallel.layers import linear_with_grad_accumulation_and_async_allreduce

            from slime.utils.ppo_utils import calculate_log_probs_and_entropy

            # Targets are prepared once and excluded from learner timing. This is not teacher-backbone timing.
            with torch.no_grad():
                logits = h @ w.t()
                labels = torch.multinomial(logits.float().softmax(-1), 1).squeeze(-1)
                old_log_probs, _ = calculate_log_probs_and_entropy(logits, labels, None)
                del logits
                target_start, target_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                target_start.record()
                teacher_log_probs, _ = calculate_log_probs_and_entropy(th @ tw.t(), labels, None)
                target_end.record()
                torch.cuda.synchronize()
                result["sampled_target_head_logprob_setup_ms"] = target_start.elapsed_time(target_end)

            def run_sampled():
                reset_grad()
                logits = linear_with_grad_accumulation_and_async_allreduce(
                    h, w, None, True, False, False, tp_group=dist.group.WORLD
                )
                value, _ = sampled_policy_loss(
                    logits, labels, old_log_probs, teacher_log_probs, chunk_tokens=args.chunk_tokens
                )
                value.mean().backward()
                return value

            measured.update(_measure({"sampled": run_sampled}, args.iterations, args.rounds))
            result["sampled_reverse_kl_estimate"] = (old_log_probs - teacher_log_probs).mean().item()
            del labels, old_log_probs, teacher_log_probs
            reset_grad()
            torch.cuda.empty_cache()

        workspace = Workspace()

        def run_full(fused=args.fused_backward):
            reset_grad()
            value = fused_linear_reverse_kl(
                h,
                w,
                th,
                tw,
                tp_group=group,
                vocab_size=args.vocab_size,
                backend=args.backend,
                chunk_tokens=args.chunk_tokens,
                workspace=workspace,
                accumulate_main_grad=True,
                row_weights=row_weights if fused else None,
            )
            value.mean().backward()
            return value

        if args.objective != "sampled":
            row_weights = h.new_full((args.rows,), 1 / args.rows, dtype=torch.float32)
            runs = {"full_vocab_reverse_kl": run_full}
            if args.compare_backward:
                # Keep the reference on CPU. A second FP32 main_grad can exceed the GPU budget.
                ref = run_full(False).detach().cpu(), h.grad.cpu(), w.main_grad.cpu()
                actual = run_full(True).detach().cpu(), h.grad.cpu(), w.main_grad.cpu()
                errors = torch.stack([(x.float() - y.float()).abs().max() for x, y in zip(ref, actual, strict=True)])
                del ref, actual
                if group is not None:
                    errors = errors.cuda()
                    dist.all_reduce(errors, op=dist.ReduceOp.MAX, group=group)
                result["max_abs_error"] = dict(zip(("kl", "dh", "main_grad"), errors.tolist(), strict=True))
                runs = {"recompute": lambda: run_full(False), "fused": lambda: run_full(True)}
            measured.update(_measure(runs, args.iterations, args.rounds))
            # The warmup already allocated the persistent vocabulary scratch,
            # so incremental_peak_gib alone cannot show its cost.
            for name in runs:
                measured[name]["workspace_mib"] = (
                    sum(tensor.nbytes for buffers in workspace.buffers.values() for tensor in buffers.values()) / 1024**2
                )
        for value in measured.values():
            value["response_tokens_per_second"] = args.rows / (value["forward_backward_ms"] / 1000)
        if args.compare_backward:
            ratio = measured["fused"]["forward_backward_ms"] / measured["recompute"]["forward_backward_ms"]
            result.update(results=measured, time_reduction_percent=100 * (1 - ratio))
        elif args.objective == "both":
            ratio = (
                measured["full_vocab_reverse_kl"]["forward_backward_ms"] / measured["sampled"]["forward_backward_ms"]
            )
            result |= {
                "results": measured,
                "head_loss_time_multiplier": ratio,
                "head_loss_overhead_percent": (ratio - 1) * 100,
                "head_loss_throughput_drop_percent": (1 - 1 / ratio) * 100,
            }
        else:
            result |= measured[args.objective]
        if "full_vocab_reverse_kl" in measured:
            result["mean_kl"] = measured["full_vocab_reverse_kl"]["mean_objective"]
        print(json.dumps(result, indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        rendezvous.cleanup()


if __name__ == "__main__":
    main()
