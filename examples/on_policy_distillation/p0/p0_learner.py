"""Process-local, opt-in timestamps and optimizer tensor inventory."""

import os
import time
import collections
from pathlib import Path
from p0_hooks import wrap, log

root = Path(os.environ["P0_METRICS"])


def register(handlers):
    handlers.update(
        {
            "slime.backends.megatron_utils.actor": actor,
            "slime.backends.megatron_utils.model": model,
            "slime.backends.megatron_utils.update_weight.update_weight_from_distributed": publication,
            "slime.rollout.sglang_rollout": rollout,
            "slime.backends.sglang_utils.sglang_engine": engine,
        }
    )


def inventory(self):
    import torch

    tally = collections.Counter()

    def record(label, t):
        if torch.is_tensor(t):
            tally[f"{label}/{t.device.type}/{t.dtype}"] += t.numel() * t.element_size()

    for m in self.model:
        for p in m.parameters():
            record("param", p)
            record("grad", getattr(p, "main_grad", None))
    for opt in getattr(self.optimizer, "chained_optimizers", [self.optimizer]):
        for state in opt.optimizer.state.values():
            for name, t in state.items():
                if name != "step":
                    record(name, t)
        for group in getattr(opt, "shard_fp32_from_float16_groups", []):
            for t in group:
                record("fp32_shard", t)
    return dict(
        tallies=dict(tally),
        threads=torch.get_num_threads(),
        allocated=torch.cuda.memory_allocated(),
        peak=torch.cuda.max_memory_allocated(),
        requested=str(self.args.exp_avg_dtype),
    )


def actor(mod):
    import torch.distributed as dist

    def measure(fn, self, rollout_id, *args, **kw):
        t = time.time_ns()
        result = fn(self, rollout_id, *args, **kw)
        end = time.time_ns()
        rank = dist.get_rank()
        data = dict(start=t, end=end, batch=rollout_id, step=self.args._opd_optimizer_steps)
        if rollout_id in (1, 2):
            data.update(inventory(self))
        log(root / f"learner-{rank}.jsonl", data)
        interval = int(os.getenv("P0_HOLDOUT", "0"))
        if interval and data["step"] % interval == 0:
            from holdout import evaluate

            evaluate(self, root)
        return result

    wrap(mod.MegatronTrainRayActor, "train", measure)


def model(mod):
    def update(fn, *a, **k):
        import torch.distributed as dist

        result = fn(*a, **k)
        if dist.get_rank() == 0:
            log(root / "grad.jsonl", dict(norm=float(result[1])))
        return result

    wrap(mod, "train_one_step", update)


def rollout(mod):
    def sample(fn, *a, **kw):
        start = time.time_ns()
        result = fn(*a, **kw)
        if hasattr(result, "samples") and isinstance(result.samples, list):
            batch = kw["rollout_id"] if "rollout_id" in kw else a[1]

            def flatten(seq):
                for x in seq:
                    if isinstance(x, list):
                        yield from flatten(x)
                    else:
                        yield x

            items = list(flatten(result.samples))
            log(
                root / "rollout.jsonl",
                dict(
                    batch=batch,
                    start=start,
                    end=time.time_ns(),
                    response=[x.response_length for x in items],
                    total=[len(x.tokens) for x in items],
                    versions=[x.weight_versions for x in items],
                    prompt=[x.metadata.get("digest") for x in items],
                    request=[x.opd_target.get("request_id") for x in items],
                ),
            )
        return result

    wrap(mod, "generate_rollout", sample)


def publication(mod):
    import torch
    import torch.distributed as dist

    counter = collections.Counter()

    # Only this module's weight broadcasts use the timing proxy.
    class Comm:
        start = None

        def __getattr__(self, k):
            return getattr(dist, k)

        def broadcast(self, *a, **kw):
            if self.start is None:
                self.start = torch.cuda.Event(enable_timing=True)
                self.start.record()
            return dist.broadcast(*a, **kw)

    comm = Comm()
    mod.dist = comm

    def publish(fn, self):
        if dist.get_rank() != 0:
            return fn(self)
        counter.clear()
        start = time.time_ns()
        result = fn(self)
        log(
            root / "publish.jsonl",
            dict(version=self.weight_version, start=start, end=time.time_ns(), **counter),
        )
        return result

    def meter(fn, *args, **kw):
        if dist.get_rank() != 0:
            return fn(*args, **kw)
        t = time.perf_counter()
        if fn.__name__ == "_ep_gather_and_convert":
            counter["inside_ep"] = 1
        result = fn(*args, **kw)
        elapsed = time.perf_counter() - t
        counter[fn.__name__] += elapsed
        if fn.__name__ == "_ep_gather_and_convert":
            del counter["inside_ep"]
        if fn.__name__ == "convert_to_hf" and counter["inside_ep"]:
            counter["ep_convert_s"] += elapsed
        return result

    def send(fn, *args, **kw):
        tensors = args[4]
        counter["bytes"] += sum(p.nbytes for _, p in tensors)
        counter["buckets"] += 1
        t = time.time_ns()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        refs = fn(*args, **kw)
        b.record()
        b.synchronize()
        if comm.start is not None:
            counter["nccl_s"] += comm.start.elapsed_time(b) / 1000
            comm.start = None
        counter["send_gpu_s"] += a.elapsed_time(b) / 1000
        counter["send_s"] += (time.time_ns() - t) * 1e-9
        return refs

    cls = mod.UpdateWeightFromDistributed
    wrap(cls, "update_weights", publish)
    wrap(cls, "_ep_gather_and_convert", meter)
    wrap(cls, "_update_bucket_weights_from_distributed", meter)
    for key in ("convert_to_hf", "all_gather_param"):
        wrap(mod, key, meter)
    wrap(mod, "update_weights_from_distributed", send)


def engine(mod):
    def phase(fn, self, *a, **kw):
        start = time.time_ns()
        result = fn(self, *a, **kw)
        log(root / "control.jsonl", dict(stage=fn.__name__, start=start, end=time.time_ns()))
        return result

    for name in ("pause_generation", "flush_cache", "continue_generation"):
        wrap(mod.SGLangEngine, name, phase)
