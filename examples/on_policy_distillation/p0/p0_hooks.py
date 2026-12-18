import functools
import importlib.machinery
import json
import os
import sys
import time


def log(path, data):
    with open(path, "a") as f:
        print(json.dumps(data), file=f)


def wrap(cls, name, handler):
    old = getattr(cls, name)

    @functools.wraps(old)
    def call(*args, **kw):
        return handler(old, *args, **kw)

    setattr(cls, name, call)


def server(mod):
    import torch

    def timed(fn, self, *args, **kw):
        t = time.time_ns()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        result = fn(self, *args, **kw)
        b.record()
        b.synchronize()
        size = (
            sum(x.numel() * x.element_size() for _, x in result) if fn.__name__.startswith("receive") else 0
        )
        log(
            os.path.join(os.environ["P0_SERVER_TIMES"], f"updater-{os.getpid()}.jsonl"),
            dict(
                start=t,
                end=time.time_ns(),
                tp=self.tp_rank,
                stage=fn.__name__,
                size=size,
                gpu_ms=a.elapsed_time(b),
            ),
        )
        return result

    for key in (
        "receive_weights_from_distributed",
        "load_weights_from_distributed",
        "begin_weight_update",
        "end_weight_update",
    ):
        wrap(mod.WeightUpdater, key, timed)


def install():
    handlers = {}
    if os.getenv("P0_SERVER_TIMES"):
        handlers["sglang.srt.model_executor.model_runner_components.weight_updater"] = server
    if os.getenv("P0_METRICS"):
        from p0_learner import register

        register(handlers)

    class Finder:
        def find_spec(self, fullname, path, target=None):
            if fullname in handlers:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                if spec:
                    execute = spec.loader.exec_module

                    def load(mod):
                        execute(mod)
                        handlers[fullname](mod)

                    spec.loader.exec_module = load
                    return spec

    sys.meta_path.insert(0, Finder())
