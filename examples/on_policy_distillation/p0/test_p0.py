"""CPU contracts for the opt-in evaluation and timing scripts."""

import os
from pathlib import Path
import pytest
import torch
from types import SimpleNamespace


@pytest.fixture
def modules(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    monkeypatch.setenv("P0_METRICS", str(tmp_path))
    import holdout
    import stages
    import p0_learner
    import p0_hooks

    return SimpleNamespace(h=holdout, s=stages, l=p0_learner, hooks=p0_hooks)


def test_frozen_indices_and_token_weighting(modules):
    h = modules.h
    idx, n = h.slices(
        [dict(tokens=list(range(6)), mask=[1, 0, 1, 1]), dict(tokens=list(range(4)), mask=[0, 1])]
    )
    assert idx == [1, 3, 4, 8] and n == [3, 1]
    ts, nt, ss, ns = h.statistics(torch.tensor([1.0, 2.0, 3.0, 4.0]), n)
    assert ts / nt == 2.5 and ss / ns == 3
    with pytest.raises(ValueError):
        h.slices([dict(tokens=[1, 2], mask=[0])])
    with pytest.raises(ValueError):
        h.statistics(torch.ones(3), n)


def test_eval_restoration(modules, monkeypatch):
    m = torch.nn.Linear(2, 2)
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "replay_backward")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a: None)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError), modules.h.natural(m):
        assert not torch.is_grad_enabled() and not m.training
        assert os.environ["ROUTING_REPLAY_STAGE"] == "fallthrough"
        torch.rand(3)
        raise RuntimeError
    assert m.training and torch.is_grad_enabled() and torch.equal(before, torch.get_rng_state())
    assert os.environ["ROUTING_REPLAY_STAGE"] == "replay_backward"


def test_policy_and_timing(modules):
    s = modules.s
    assert s.get_lag([["1", "1"], ["2"]], 2) == {0: 1, 1: 1}
    for v in [[], ["7"], ["1", "2"], ["5"], ["a"]]:
        with pytest.raises(ValueError):
            s.get_lag([v], 3)
    a, b, c = [dict(start=x * 10**9, end=y * 10**9) for x, y in [(1, 4), (2, 5), (6, 7)]]
    assert s.overlap(a, b) == 2 and s.overlap(b, c) == 0 and s.union([c, b, a]) == 5
    fit = s.fit([(100, 3), (200, 5), (500, 11)])
    assert fit["fixed_s"] == pytest.approx(1)
    assert fit["s_per_1k"] == pytest.approx(20)
    with pytest.raises(ValueError):
        s.fit([(1, 1), (1, 1), (1, 1)])


def test_compare(modules):
    def curve(a, b):
        return {10: {"kl_sample": a, "kl_token": b}}

    points = modules.s.comparison(
        dict(A=curve(1, 1), Aprime=curve(1.05, 1.01), B=curve(1, 1), C=curve(1.04, 1.04))
    )
    assert points[0]["limit"] == 0.03 and not points[0]["C_pass"]
    assert points[1]["limit"] == pytest.approx(0.05) and points[1]["C_pass"]


def test_hook_identity(modules):
    class Dummy:
        def add(self, x):
            return 1 + x

    calls = []

    def measure(fn, *a, **kw):
        calls.append(fn.__name__)
        return fn(*a, **kw)

    modules.hooks.wrap(Dummy, "add", measure)
    assert Dummy().add(x=3) == 4 and calls == ["add"]
    handlers = {}
    modules.l.register(handlers)
    assert "slime.backends.megatron_utils.actor" in handlers


def test_inventory_observes_real_dtype(modules, monkeypatch):
    m = torch.nn.Linear(5, 2, bias=False, dtype=torch.bfloat16)
    m.weight.main_grad = torch.zeros((5, 2))
    state = {m.weight: {"exp_avg": torch.zeros(5), "exp_avg_sq": torch.zeros(5)}}
    obj = SimpleNamespace(
        model=[m],
        optimizer=SimpleNamespace(optimizer=SimpleNamespace(state=state)),
        args=SimpleNamespace(exp_avg_dtype=torch.bfloat16),
    )
    observed = modules.l.inventory(obj)
    assert observed["tallies"] == {
        "param/cpu/torch.bfloat16": 20,
        "grad/cpu/torch.float32": 40,
        "exp_avg/cpu/torch.float32": 20,
        "exp_avg_sq/cpu/torch.float32": 20,
    }
    assert observed["requested"] == "torch.bfloat16"


def test_rollout_measurement_and_tp_join(modules, tmp_path):
    import json

    p = tmp_path

    def save(file, items):
        (p / file).write_text("".join(json.dumps(x) + "\n" for x in items))

    save(
        "publish.jsonl",
        [
            dict(version=1),
            dict(
                version=2,
                start=0,
                end=10**10,
                bytes=20,
                buckets=1,
                all_gather_param=1,
                _ep_gather_and_convert=2,
                ep_convert_s=0.3,
                convert_to_hf=0.4,
                send_s=2,
                nccl_s=1,
            ),
        ],
    )
    server = [
        dict(tp=i, start=3 * 10**9, end=4 * 10**9, stage="receive_weights_from_distributed", size=20)
        for i in range(2)
    ]
    server.extend(
        dict(tp=i, start=4 * 10**9, end=5 * 10**9, stage="load_weights_from_distributed", size=0)
        for i in range(2)
    )
    row = modules.s.publication_rows(p, server)[0]
    assert row["load_s"] == row["receive_s"] == 1 and row["gather_s"] == 2.7
    assert row["bytes"] == 20 and row["residual_s"] == pytest.approx(3.9)
    with pytest.raises(AssertionError):
        modules.s.publication_rows(p, server[1:])


def test_holdout_accumulator_matches_dense_kl(modules):
    torch.manual_seed(17)
    from slime.opd.linear_kl import fused_linear_reverse_kl

    student = torch.randn((7, 4), requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(11, 4))
    weight.main_grad = torch.full_like(weight, 3.0)
    teacher = torch.randn(4, 6)
    head = torch.randn(11, 6)
    rows, counts = modules.h.slices(
        [dict(tokens=[1, 2, 3, 4, 5], mask=[1, 1, 0, 1]), dict(tokens=[1, 2], mask=[1])]
    )
    with torch.no_grad():
        chosen = student[rows]
        kl = fused_linear_reverse_kl(chosen, weight, teacher, head, chunk_tokens=2, accumulate_main_grad=True)
        logp = (chosen @ weight.T).log_softmax(-1)
        ref = (logp.exp() * (logp - (teacher @ head.T).log_softmax(-1))).sum(-1)
        torch.testing.assert_close(
            modules.h.statistics(kl, counts), modules.h.statistics(ref, counts), atol=2e-6, rtol=1e-6
        )
    assert torch.all(weight.main_grad == 3.0) and weight.grad is None and student.grad is None
