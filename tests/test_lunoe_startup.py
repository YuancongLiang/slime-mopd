"""Ray API doubles only. No server, placement group or cluster is required."""

import sys
from types import SimpleNamespace as NS

import pytest

NUM_GPUS = 0


def test_ports_on_actual_hosts_and_sparse_ranks(monkeypatch):
    from slime.backends.sglang_utils import engine_group as eg

    calls = []

    def engine(host):
        def allocate(start_port=10000, consecutive=1):
            calls.append((host, start_port, consecutive))
            return host, start_port + 3

        return NS(_get_current_node_ip_and_free_port=NS(remote=allocate))

    monkeypatch.setattr(eg.ray, "get", lambda refs: refs)
    args = NS(rollout_num_gpus_per_engine=1, num_gpus_per_node=8, sglang_dp_size=2)
    ports, cursors = eg._allocate_rollout_engine_addr_and_ports_normal(
        args=args, rollout_engines=[(1, engine("a")), (3, engine("a")), (4, engine("b"))], worker_type="prefill"
    )
    assert set(ports) == {1, 3, 4} and len(calls) == 5
    assert ports[1]["dist_init_addr"] == "a:15006"
    assert ports[3]["port"] == 15038 and ports[4]["host"] == "b"
    assert max(cursors.values()) == 15073
    ports, _ = eg._allocate_rollout_engine_addr_and_ports_normal(
        args=args,
        rollout_engines=[(4, engine("a")), (5, engine("b"))],
        rank_offset=4,
        num_gpus_per_engine=16,
        base_port=max(cursors.values()),
    )
    assert ports[4]["dist_init_addr"] == ports[5]["dist_init_addr"] == "a:15078"


@pytest.mark.parametrize("custom,fail", [(False, False), (True, False), (False, True)])
def test_train_workers_order(monkeypatch, custom, fail):
    from slime.ray import actor_group as ag

    events = []

    class Remote:
        def options(self, **kwargs):
            return self

        def remote(self, world, rank, address, port):
            events.append(("create", rank, address))

            def configure(addr, port):
                events.append(("configure", rank, addr))

            return NS(
                rank=rank,
                get_master_addr_and_port=NS(remote=lambda: ("master", 1234)),
                configure_master=NS(remote=configure),
            )

    def get(value):
        events.append(("get",))
        if fail:
            raise RuntimeError("unavailable")
        return value

    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.actor", NS(MegatronTrainRayActor=object))
    monkeypatch.setattr(ag, "PlacementGroupSchedulingStrategy", lambda **kw: None)
    monkeypatch.setattr(ag.ray, "remote", lambda **kw: lambda cls: Remote())
    monkeypatch.setattr(ag.ray, "get", get)
    monkeypatch.setattr(ag.ray, "kill", lambda actor, **kw: events.append(("kill", actor.rank)))
    args = NS(train_env_vars={}, offload_train=False, use_routing_replay=False)
    group = ag.RayTrainGroup(args, 1, 3, None, actor_cls=object if custom else None)
    pg = (object(), [0, 1, 2], [0, 1, 2])
    if fail:
        with pytest.raises(RuntimeError):
            group._allocate_gpus_for_actor(pg, 1)
        assert events[-3:] == [("kill", i) for i in range(3)]
        assert not group._actor_handlers
    else:
        group._allocate_gpus_for_actor(pg, 1)
        if custom:
            assert events[1] == ("get",) and events[2] == ("create", 1, "master")
        else:
            assert events[:3] == [("create", i, None) for i in range(3)]
            assert events[4:6] == [("configure", i, "master") for i in (1, 2)]


def test_delayed_freeze(monkeypatch):
    import socket
    from contextlib import nullcontext
    from slime.backends.sglang_utils.sglang_engine import _defer_early_freeze

    events = []

    def connect(*a, **kw):
        events.append("listen")
        if len(events) < 3:
            raise ConnectionRefusedError
        return nullcontext()

    monkeypatch.setattr(socket, "create_connection", connect)
    dummy = NS(_freeze_gc_after_server_warmup=lambda args: events.append("freeze"))
    _defer_early_freeze(dummy)
    dummy._freeze_gc_after_server_warmup(NS(url=lambda: "http://127.0.0.1:1"))
    assert events == ["listen"] * 3 + ["freeze"]


@pytest.mark.parametrize("fail", [True, False])
def test_two_pool_submission_and_cleanup(monkeypatch, fail):
    from slime.backends.sglang_utils import deployment as deploy
    import ray

    events = []

    class Group:
        def __init__(self, rank):
            self.rank = rank
            self.all_engines = [rank]

        def create_engines(self):
            events.append(("create", self.rank))
            return self.all_engines

        def start_engines(self, cursors, created):
            assert created == self.all_engines
            events.append(("start", self.rank))
            if fail:
                raise RuntimeError("port failure")
            return created, cursors

    config = NS(
        models=[
            NS(
                resolve=lambda args: None,
                has_pd_disaggregation=False,
                has_encoder_disaggregation=False,
                server_groups=[1, 2],
                name="actor",
                update_weights=True,
            )
        ]
    )
    monkeypatch.setattr(deploy, "resolve_sglang_config", lambda _: config)
    monkeypatch.setattr(deploy, "ServerGroupPlacement", lambda **kw: NS(create=lambda i, *a: Group(i)))
    monkeypatch.setattr(deploy, "_start_router", lambda *a, **kw: ("localhost", 1))
    monkeypatch.setattr(ray, "kill", lambda actor, **kw: events.append(("kill", actor)))
    args = NS(
        rollout_external=False,
        colocate=False,
        debug_train_only=False,
        debug_rollout_only=False,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
    )
    if fail:
        with pytest.raises(RuntimeError, match="port failure"):
            deploy.start_rollout_servers(args, None)
        assert events[-2:] == [("kill", 1), ("kill", 2)]
    else:
        _, handles = deploy.start_rollout_servers(args, None)
        assert handles == [1, 2]
    assert events[:3] == [("create", 1), ("create", 2), ("start", 1)]
