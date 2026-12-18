"""MoE target sharing, EP traffic and end-to-end gradient checks on a small GPT."""

import os
from argparse import Namespace
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save

from slime.opd.protocol import request_id

NUM_GPUS = 2


def _ep_worker(rank, rendezvous, world, replay, ep=None, hp=1, tied=False):
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_capability()[0] == 8:
        os.environ.setdefault("NVTE_FLASH_ATTN_V4", "0")
    from megatron.core import mpu, tensor_parallel
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.transformer_config import TransformerConfig

    from slime.backends.megatron_utils.data import DataIterator, get_batch
    from slime.observability.opd_metrics import get_collector
    from slime.opd.expert_parallel import ep_targets
    from slime.opd.prefetch import prefetch_targets
    from slime.opd.megatron import Targets, distillation_head, loss
    from slime.utils.distributed_utils import init_gloo_group

    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=120)
    )
    init_gloo_group()
    tp = 1 if hp > 1 else world // 2
    mesh = dict(tensor_model_parallel_size=tp, expert_model_parallel_size=ep or world, expert_tensor_parallel_size=1)
    mpu.initialize_model_parallel(**mesh)
    dp_rank = mpu.get_data_parallel_rank()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    torch.manual_seed(123)
    tensor_parallel.model_parallel_cuda_manual_seed(123)
    handle = None
    try:
        options = dict(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            ffn_hidden_size=128,
            num_moe_experts=4,
            **mesh,
            sequence_parallel=tp > 1,
            moe_grouped_gemm=True,
            moe_ffn_hidden_size=64,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.0,
            moe_router_dtype="fp32",
            params_dtype=torch.bfloat16,
            bf16=True,
            hidden_dropout=0,
            attention_dropout=0,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=True)

        def make_model(**kwargs):
            cfg = TransformerConfig(**options, **kwargs)
            model = GPTModel(
                cfg,
                spec,
                vocab_size=128,
                max_sequence_length=64,
                share_embeddings_and_output_weights=tied,
                parallel_output=False,
                position_embedding_type="rope",
            )
            return DistributedDataParallel(
                cfg, DistributedDataParallelConfig(grad_reduce_in_fp32=True), model.cuda().bfloat16()
            )

        student = make_model(recompute_granularity="selective", recompute_modules=["moe_act"])
        reference = make_model()
        reference.module.load_state_dict(student.module.state_dict())
        teacher_width = 96 if tp > 1 or hp > 1 else 64
        teacher = torch.randn(128, teacher_width, generator=torch.Generator().manual_seed(900), dtype=torch.bfloat16) * 0.05
        identity = {"model_hash": "a", "tokenizer_hash": "b", "hidden_size": 64, "vocab_size": 128}
        info = identity | dict(
            protocol=1, teacher_id="a", version="v1", head_hash="a" * 64,
            model_hash="c" * 64, hidden_size=teacher_width,
        )
        args = Namespace(
            hf_checkpoint="test",
            opd_resolved=dict(
                teachers={"a": dict(version="v1", model_hash="c" * 64, endpoints=["http://teacher"])},
                ep_share_heads=True,
                head_parallel_size=hp,
                hidden_prefetch=True,
                hidden_prefetch_bytes=512,
                hidden_prefetch_per_endpoint=2,
                timeout_seconds=10,
                backend="tilelang",
                chunk_tokens=4,
                head_cache_bytes=teacher.nbytes // hp if hp > 1 else 2**20,
                student_temperature=1.0,
                teacher_temperature=1.0,
                coefficient=1.0,
            ),
        )
        lengths = [7, 13] if dp_rank == 0 else [11, 5]
        data = dict(
            total_lengths=lengths,
            response_lengths=[3, 3],
            loss_masks=[],
            tokens=[],
            _opd_cpu_inputs=[],
            opd_targets=[],
            micro_batch_indices=[[0], [1]],
        )
        table, seen = {}, []
        for i, total in enumerate(lengths):
            tokens = torch.arange(total) + dp_rank + i
            mask = torch.tensor([1, 0, 1], dtype=torch.int)
            if hp > 1 and dp_rank % hp == 0 and i == 0:
                mask.zero_()
            key = request_id("a", "v1", tokens.tolist(), 3)
            table[key] = torch.randn(
                3, teacher_width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(500 + dp_rank + i)
            )
            data["tokens"].append(tokens.cuda())
            data["loss_masks"].append(mask.cuda())
            data["_opd_cpu_inputs"].append((tokens, mask))
            data["opd_targets"].append(dict(teacher_id="a", version="v1", endpoint="http://teacher", request_id=key))

        from aiohttp import web

        from slime.agent.aiohttp_threaded import run_app_in_thread

        async def respond(req):
            if req.path == "/info":
                return web.json_response(info)
            if req.method == "DELETE":
                return web.Response(status=204)
            seen.append(req.path)
            if req.path == "/head":
                start, count = (int(req.query[k]) for k in ("start", "count"))
                assert start == (dp_rank % hp if hp > 1 else tp_rank) * count
                assert count == 128 // (tp * hp)
                payload = {"head": teacher[start : start + count]}
            else:
                payload = {"hidden": table[req.path.split("/")[-1]]}
            return web.Response(body=save(payload), headers={"X-OPD-Head": info["head_hash"]})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", respond)
        handle = run_app_in_thread(app, host="127.0.0.1", port=0)
        endpoint = f"http://127.0.0.1:{handle.port}"
        args.opd_resolved["teachers"]["a"]["endpoints"] = [endpoint]
        for target in data["opd_targets"]:
            target["endpoint"] = endpoint
        with patch("slime.opd.megatron.model_identity", return_value=identity):
            runtime = Targets(args)
        reference.module._opd_targets = runtime
        student.module._opd_targets = runtime
        if hp > 1:
            from slime.opd.head_parallel import initialize_head_parallel

            initialize_head_parallel(args, student)
        iterator = DataIterator(data, data["micro_batch_indices"])
        get_collector().start(Namespace(use_opd=True), 0)
        replay_context = nullcontext()
        agreement_context = nullcontext()
        if replay:
            from slime.backends.megatron_utils.actor import MegatronTrainRayActor
            from slime.opd.routing import student_replay
            from slime.utils.routing_agreement import RoutingAgreement
            from slime.utils.routing_replay import register_routing_replay

            os.environ["ENABLE_ROUTING_REPLAY"] = "1"
            register_routing_replay(student.module.decoder.layers[0].mlp.router)
            args.num_layers = args.moe_layer_freq = 1
            args.num_experts = 4
            args.use_rollout_routing_replay = True
            args.data_pad_size_multiplier = 4
            args.sequence_parallel = tp > 1
            args.allgather_cp = False
            args.recompute_granularity = "selective"
            args.recompute_modules = ["moe_act"]
            # Use external routes that vary by sequence and DP rank. The
            # reference independently constructs its local TP slice below.
            data["rollout_routed_experts"] = [
                (torch.arange((length - 1) * 2).reshape(-1, 1, 2) + dp_rank + i) % 4
                for i, length in enumerate(lengths)
            ]
            actor = Namespace(args=args, model=[student])
            actor.fill_routing_replay = MegatronTrainRayActor.fill_routing_replay.__get__(actor)
            replay_context = student_replay(actor, [iterator], [2], data)
            data["weight_versions"] = [["5"], ["4", "5"]]
            agreement_context = RoutingAgreement(args, 5, "cuda").activate()

        active_ranks = torch.zeros(world, dtype=torch.bool, device="cuda")
        with (
            prefetch_targets(args, student, data, last=True),
            replay_context,
            ep_targets(args, student, data),
            agreement_context as agreement,
        ):
            for i in range(2):
                batch = get_batch(iterator, list(data), pad_multiplier=4)
                kwargs = dict(
                    input_ids=batch["tokens"],
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=batch["packed_seq_params"],
                    loss_mask=batch["full_loss_masks"],
                )
                student.zero_grad_buffer()
                reference.zero_grad_buffer()
                mask = batch["loss_masks"][0]
                if replay:
                    os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
                    agreement.prepare(batch)
                with distillation_head(args, student, batch):
                    actual = student(**kwargs)
                if replay:
                    os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
                    rows = batch["tokens"].numel()
                    ids = (torch.arange(rows * 2, device="cuda").view(rows, 2) + dp_rank + i) % 4
                    ids[lengths[i] - 1] = ids.new_tensor([0, 1])
                    ids[lengths[i] :] = torch.arange((rows - lengths[i]) * 2, device="cuda").view(-1, 2) % 4
                    local = ids.chunk(tp)[tp_rank].contiguous()

                    def explicit_topk(scores, *args, indices=local, **kwargs):
                        return scores.gather(1, indices), indices

                    reference.module.decoder.layers[0].mlp.router.router_replay = Namespace(
                        get_replay_topk=explicit_topk
                    )
                actual, _ = loss(args, batch, actual, lambda x, mask=mask: (x * mask).sum() / 2)
                actual.backward()
                student.finish_grad_sync()
                hidden = table[data["opd_targets"][i]["request_id"]].cuda()
                pos = lengths[i] - 4
                p = reference(**kwargs)[0, pos : pos + 3].float().log_softmax(-1)
                q = (hidden @ teacher.cuda().t()).float().log_softmax(-1)
                expected = ((p.exp() * (p - q)).sum(-1) * mask).sum() / 2
                expected.backward()
                reference.finish_grad_sync()
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                norms = torch.zeros(2, device="cuda")
                for (name, param), ref in zip(
                    student.module.named_parameters(), reference.module.parameters(), strict=True
                ):
                    torch.testing.assert_close(
                        param.main_grad,
                        ref.main_grad,
                        atol=0.005,
                        rtol=0.05,
                        msg=lambda message, n=name: f"{n}: {message}",
                    )
                    if ".experts." in name:
                        norms[0] += param.main_grad.abs().sum()
                        norms[1] += ref.main_grad.abs().sum()
                # A final-layer expert can receive only masked rows. Compare
                # activity with the materialized reference on every EP rank
                # before entering the next collective.
                all_norms = norms.new_empty(world, 2)
                dist.all_gather_into_tensor(all_norms, norms.unsqueeze(0))
                active, reference_active = (all_norms > 0).unbind(1)
                assert active.any() and torch.equal(active, reference_active)
                active_ranks |= active

                # Exercise the synchronous consumer on the same model weights
                # and routes, independently of the dense-logits reference.
                reference.zero_grad_buffer()
                with patch.object(runtime, "prefetch", None, create=True), distillation_head(args, reference, batch):
                    synchronous = reference(**kwargs)
                synchronous, _ = loss(args, batch, synchronous, lambda x, mask=mask: (x * mask).sum() / 2)
                synchronous.backward()
                reference.finish_grad_sync()
                torch.testing.assert_close(actual, synchronous, atol=0, rtol=0)
                for p1, p2 in zip(student.parameters(), reference.parameters(), strict=True):
                    torch.testing.assert_close(p1.main_grad, p2.main_grad, atol=0, rtol=0)
        if replay:
            # Only the instrumented student used the replay hook. Loss and
            # every main_grad above must match the uninstrumented model exactly.
            agreement.reduce()
            extra_dp = world // tp - 1
            assert agreement.totals[0, 1:5, 0].tolist() == [
                4 + 8 * extra_dp, 2 + 2 * extra_dp, 10 + 2 * extra_dp, 2 + 2 * extra_dp,
            ]
            # The explicit routes cover all four experts over both batches.
            assert active_ranks.all()
        assert seen.count("/head") == int(dp_rank < hp)
        # Each supervised sample is read once via prefetch and once synchronously.
        # Fully masked samples must never be fetched on either path.
        expected_gets = [
            "/result/" + target["request_id"]
            for target, (_, mask) in zip(data["opd_targets"], data["_opd_cpu_inputs"], strict=True)
            if tp_rank == 0 and mask.any()
        ]
        assert sorted(x for x in seen if x.startswith("/result/")) == sorted(expected_gets * 2)
        assert not hasattr(runtime, "prefetch") and not hasattr(runtime, "transport")
        record = get_collector().snapshot()
        assert record["counters"].get("head_dp_received_bytes", 0) == int(dp_rank >= hp) * teacher.nbytes // (tp * hp)
        if hp > 1:
            assert record["counters"]["head_all_gather_bytes"] > 0
            assert record["counters"]["head_reduce_scatter_bytes"] > 0
            assert max(record["observations"]["head_cache_bytes"]) == teacher.nbytes // hp
            assert record["observations"]["head_group_max_rows"] == [2] * 4
            assert record["observations"]["head_local_rows"][0] == (2 if dp_rank % hp else 0)
        assert record["counters"].get("hidden_prefetched_samples", 0) == (2 if tp_rank == 0 else 0)
        assert record["ep_load"]["input"] == lengths
        assert len(record["ep_load"]["routed"]) == 2
        assert min(record["ep_load"]["routed"]) > 0
        if world > max(tp, hp):
            # A failure on one TP leader must not leave another DP rank
            # entering the expert all-to-all with an incomplete peer set.
            with ep_targets(args, student, data):
                broken = {**batch, "opd_targets": None} if rank == 0 else batch
                with pytest.raises(RuntimeError, match="EP target loading failed"):
                    with distillation_head(args, student, broken):
                        pytest.fail("unexpected MoE forward")
            assert not hasattr(runtime, "ep_target_control")
        # A stale target or a mismatched checkpoint on only one peer must
        # fail collectively, before launching any shard broadcasts.
        if hp == world:
            runtime.client.close()
            return
        runtime.shared_heads.clear()
        if rank == world - 1:
            data["opd_targets"][0]["version"] = "stale"
        with pytest.raises(ValueError, match="Invalid EP teacher target"):
            with ep_targets(args, student, data):
                pytest.fail("unexpected forward")
        data["opd_targets"][0]["version"] = "v1"
        if rank == world - 1:
            runtime.teacher_hashes["a", "v1"] = "b" * 64
        with pytest.raises(ValueError, match="Inconsistent teacher head hashes"):
            with ep_targets(args, student, data):
                pytest.fail("unexpected forward")
        runtime.client.close()
    finally:
        if handle is not None:
            handle.stop()
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("replay", [False, True])
def test_full_vocab_moe_ep_matches_materialized_logits(tmp_path, world, replay):
    if torch.cuda.device_count() < world:
        pytest.skip(f"Requires {world} CUDA GPUs")
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    mp.spawn(_ep_worker, args=("file://" + str(tmp_path / "ep"), world, replay), nprocs=world, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Four CUDA GPUs required")
def test_hidden_prefetch_tp2_ep2_r3(tmp_path):
    mp.spawn(_ep_worker, args=("file://" + str(tmp_path / "ep"), 4, True, 2), nprocs=4, join=True)


@pytest.mark.parametrize("world,tied", [(2, True), (4, False)])
def test_head_parallel_ep2_r3(tmp_path, world, tied):
    if torch.cuda.device_count() < world:
        pytest.skip(f"Requires {world} CUDA GPUs")
    mp.spawn(
        _ep_worker, args=("file://" + str(tmp_path / "hp"), world, True, 2, 2, tied), nprocs=world, join=True
    )
