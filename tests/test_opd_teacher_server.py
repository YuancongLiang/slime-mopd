"""Launch the actual optimizer-free torchrun server with a tiny local HF checkpoint."""

import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest
import torch

from slime.opd.protocol import ROW_SELECTION, read_tensor_response, request_id

NUM_GPUS = 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("tp", "ep"), [(1, 1), (2, 1), (1, 2), (2, 2), (2, 4)])
def test_megatron_teacher_server_from_hf_checkpoint(tmp_path, tp, ep):
    world = max(tp, ep)
    dp = world // tp
    if torch.cuda.device_count() < world:
        pytest.skip("Not enough CUDA GPUs")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    config_cls, model_cls, options = LlamaConfig, LlamaForCausalLM, {}
    if ep > 1:
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        config_cls, model_cls = Qwen3MoeConfig, Qwen3MoeForCausalLM
        options = dict(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            norm_topk_prob=True,
            head_dim=16,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
    config = config_cls(
        **options,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    torch.manual_seed(15)
    reference = model_cls(config).to(dtype=torch.bfloat16)
    reference.save_pretrained(tmp_path)
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="t0", bos_token="t1", eos_token="t2"
    ).save_pretrained(tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world}",
        "-m",
        "slime.opd.teacher_server",
        "--debug-train-only",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        str(world),
        "--tensor-model-parallel-size",
        str(tp),
        "--num-layers",
        "1",
        "--hidden-size",
        "64",
        "--ffn-hidden-size",
        "128",
        "--num-attention-heads",
        "4",
        "--group-query-attention",
        "--num-query-groups",
        "4",
        "--kv-channels",
        "16",
        "--normalization",
        "RMSNorm",
        "--norm-epsilon",
        "1e-5",
        "--swiglu",
        "--disable-bias-linear",
        "--position-embedding-type",
        "rope",
        "--rotary-base",
        "10000",
        "--vocab-size",
        "128",
        "--untie-embeddings-and-output-weights",
        "--hf-checkpoint",
        str(tmp_path),
        "--load",
        str(tmp_path),
        "--global-batch-size",
        str(dp),
        "--rollout-batch-size",
        str(dp),
        "--micro-batch-size",
        "1",
        "--num-rollout",
        "0",
        "--seq-length",
        "16",
        "--max-position-embeddings",
        "64",
        "--bf16",
        "--opd-server-id",
        "teacher",
        "--opd-server-version",
        "v1",
        "--opd-server-batch-tokens",
        "16",
        "--opd-server-host",
        "127.0.0.1",
        "--opd-server-port",
        str(port),
    ]
    if ep > 1:
        command.extend(
            [
                "--expert-model-parallel-size",
                str(ep),
                "--expert-tensor-parallel-size",
                "1",
                "--num-experts",
                "4",
                "--moe-ffn-hidden-size",
                "64",
                "--moe-router-topk",
                "2",
                "--moe-router-dtype",
                "fp32",
                "--moe-token-dispatcher-type",
                "alltoall",
                "--moe-grouped-gemm",
                "--qk-layernorm",
                "--moe-aux-loss-coeff",
                "0",
                "--opd-server-batch-wait-ms",
                "200",
            ]
        )
        if tp > 1:
            command.append("--sequence-parallel")
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ
            | {
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTHONPATH": os.environ.get("MEGATRON_ROOT", "/root/Megatron-LM")
                + ":"
                + os.environ.get("PYTHONPATH", ""),
            },
        )
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail("Teacher server failed to start:\n" + log_path.read_text()[-16000:])
                try:
                    info = client.get(url + "/info")
                    if info.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            assert info.json()["hidden_size"] == 64
            assert info.json()["expert_parallel_size"] == ep
            assert info.json()["data_parallel_size"] == dp

            assert ROW_SELECTION in info.json()["features"]

            def submit(tokens, n, rows=None):
                key = request_id("teacher", "v1", tokens, n, rows)
                payload = dict(teacher_id="teacher", version="v1", request_id=key, tokens=tokens, response_length=n)
                if rows is not None:
                    payload["rows"] = rows
                assert client.post(url + "/submit", json=payload).status_code == 202
                return key, tokens, n

            def fetch(key, tokens, n):
                deadline = time.monotonic() + 60
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        pytest.fail("Teacher prefill failed:\n" + log_path.read_text()[-16000:])
                    with client.stream("GET", url + "/result/" + key) as result:
                        if result.status_code == 200:
                            n = int(result.headers["X-OPD-Rows"])
                            return read_tensor_response(result, "hidden", (n, 64), 65536)
                        assert result.status_code == 202
                    time.sleep(0.1)

            first = submit([4, 5, 6, 7, 8], 3)
            requests = [first]
            if dp > 1:
                requests.append(submit([12, 3, 6, 11, 2, 1, 9], 2))
            results = [fetch(*job) for job in requests]
            if dp > 1:
                # An incomplete wave must still enter the EP collectives.
                requests.append(submit([6, 10, 2, 3], 1))
                results.append(fetch(*requests[-1]))
                counters = client.get(url + "/loads").json()["counters"]
                assert (counters["active_lanes"], counters["total_lanes"]) == (3, 4)
            # Row selection returns only the requested prediction rows, in order.
            selected = fetch(*submit([4, 5, 6, 7, 8], 3, [[0, 1], [2, 3]]))
            torch.testing.assert_close(selected.float(), results[0][[0, 2]].float(), atol=0.008, rtol=0.03)
            assert client.get(url + "/loads").json()["counters"]["returned_rows"] >= 2
            with client.stream("GET", url + "/head", params={"start": 0, "count": 128}) as result:
                head = read_tensor_response(result, "head", (128, 64), 65536)
            with client.stream("GET", url + "/head", params={"start": 64, "count": 64}) as result:
                torch.testing.assert_close(read_tensor_response(result, "head", (64, 64), 65536), head[64:])
            reference.cuda().eval()
            for (_, tokens, n), hidden in zip(requests, results, strict=True):
                with torch.inference_mode():
                    expected = reference(torch.tensor([tokens], device="cuda")).logits[0, -n - 1 : -1].float()
                    actual = (hidden.cuda() @ head.cuda().t()).float()
                torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.03)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
