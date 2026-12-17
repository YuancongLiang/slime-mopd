"""Validate bitwise conversion, packed Megatron logits or a live SGLang server."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch


def check_weights(source, returned):
    from slime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader

    a, b = SafetensorReader(source), SafetensorReader(returned)
    assert set(a.weight_map) == set(b.weight_map), set(a.weight_map) ^ set(b.weight_map)
    assert len(a.weight_map) == 338
    for name in a.weight_map:
        x, y = a.get_tensor(name), b.get_tensor(name)
        assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.view(torch.uint8), y.view(torch.uint8)), name
    print("338/338 tensors bitwise identical")


def report(refs, predictions):
    assert len(predictions) == len(refs) == 6
    passed = True
    for ref, (lp, top) in zip(refs, predictions, strict=True):
        n = len(ref["ids"])
        assert len(lp) == len(top) == n - 1
        delta = (torch.tensor(lp) - torch.tensor(ref["logprobs"])).abs().mean().item()
        match = (torch.tensor(top) == torch.tensor(ref["top1"])).float().mean().item()
        print(f"tokens={n} mean_abs_diff={delta:.6f} top1={match:.6f}", flush=True)
        passed &= delta < 0.05 and match >= 0.97
    assert passed, "Reference thresholds failed"


def check_server(url, refs, hf):
    import requests
    from transformers import AutoTokenizer

    def generate(**kwargs):
        res = requests.post(url + "/generate", json=kwargs, timeout=600)
        res.raise_for_status()
        return res.json()

    predictions = []
    for ref in refs:
        meta = generate(
            input_ids=ref["ids"],
            sampling_params=dict(temperature=0, max_new_tokens=1),
            return_logprob=True,
            logprob_start_len=0,
            top_logprobs_num=1,
        )["meta_info"]
        scores = meta["input_token_logprobs"][1:]
        # SGLang 0.5.21 masks the last vocab ID to 0 only in response metadata.
        # Keep and compare its full logprob and top-1, like every other position.
        for row, token in zip(scores, ref["ids"][1:], strict=True):
            assert row[1] == token or (token == 248058 and row[1] == 0)
        predictions.append(([row[0] for row in scores], [row[0][1] for row in meta["input_top_logprobs"][1:]]))
    report(refs, predictions)
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    for text in ("中国的首都是哪里？用一句话回答。", "What is the capital of France? Answer in one sentence."):
        prompt = tok.apply_chat_template(
            [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        assert prompt.endswith("<think>\n")
        answer = generate(
            input_ids=tok.encode(prompt, add_special_tokens=False),
            sampling_params=dict(temperature=0, max_new_tokens=512),
        )
        print(text, answer["text"], flush=True)
        assert answer["text"].strip()


@torch.no_grad()
def check_megatron(refs):
    import torch.distributed as dist
    from megatron.core.enums import ModelType
    from megatron.training.arguments import parse_args, validate_args
    from megatron.training.training import get_model

    from slime.backends.megatron_utils.arguments import set_default_megatron_args
    from slime.backends.megatron_utils.data import PackedSeqParamsWithCPUOffsets
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights
    from slime.backends.megatron_utils.initialize import init
    from slime.backends.megatron_utils.model_provider import get_model_provider_func

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from convert_hf_to_torch_dist import add_convertion_args

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    cp, rank = dist.get_world_size(), dist.get_rank()
    args = set_default_megatron_args(parse_args(add_convertion_args))
    args.micro_batch_size = args.global_batch_size = 1
    args.context_parallel_size = cp
    validate_args(args)
    init(args)
    model = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder, wrap_with_ddp=False)
    load_hf_weights(args, model, args.hf_checkpoint)
    model[0].eval()
    offsets, indices, tokens, lengths = [0], [], [], []
    for ref in refs:
        ids = ref["ids"]
        length = (len(ids) + 2 * cp - 1) // (2 * cp) * (2 * cp)
        padded = ids + [0] * (length - len(ids))
        width = length // (2 * cp)
        for i in (rank, 2 * cp - rank - 1):
            tokens.extend(padded[i * width : (i + 1) * width])
            indices.extend(range(offsets[-1] + i * width, offsets[-1] + (i + 1) * width))
        lengths.append(length)
        offsets.append(offsets[-1] + length)
    cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    packed = PackedSeqParamsWithCPUOffsets(
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_cpu=tuple(offsets),
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
        qkv_format="thd",
    )
    logits = model[0](torch.tensor([tokens], device="cuda"), None, None, packed_seq_params=packed)[0]
    labels = torch.zeros(offsets[-1], dtype=torch.long, device="cuda")
    for start, ref in zip(offsets[:-1], refs, strict=True):
        labels[start : start + len(ref["ids"]) - 1] = torch.tensor(ref["ids"][1:], device="cuda")
    lp = torch.zeros_like(labels, dtype=torch.float32)
    top = torch.zeros_like(labels)
    for i in range(0, len(tokens), 256):
        idx = indices[i : i + 256]
        chunk = logits[i : i + 256].float()
        assert torch.isfinite(chunk).all()
        lp[idx] = chunk.log_softmax(-1).gather(1, labels[idx, None]).squeeze(1)
        top[idx] = chunk.argmax(-1)
    dist.all_reduce(lp)
    dist.all_reduce(top)
    if rank == 0:
        print(f"packed CP={cp} logits={tuple(logits.shape)}")
        report(
            refs,
            [
                (lp[s : s + len(r["ids"]) - 1].tolist(), top[s : s + len(r["ids"]) - 1].tolist())
                for s, r in zip(offsets[:-1], refs, strict=True)
            ],
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=["weights", "server", "megatron"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--hf")
    parser.add_argument("--returned")
    parser.add_argument("--url", default="http://127.0.0.1:32019")
    opts, extra = parser.parse_known_args()
    sys.argv[1:] = extra
    if opts.mode == "weights":
        check_weights(opts.hf, opts.returned)
    elif opts.mode == "server":
        check_server(opts.url, json.loads(opts.reference.read_text()), opts.hf)
    else:
        check_megatron(json.loads(opts.reference.read_text()))
