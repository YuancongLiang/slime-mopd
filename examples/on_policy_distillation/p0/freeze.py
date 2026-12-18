from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import os
import json
import hashlib
import requests
import torch
from transformers import AutoTokenizer
from slime.opd.config import load_config
from slime.opd.megatron import Targets
from slime.opd.protocol import request_id, encode_rows
from turns import bridge

P = Path(os.environ["P"])
work = Path(os.environ["WORK"]) / "frozen"
work.mkdir(exist_ok=True)
args = SimpleNamespace(hf_checkpoint=os.environ["STUDENT"], opd_resolved=load_config(P / "run/base.yaml"))
tok = AutoTokenizer.from_pretrained(args.hf_checkpoint)
server = os.environ["SERVER"]


def generate(ids):
    response = requests.post(
        server + "/generate",
        json={
            "input_ids": ids,
            "sampling_params": dict(max_new_tokens=256, temperature=1.0, top_p=1, top_k=-1),
            "return_logprob": True,
        },
        timeout=900,
    )
    response.raise_for_status()
    return [p[1] for p in response.json()["meta_info"]["output_token_logprobs"]]


def freeze(task):
    prompt = tok.apply_chat_template(
        task["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    a = generate(ids)
    _, mid = bridge(tok, a[-1])
    b = generate(ids + a + mid)
    mask = [1] * len(a) + [0] * len(mid) + [1] * len(b)
    return dict(digest=task["metadata"]["digest"], tokens=ids + a + mid + b, mask=mask)


path = P / "frozen.jsonl"
if not path.exists():
    with ThreadPoolExecutor(64) as pool:
        records = list(pool.map(freeze, map(json.loads, (P / "heldout.jsonl").read_text().splitlines())))
    assert len(set(r["digest"] for r in records)) == len(records) == 128
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
print("trajectories", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
runtime = Targets(args)


def download(item):
    i, r = item
    tokens = r["tokens"]
    size = len(r["mask"])
    rows = encode_rows(bytes(r["mask"]))
    name = "qwen35_9b"
    spec = args.opd_resolved["teachers"][name]
    key = request_id(name, spec["version"], tokens, size, rows)
    target = dict(
        teacher_id=name, version=spec["version"], endpoint=spec["endpoints"][0], rows=rows, request_id=key
    )
    h = runtime.hidden(target, tokens, size, mask=bytes(r["mask"]))
    assert h.shape[0] == sum(r["mask"])
    torch.save(h, work / f"{i}.pt")
    return [key, hashlib.sha256(h.view(torch.uint8).numpy()).hexdigest()]


with ThreadPoolExecutor(16) as pool:
    hashes = list(pool.map(download, enumerate(map(json.loads, path.read_text().splitlines()))))
(P / "frozen_targets.json").write_text(json.dumps(dict(hashes=hashes, info=runtime.infos)))
print("ready", len(hashes), flush=True)
