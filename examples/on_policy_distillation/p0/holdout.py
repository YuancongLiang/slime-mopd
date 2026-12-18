"""Evaluate a fixed teacher/student trajectory set on the live student after an update."""

import hashlib
import json
import os
import time
from pathlib import Path
from contextlib import contextmanager
import torch
from p0_hooks import log


def slices(records):
    offset = 0
    indices = []
    counts = []
    for r in records:
        tokens, mask = r["tokens"], r["mask"]
        if not (len(tokens) > len(mask) > 0 and all(x in (0, 1) for x in mask) and sum(mask) > 0):
            raise ValueError("Invalid frozen evaluation mask")
        indices.extend(offset + len(tokens) - len(mask) - 1 + j for j, v in enumerate(mask) if v)
        counts.append(sum(mask))
        offset += len(tokens)
    return indices, counts


def statistics(kl, counts):
    if kl.numel() != sum(counts) or min(counts) <= 0:
        raise ValueError("Invalid evaluation sizes")
    values = kl.double()
    sums = torch.stack([t.mean() for t in values.split(counts)]).sum()
    return torch.stack(
        (values.sum(), values.new_tensor(values.numel()), sums, values.new_tensor(len(counts)))
    )


@contextmanager
def natural(model):
    key = "ROUTING_REPLAY_STAGE"
    old = os.environ.get(key)
    training = model.training
    try:
        os.environ[key] = "fallthrough"
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        model.train(training)
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def evaluate(actor, root):
    import torch.distributed as dist
    from megatron.core import mpu
    from slime.backends.megatron_utils.data import DataIterator, get_batch
    from slime.opd.megatron import head_forward, gather_hidden, unwrap, head_weight
    from slime.opd.linear_kl import fused_linear_reverse_kl

    start = time.time_ns()
    p = Path(os.environ["P"])
    frozen = (p / "frozen.jsonl").read_bytes()
    records = [json.loads(x) for x in frozen.splitlines()]
    targets = json.loads((p / "frozen_targets.json").read_text())
    info = next(iter(targets["info"].values()))
    cfg = actor.args.opd_resolved
    model = actor.model[0]
    runtime = unwrap(model)._opd_targets
    tp = mpu.get_tensor_model_parallel_rank()
    dp = mpu.get_data_parallel_rank()
    n = mpu.get_data_parallel_world_size()
    key = (info["teacher_id"], info["version"], info["head_hash"], tp, head_weight(model).shape[0])
    teacher = runtime.heads[key]
    assert len(records) == len(targets["hashes"]) == 128 and len(records) % (n * 4) == 0
    accumulator = teacher.new_zeros(4, dtype=torch.float64)
    with natural(model):
        for first in range(dp * 4, len(records), n * 4):
            chunk = records[first : first + 4]
            index, counts = slices(chunk)
            hiddens = []
            for i, record in enumerate(chunk, first):
                from slime.opd.protocol import request_id, encode_rows

                h = torch.load(
                    Path(os.environ["WORK"]) / "frozen" / f"{i}.pt", weights_only=True, map_location="cpu"
                )
                rid = request_id(
                    info["teacher_id"],
                    info["version"],
                    record["tokens"],
                    len(record["mask"]),
                    encode_rows(bytes(record["mask"])),
                )
                assert targets["hashes"][i] == [rid, hashlib.sha256(h.view(torch.uint8).numpy()).hexdigest()]
                hiddens.append(h)
            targets_gpu = torch.cat(hiddens).to(teacher.device)
            rows = torch.tensor(index, device=teacher.device, dtype=torch.long)
            stream = dict(
                tokens=[torch.tensor(r["tokens"], device=teacher.device, dtype=torch.long) for r in chunk],
                loss_masks=[torch.tensor(r["mask"], device=teacher.device, dtype=torch.int32) for r in chunk],
                total_lengths=[len(r["tokens"]) for r in chunk],
                response_lengths=[len(r["mask"]) for r in chunk],
            )
            batch = get_batch(
                DataIterator(stream, [list(range(len(chunk)))]),
                list(stream) + ["multimodal_train_inputs"],
                actor.args.data_pad_size_multiplier,
            )

            def forward(
                layer, input_, weight=None, *, rows=rows, counts=counts, targets_gpu=targets_gpu, **kwargs
            ):
                hidden = gather_hidden(layer, input_).squeeze(1)
                kl = fused_linear_reverse_kl(
                    hidden.index_select(0, rows),
                    weight if weight is not None else layer.weight,
                    targets_gpu,
                    teacher,
                    vocab_size=info["vocab_size"],
                    tp_group=mpu.get_tensor_model_parallel_group(),
                    chunk_tokens=cfg["chunk_tokens"],
                    backend=cfg["backend"],
                    workspace=runtime.workspace,
                    teacher_temperature=cfg["teacher_temperature"],
                    student_temperature=cfg["student_temperature"],
                )
                if tp == 0:
                    accumulator.add_(statistics(kl, counts))
                return hidden.new_zeros((hidden.shape[0], 1, 1)), None

            with head_forward(model, forward):
                model(
                    input_ids=batch["tokens"],
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=batch["packed_seq_params"],
                    loss_mask=batch["full_loss_masks"],
                )
    dist.all_reduce(accumulator)
    ts, nt, ss, ns = accumulator.tolist()
    assert (
        ns == 128 and nt == sum(sum(r["mask"]) for r in records) and torch.isfinite(accumulator).all().item()
    )
    if dist.get_rank() == 0:
        log(
            root / "heldout.jsonl",
            dict(
                start=start,
                end=time.time_ns(),
                step=actor.args._opd_optimizer_steps,
                kl_token=ts / nt,
                kl_sample=ss / ns,
                tokens=nt,
                samples=ns,
                sha256=hashlib.sha256(frozen).hexdigest(),
            ),
        )
