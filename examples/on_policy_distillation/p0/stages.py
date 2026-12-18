"""Process trace joins. Wall clocks are on one node. Never sum simultaneous TP peer operations."""

import collections
import csv
import json
import math
import statistics


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def duration(x):
    return (x["end"] - x["start"]) / 1e9


def overlap(a, b):
    return max(0, min(a["end"], b["end"]) - max(a["start"], b["start"])) / 1e9


def union(intervals):
    end = 0
    total = 0
    for x in sorted(intervals, key=lambda x: x["start"]):
        total += max(0, x["end"] - max(end, x["start"]))
        end = max(end, x["end"])
    return total / 1e9


def dump(path, records):
    if not records:
        return
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        w.writeheader()
        w.writerows(records)


def fit(points):
    if len(points) < 3 or len(set(x for x, y in points)) < 3:
        raise ValueError("Need three token scales")
    xbar, ybar = map(statistics.mean, zip(*points, strict=True))
    slope = sum((x - xbar) * (y - ybar) for x, y in points) / sum((x - xbar) ** 2 for x, y in points)
    base = ybar - slope * xbar
    rss = sum((y - base - x * slope) ** 2 for x, y in points)
    tss = sum((y - ybar) ** 2 for _, y in points)
    return dict(
        fixed_s=base,
        s_per_1k=slope * 1000,
        r2=1 - rss / tss if tss else 1,
        predicted_s=base + 128 * 16384 * slope,
    )


def get_lag(versions, published):
    lag = collections.Counter()
    for v in versions:
        if not v or len({int(x) for x in v}) != 1:
            raise ValueError("Missing or mixed rollout policy")
        lag[published - int(v[0])] += 1
    if set(lag) - {0, 1}:
        raise ValueError("Invalid lag")
    return lag


def scale_records(path):
    metrics = lines(path / "opd_metrics.jsonl")
    train = [lines(f) for f in sorted(path.glob("learner-*.jsonl"))]
    rollout = lines(path / "rollout.jsonl")
    pub = lines(path / "publish.jsonl")
    grads = lines(path / "grad.jsonl")
    held = {r["step"]: r for r in lines(path / "heldout.jsonl")}
    rows = []
    for index, x in enumerate(metrics):
        step = x["opd/batch_id"]
        op = {k.removeprefix("perf/opd_"): v for k, v in x.items() if k.startswith("perf/opd_")}
        assert all(t[index]["batch"] == step for t in train) and train
        window = dict(start=min(t[index]["start"] for t in train), end=max(t[index]["end"] for t in train))
        row = dict(
            tag=path.name,
            step=step,
            samples=x["opd/samples"],
            hash=x["opd/workload_hash"],
            supervised=x["opd/effective_tokens"],
            response=x["opd/response_tokens"],
            grad_norm=grads[index]["norm"],
            actor_s=duration(window),
            heldout_s=duration(held[step]) if step in held else 0,
            fb_s=op["learner_compute_s"] - op["optimizer_s"],
        )
        for k in (
            "step_wall_s",
            "train_wall_s",
            "optimizer_s",
            "learner_s",
            "learner_compute_s",
            "update_weights_s",
            "rollout_wait_s",
            "prefetch_join_s",
            "checkpoint_s",
            "target_wait_s",
            "head_loss_s",
            "peak_allocated_gib",
            "peak_reserved_gib",
            "full_vocab_kl_token_mean",
            "full_vocab_kl_sample_mean",
            "hidden_download_bytes",
            "hidden_returned_rows",
            "teacher_input_tokens",
            "teacher_response_tokens",
            "updates",
            "skipped_updates",
            "policy_lag_steps_mean",
            "policy_lag_steps_max",
            "hidden_resubmits",
            "teacher_capacity_rejections",
        ):
            row[k] = op.get(k)
        if not x.get("opd/replay"):
            gen = rollout[index]
            assert gen["batch"] == step and len(gen["versions"]) == row["samples"]
            lag = get_lag(gen["versions"], pub[index]["version"])
            assert lag[1] / row["samples"] == row["policy_lag_steps_mean"]
            row.update(
                lag0=lag[0],
                lag1=lag[1],
                rollout_s=duration(gen),
                overlap_s=overlap(rollout[index + 1], window) if index + 1 < len(rollout) else 0,
                total_tokens=sum(gen["total"]),
                unique_ids=len(set(gen["request"])),
            )
        row["net_s"] = row["step_wall_s"] - row["checkpoint_s"] - row["heldout_s"]
        row["steady"] = int(
            step > 1
            and step not in held
            and not (x["opd/conditions"]["prefetch_rollouts"] and index == len(metrics) - 1)
        )
        rows.append(row)
    return rows


def publication_rows(path, server):
    control = lines(path / "control.jsonl")
    pubs = lines(path / "publish.jsonl")
    output = []
    # For TP2 the same bytes arrive at both peers. Count the unique payload once.
    for i, p in enumerate(pubs[1:], 1):
        owned = [r for r in server if p["start"] <= r["start"] <= r["end"] <= p["end"]]
        peers = collections.Counter()
        for r in owned:
            peers[r["tp"]] += r["size"]
        assert len(peers) == 2 and all(n == p["bytes"] for n in peers.values()), (peers, p["bytes"])
        phases = {
            stage: union(
                x for x in control if x["stage"] == stage and p["start"] <= x["start"] <= x["end"] <= p["end"]
            )
            for stage in ("flush_cache", "pause_generation", "continue_generation")
        }
        loads = union(x for x in owned if x["stage"] == "load_weights_from_distributed")
        receives = union(x for x in owned if x["stage"] == "receive_weights_from_distributed")
        gather = p["all_gather_param"] + p["_ep_gather_and_convert"] - p.get("ep_convert_s", 0)
        out = dict(
            tag=path.name,
            step=i,
            version=p["version"],
            bytes=p["bytes"],
            buckets=p["buckets"],
            updater_s=duration(p),
            gather_s=gather,
            convert_s=p["convert_to_hf"],
            send_s=p["send_s"],
            nccl_s=p.get("nccl_s"),
            receive_s=receives,
            load_s=loads,
            **phases,
        )
        out["residual_s"] = (
            duration(p) - gather - p["convert_to_hf"] - p["send_s"] - loads - sum(phases.values())
        )
        for k in ("updater", "gather", "convert", "send", "nccl", "receive", "load"):
            if out[k + "_s"]:
                out[k + "_GBps"] = p["bytes"] / 1e9 / out[k + "_s"]
        output.append(out)
    return output


def comparison(curves):
    result = []
    for step in sorted(curves["A"]):
        for field in ("kl_token", "kl_sample"):
            v = {tag: float(points[step][field]) for tag, points in curves.items()}
            if not all(math.isfinite(x) for x in v.values()) or v["A"] <= 0:
                raise ValueError("Invalid KL")
            d = {k: abs(x / v["A"] - 1) for k, x in v.items()}
            limit = max(0.03, d["Aprime"])
            result.append(
                dict(
                    step=step,
                    field=field,
                    **v,
                    noise=d["Aprime"],
                    limit=limit,
                    B_diff=d["B"],
                    C_diff=d["C"],
                    B_pass=d["B"] <= limit + 1e-12,
                    C_pass=d["C"] <= limit + 1e-12,
                )
            )
    return result
