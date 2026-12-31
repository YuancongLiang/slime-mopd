"""Atomic, driver-side update records. One file per rollout, including skipped attempts."""

import json
import math
from pathlib import Path

from slime.data.publication import write_atomic


def rollout_statistics(data, partitions, batches, counts):
    """Use the global schedule before DP slicing, including all segments exactly once."""
    stats = []
    start = 0
    for count in counts:
        indices = [
            part[i]
            for part, rank in zip(partitions, batches, strict=True)
            for mb in rank[start : start + count]
            for i in mb
        ]
        start += count
        histories = data.get("weight_versions")
        versions = [histories[i] if histories else None for i in indices]
        stats.append(
            dict(
                segments=len(indices),
                total_tokens=sum(data["total_lengths"][i] for i in indices),
                response_tokens=sum(data["response_lengths"][i] for i in indices),
                policy_versions=sorted({str(v) for seq in versions for v in (seq or []) if v is not None}),
                unknown_versions=sum(not seq or any(v is None for v in seq) for seq in versions),
            )
        )
    return stats


class UpdateJournal:
    def __init__(self, args):
        self.args = args
        self.path = getattr(args, "update_metrics_dir", None)
        self.samples = None
        self.successes = 0
        if not self.path:
            return
        self.path = Path(self.path)
        if args.start_rollout_id:
            step = args.start_rollout_id - 1
            saved = Path(args.load) / "rollout" / f"updates_{step}.json"
            state = json.loads(saved.read_text())
            if state["rollout"] != step or min(state["samples"], state["updates"]) < 0:
                raise ValueError("Invalid optimizer journal cursor")
            self.samples, self.successes = state["samples"], state["updates"]

    def record(self, rollout, results, **timings):
        if not self.path:
            return
        records = [r["_update_records"] for r in results if isinstance(r, dict) and r.get("_update_records")]
        if len(records) != 1:
            raise ValueError("Expected one optimizer journal from the logging rank")
        events = []
        for index, item in enumerate(records[0]):
            event = dict(item)
            if self.samples is None:
                self.samples = event["before"]
            increment = event["batch_size"] if event["applied"] else 0
            if self.samples != event["before"] or self.samples + increment != event["after"]:
                raise ValueError("Optimizer sample clock disagrees with scheduled trajectory count")
            self.samples += increment
            self.successes += int(event["applied"])
            event.update(index=index, update=self.successes if event["applied"] else None)
            event["train"] = {k: v if math.isfinite(v) else None for k, v in event["train"].items()}
            events.append(event)
        summary = next(r.get("_summary", {}) for r in results if isinstance(r, dict) and r.get("_update_records"))
        summary = {k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        row = dict(rollout=rollout, events=events, perf=timings, summary=summary)
        target = self.path / f"rollout_{rollout:07d}.json"
        if target.exists():
            previous = json.loads(target.read_text())

            def identity(record):
                return [{k: v for k, v in e.items() if k != "elapsed_s"} for e in record["events"]]

            if identity(previous) != identity(row):
                raise ValueError(f"Conflicting optimizer replay at rollout {rollout}. Use a new journal directory.")
            return
        # The local journal is authoritative. A replay may not emit the same
        # update twice, even if a remote tracker failed after accepting it.
        write_atomic(target, row)
        if getattr(self.args, "use_wandb", False) or getattr(self.args, "use_tensorboard", False):
            from slime.observability.logging_utils import log

            applied = [e for e in events if e["applied"]]
            for e in applied:
                step = e["update"]
                metrics = dict(e["train"])
                if e is applied[-1]:
                    metrics.update(summary)
                    metrics.update({f"perf/{key}": value for key, value in timings.items()})
                    metrics["train/skipped_updates"] = len(events) - len(applied)
                metrics.update(
                    {
                        "train/step": step,
                        "rollout/step": step,
                        "train/optimizer_samples": e["after"],
                        "train/rollout_id": rollout,
                        "perf/optimizer_step_wall_s": e["elapsed_s"],
                    }
                )
                metrics.update({f"train/lr-pg_{i}": value for i, value in enumerate(e["applied_lr"])})
                log(self.args, metrics, step_key="train/step")

    def checkpoint(self, args, rollout):
        if self.path:
            write_atomic(
                Path(args.save) / "rollout" / f"updates_{rollout}.json",
                dict(rollout=rollout, samples=self.samples, updates=self.successes),
            )
