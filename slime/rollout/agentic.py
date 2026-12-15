"""Prepare BFCL memory before sampling candidates with the published policy."""

import json

from slime.utils.types import Sample


def _needs_memory(sample):
    if not isinstance(sample, Sample) or sample.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED):
        return False
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    task = metadata.get("rollout_task")
    if not isinstance(task, dict) or not isinstance(task.get("row"), dict):
        return False
    row = task["row"]
    if row.get("rollout_mode", metadata.get("rollout_mode")) != "interactive":
        return False
    if (task.get("adapter") or row.get("rollout_adapter")) != "bfcl_v4_agentic":
        return False
    spec = row["verifier"]
    if isinstance(spec, str):
        spec = json.loads(spec)
    return spec["params"]["category"].startswith("memory_")


async def prepare_memory(args, samples, sampling_params, *, evaluation=False):
    """Prepare once per input batch, before per-candidate seeds are added."""
    memory = [sample for sample in samples if _needs_memory(sample)]
    if not memory:
        return
    from rollout_environment.agentic_slime import prepare_agentic_samples

    version = getattr(args, "rollout_environment_run_version", None)
    if not version:
        raise ValueError("BFCL memory requires a published rollout_environment_run_version")
    await prepare_agentic_samples(args, memory, sampling_params, evaluation=evaluation)
    if args.rollout_environment_run_version != version:
        raise RuntimeError("Candidate weights changed during BFCL memory preparation")
    for sample in memory:
        metadata = sample.metadata
        if metadata.get("agentic_bootstrap_error"):
            raise RuntimeError(f"BFCL memory preparation failed: {metadata['agentic_bootstrap_error']}")
        if metadata.get("agentic_model_identity", {}).get("run_version") != str(version):
            raise ValueError("BFCL memory was prepared for a different weight version")
