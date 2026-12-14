"""Decide whether this launch can reuse its existing local Ray head."""

import argparse
import os
import socket
import sys
from pathlib import Path

import psutil


def _option(command, name):
    for index, value in enumerate(command):
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
        if value == name and index + 1 < len(command):
            return command[index + 1]
    return None


def check_head(args):
    address = f"{args.host}:{args.port}"
    try:
        with socket.create_connection((args.host, args.port), timeout=3):
            pass
    except ConnectionRefusedError:
        return "start"

    # Recognize our own local head before connecting to an occupied port.
    head = None
    for process in psutil.process_iter(["name", "cmdline"]):
        command = process.info["cmdline"] or []
        if process.info["name"] == "gcs_server" and _option(command, "--gcs_server_port") == str(args.port):
            head = process
            break
    if head is None:
        raise RuntimeError(f"{address} is occupied by a service that is not a local Ray head")
    command = head.cmdline()
    session = _option(command, "--session-dir")
    if not session or Path(session).resolve().parent != Path(args.temp_dir).resolve():
        raise RuntimeError(f"{address} belongs to a different Ray cluster (session: {session})")
    visible_gpus = head.environ().get("CUDA_VISIBLE_DEVICES")
    if visible_gpus != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            f"Existing Ray GPU selection {visible_gpus!r} differs from CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}; use the existing selection or a separate cluster"
        )

    import ray
    from ray.job_submission import JobSubmissionClient

    client = JobSubmissionClient(f"http://127.0.0.1:{args.dashboard_port}")
    active = [job.submission_id for job in client.list_jobs() if str(job.status) in {"PENDING", "RUNNING"}]
    if active:
        raise RuntimeError(f"Ray already has active jobs: {', '.join(active)}; do not submit this training twice")
    try:
        context = ray.init(address=address, logging_level="ERROR", log_to_driver=False)
        dashboard = context.address_info.get("webui_url", "")
        if dashboard != f"127.0.0.1:{args.dashboard_port}":
            raise RuntimeError(f"Existing Ray dashboard {dashboard!r} differs from the configured dashboard")
        nodes = [node for node in ray.nodes() if node["Alive"]]
        if len(nodes) != 1 or nodes[0]["NodeManagerAddress"] != args.host:
            raise RuntimeError("Existing Ray cluster does not match the configured single-node topology")
        gpu_count = nodes[0]["Resources"].get("GPU", 0)
        if gpu_count != args.num_gpus:
            raise RuntimeError(f"Existing Ray has {gpu_count} GPUs; this launch requires {args.num_gpus}")
    finally:
        ray.shutdown()
    print(f"Reusing idle Ray head at {address} ({args.num_gpus} GPUs)", file=sys.stderr)
    return "reuse"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--dashboard-port", type=int, required=True)
    parser.add_argument("--temp-dir", required=True)
    parser.add_argument("--num-gpus", type=int, required=True)
    args = parser.parse_args()
    try:
        print(check_head(args))
    except Exception as error:
        parser.exit(1, f"Ray head check failed: {error}\n")


if __name__ == "__main__":
    main()
