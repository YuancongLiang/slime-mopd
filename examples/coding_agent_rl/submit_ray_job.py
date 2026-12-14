"""Submit a Ray job and follow its HTTP logs without a WebSocket connection."""

import argparse
import json
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--attach", help="Follow an existing job without submitting one")
    parser.add_argument("--job-id-file", type=Path)
    parser.add_argument("--poll-interval", type=float, default=5)
    parser.add_argument("entrypoint", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    base = args.address.rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=30) as response:
            return json.load(response)

    job_id = args.attach
    if not job_id:
        entrypoint = args.entrypoint
        if entrypoint[:1] == ["--"]:
            entrypoint = entrypoint[1:]
        if not entrypoint:
            parser.error("provide an entrypoint after -- or use --attach")
        # Read secrets from stdin rather than placing them in process arguments
        # or writing the runtime environment to a persistent JSON file.
        runtime_env = json.load(sys.stdin)
        result = request("/api/jobs/", {"entrypoint": shlex.join(entrypoint), "runtime_env": runtime_env})
        job_id = result["submission_id"]
    if args.job_id_file:
        args.job_id_file.write_text(job_id + "\n")
    print(f"Ray job: {job_id}\nDashboard: {base}", flush=True)
    print(f"Stop: ray job stop --address={base} {job_id}", flush=True)
    offset = 0
    failures = 0

    def emit_logs():
        nonlocal offset
        logs = request(f"/api/jobs/{job_id}/logs")["logs"]
        if len(logs) < offset:
            offset = 0
        print(logs[offset:], end="", flush=True)
        offset = len(logs)

    try:
        while True:
            try:
                emit_logs()
                status = request(f"/api/jobs/{job_id}")
                failures = 0
                if status["status"] in ("SUCCEEDED", "FAILED", "STOPPED"):
                    emit_logs()
                    print(f"\nRay job {job_id}: {status['status']}", flush=True)
                    if status["message"]:
                        print(status["message"], flush=True)
                    return {"SUCCEEDED": 0, "FAILED": 1, "STOPPED": 130}[status["status"]]
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                failures += 1
                print(f"Ray log request failed ({failures}/8): {exc}", file=sys.stderr, flush=True)
                if failures >= 8:
                    print(f"Job {job_id} may still be running; attach again to inspect it.", file=sys.stderr)
                    return 1
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        print(f"\nStopped following logs; job {job_id} continues running.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
