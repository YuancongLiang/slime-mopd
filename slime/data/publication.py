"""Optional local-save -> verified, immutable snapshot publication."""

import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def validate_attempt(args):
    end = getattr(args, "attempt_end_step", None)
    destination = getattr(args, "checkpoint_publish_dir", None)
    if end is not None or destination:
        if not args.save or args.debug_rollout_only or getattr(args, "use_critic", False):
            raise ValueError("Controlled stop and publication need --save and actor-only training")
        if getattr(args, "no_save_rng", False) or (
            getattr(args, "no_save_optim", False) and not getattr(args, "use_stateless_adam", False)
        ):
            raise ValueError("Controlled stop and publication need resumable optimizer/RNG state")
    if end is not None and (end <= 0 or args.num_rollout is not None and end > args.num_rollout):
        raise ValueError("--attempt-end-step must be within the rollout horizon")
    if end is not None and args.save_interval is None:
        args.save_interval = end
    interval = getattr(args, "checkpoint_publish_interval", None)
    if interval is not None and (
        interval < 1 or not destination or not args.save_interval or interval % args.save_interval
    ):
        raise ValueError("Publication interval must be a positive multiple of --save-interval with a destination")
    if destination:
        src, dest = Path(args.save).resolve(), Path(destination).resolve()
        if (
            src.is_relative_to(dest)
            or dest.is_relative_to(src)
            or args.actor_num_nodes != 1
            or args.rollout_data_transport != "object-store"
            or not args.save_interval
        ):
            raise ValueError("Publication needs separate roots, one learner node, object-store and --save-interval")
    if getattr(args, "allow_short_rollout_step", False) and (
        not args.use_dynamic_batch_size or args.allow_rollout_tail_drop or getattr(args, "rampup_batch_size", None)
    ):
        raise ValueError("Short rollout steps require dynamic batches without tail dropping or rampup")
    if getattr(args, "update_metrics_dir", None) and (
        getattr(args, "use_critic", False)
        or getattr(args, "debug_rollout_only", False)
        or getattr(args, "pipeline_model_parallel_size", 1) != 1
    ):
        raise ValueError("Update journal requires actor training with PP=1")


def attempt_end(args):
    stop = getattr(args, "attempt_end_step", None)
    if stop is None:
        return args.num_rollout
    if not args.start_rollout_id < stop <= args.num_rollout:
        raise ValueError("Attempt must end after the restored cursor and within the training horizon")
    return stop


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(root, step, *, bound, opd, journal):
    from slime.data.checkpoint import _sync_checkpoint_files

    tracker = root / "latest_checkpointed_iteration.txt"
    if int(tracker.read_text()) != step:
        raise ValueError("Local checkpoint tracker has not reached the save boundary")
    model = _sync_checkpoint_files(root, step)
    paths = [root / name for name in model]
    if bound:
        marker = root / "rollout" / f"sync_policy_{step}.json"
        state = json.loads(marker.read_text())
        if state["rollout_id"] != step or not state["resumable"] or state["files"] != model:
            raise ValueError("Local synchronous manifest does not match model shards")
        paths.append(marker)
    if opd:
        paths.append(root / "rollout" / f"opd_state_{step}.json")
    if journal:
        paths.append(root / "rollout" / f"updates_{step}.json")
    paths.append(tracker)
    inventory = {}
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe checkpoint component {path}")
        stat = path.stat()
        inventory[str(path.relative_to(root))] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return inventory


def _validate_distcp(directory):
    if not list(directory.glob("*.distcp")) and not (directory / ".metadata").exists():
        return
    if not (directory / ".metadata").is_file():
        raise ValueError("Missing distributed checkpoint metadata")
    from torch.distributed.checkpoint import FileSystemReader

    # Read the trusted local DCP index once per publication, not just a
    # directory listing that could already be missing a rank's shard.
    extents = {}
    for part in FileSystemReader(directory).read_metadata().storage_data.values():
        path = directory / part.relative_path
        if not path.resolve().is_relative_to(directory) or part.offset < 0 or part.length < 0:
            raise ValueError("Unsafe shard extent in checkpoint index")
        extents[path] = max(extents.get(path, 0), part.offset + part.length)
    for path, required in extents.items():
        if not path.is_file() or path.stat().st_size < required:
            raise ValueError(f"Missing or truncated checkpoint shard {path}")


def verify_snapshot(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    step = manifest["step"]
    inventory = _files(root, step, **manifest["options"])
    if inventory.keys() != manifest["sha256"].keys():
        raise ValueError("Checkpoint file list changed")
    for name in inventory:
        if _digest(root / name) != manifest["sha256"][name]:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
    return step


def _publish(root, destination, step, options):
    before = _files(root, step, **options)
    _validate_distcp(root / f"iter_{step:07d}")
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / f"step_{step:07d}"
    if final.exists():
        raise FileExistsError(f"Refusing to replace checkpoint {final}")
    stage = Path(tempfile.mkdtemp(prefix=f".stage-{step}-", dir=destination))
    try:

        def copy(name):
            source, target = root / name, stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with source.open("rb") as src, target.open("xb") as dst:
                while block := src.read(8 * 1024 * 1024):
                    digest.update(block)
                    dst.write(block)
                dst.flush()
                os.fsync(dst.fileno())
            if target.stat().st_size != before[name][0] or _digest(target) != digest.hexdigest():
                raise OSError(f"Checkpoint verification failed for {name}")
            return name, digest.hexdigest()

        with ThreadPoolExecutor(max_workers=4) as pool:
            checksums = dict(pool.map(copy, before))
        if _files(root, step, **options) != before:
            raise OSError("Local checkpoint changed while publishing")
        write_atomic(stage / "manifest.json", dict(step=step, options=options, sha256=checksums))
        stage.rename(final)
        write_atomic(destination / "latest.json", dict(step=step, path=final.name))
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class Publisher:
    """One in-flight save. The driver joins before local rotation and on every exit."""

    def __init__(self, args):
        self.args = args
        self.pool = self.pending = None
        if getattr(args, "checkpoint_publish_dir", None):
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-publisher")

    def wait(self):
        if self.pending is not None:
            task, self.pending = self.pending, None
            task.result()

    def submit(self, step):
        if self.pool is not None:
            self.wait()
            args = self.args
            interval = getattr(args, "checkpoint_publish_interval", None)
            if interval and (step + 1) % interval and step + 1 != attempt_end(args):
                return
            options = dict(
                bound=bool(getattr(args, "sync_policy_binding", False)),
                journal=bool(getattr(args, "update_metrics_dir", None)),
                opd=getattr(args, "opd_objective", None) == "full_vocab_reverse_kl",
            )
            self.pending = self.pool.submit(
                _publish, Path(args.save).resolve(), Path(args.checkpoint_publish_dir).resolve(), step, options
            )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.wait()
        finally:
            if self.pool:
                self.pool.shutdown()
