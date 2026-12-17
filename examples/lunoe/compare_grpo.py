"""Check the two three-step smoke-test logs and summarize rollout/learner differences."""

import argparse
import ast
import math
import re
import statistics
from pathlib import Path


def summarize(path, model):
    log = path.read_text(errors="replace")
    steps = []
    for match in re.finditer(r" - step \d+: (\{.*?'train/train_rollout_logprob_abs_diff'.*?\})", log):
        metrics = ast.literal_eval(match[1])
        if not all(math.isfinite(v) for v in metrics.values() if isinstance(v, (float, int))):
            raise ValueError(f"Non-finite metric in {path}")
        if metrics["train/grad_norm"] <= 0:
            raise ValueError(f"Zero gradient in {path}")
        steps.append(metrics)
    if len(steps) != 3 or len({step["train/step"] for step in steps}) != 3:
        raise ValueError(f"Expected three distinct train steps in {path}, got {len(steps)}")
    if model == "LUNOE":
        if "Final actor weight equality check passed" not in log or log.count("[check_tensors] equal tensors") < 2:
            raise ValueError("Missing initial or post-training weight check")
    gaps = [m["train/train_rollout_logprob_abs_diff"] for m in steps]
    norms = [m["train/grad_norm"] for m in steps]
    mean = statistics.mean(gaps)
    print(f"{model} gaps={gaps} mean={mean:.6f} grad_norm={norms}")
    return mean


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lunoe", type=Path)
    parser.add_argument("qwen", type=Path)
    args = parser.parse_args()
    candidate = summarize(args.lunoe, "LUNOE")
    baseline = summarize(args.qwen, "Qwen3.5-2B")
    print(f"Mean logprob gap ratio LUNOE/Qwen3.5-2B={candidate / baseline:.3f}")
