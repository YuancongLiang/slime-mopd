"""Normalize final SWE rewards once per agent rollout, then broadcast to segments."""

import math


def post_process_rewards(args, samples):
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if not args.rewards_normalization or args.advantage_estimator not in {
        "grpo",
        "gspo",
        "cispo",
        "reinforce_plus_plus_baseline",
    }:
        return raw_rewards, raw_rewards

    groups = {}
    sample_keys = []
    for sample, reward in zip(samples, raw_rewards, strict=True):
        rollout_id = sample.rollout_id if sample.rollout_id is not None else sample.index
        if rollout_id is None:
            raise ValueError("Agent reward normalization requires a rollout_id or sample index")
        group_id = sample.group_index
        if group_id is None:
            index = sample.index if sample.index is not None else rollout_id
            group_id = index // args.n_samples_per_prompt
        key = (group_id, rollout_id)
        sample_keys.append(key)
        rollouts = groups.setdefault(group_id, {})
        if rollout_id in rollouts and not math.isclose(rollouts[rollout_id], reward, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Segments of agent rollout {rollout_id!r} have different final rewards")
        rollouts[rollout_id] = reward

    normalized = {}
    use_std = args.advantage_estimator in {"grpo", "gspo", "cispo"} and args.grpo_std_normalization
    for group_id, rollouts in groups.items():
        values = list(rollouts.values())
        mean = math.fsum(values) / len(values)
        # Match Slime's torch.std convention (sample standard deviation).
        std = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else 0.0
        scale = std + 1e-6 if use_std else 1.0
        for rollout_id, reward in rollouts.items():
            normalized[group_id, rollout_id] = (reward - mean) / scale

    return raw_rewards, [normalized[key] for key in sample_keys]
