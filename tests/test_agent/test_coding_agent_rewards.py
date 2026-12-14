"""Agent GRPO must give each rollout one vote, regardless of segment count."""

import math
from types import SimpleNamespace
import unittest

from examples.coding_agent_rl.rewards import post_process_rewards


def sample(group, rollout, reward, *, index=None):
    return SimpleNamespace(
        group_index=group,
        rollout_id=rollout,
        index=rollout if index is None else index,
        get_reward_value=lambda args: reward,
    )


class AgentRewardTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            rewards_normalization=True,
            advantage_estimator="grpo",
            grpo_std_normalization=True,
            n_samples_per_prompt=2,
        )

    def test_unequal_segments_and_multiple_prompt_groups(self):
        samples = [sample(0, 0, 1)] * 3 + [sample(0, 1, 0), sample(1, 2, 0)] + [sample(1, 3, 1)] * 2
        raw, advantages = post_process_rewards(self.args, samples)
        self.assertEqual(raw, [1, 1, 1, 0, 0, 1, 1])
        expected = 0.5 / (math.sqrt(0.5) + 1e-6)
        for actual, sign in zip(advantages, [1, 1, 1, -1, -1, 1, 1], strict=True):
            self.assertAlmostEqual(actual, sign * expected)

    def test_center_without_std(self):
        self.args.grpo_std_normalization = False
        _, advantages = post_process_rewards(self.args, [sample(0, 0, 1)] * 3 + [sample(0, 1, 0)])
        self.assertEqual(advantages, [0.5, 0.5, 0.5, -0.5])

    def test_disabled_normalization(self):
        self.args.rewards_normalization = False
        self.assertEqual(post_process_rewards(self.args, [sample(0, 0, 1), sample(0, 1, 0)]), ([1, 0], [1, 0]))

    def test_single_rollout_is_finite_zero(self):
        _, advantages = post_process_rewards(self.args, [sample(0, 0, 1)] * 3)
        self.assertEqual(advantages, [0.0] * 3)

    def test_inconsistent_segment_rewards_fail(self):
        with self.assertRaisesRegex(ValueError, "different final rewards"):
            post_process_rewards(self.args, [sample(0, 0, 1), sample(0, 0, 0)])

    def test_missing_group_uses_original_indices(self):
        samples = [sample(None, 0, 1)] * 2 + [sample(None, 1, 0), sample(None, 2, 0), sample(None, 3, 0)]
        _, advantages = post_process_rewards(self.args, samples)
        self.assertGreater(advantages[0], 0)
        self.assertEqual(advantages[0], advantages[1])
        self.assertLess(advantages[2], 0)
        self.assertEqual(advantages[3:], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
