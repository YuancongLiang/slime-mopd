"""Small GRPO smoke test. Reward correct, concise answers after thinking."""

import re


def score(sample):
    # The thinking template opens the reasoning block in the prompt.
    # Never give credit for a number found only in unfinished reasoning.
    _, closed, answer = sample.response.rpartition("</think>")
    correct = re.search(rf"(?<!\d){re.escape(str(sample.label))}(?!\d)", answer)
    return float(bool(closed and correct)) - 0.001 * sample.response_length


async def reward(args, sample, **kwargs):
    if isinstance(sample, list):
        return [score(s) for s in sample]
    return score(sample)
