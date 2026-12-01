"""Expose reward-function component breakdowns in Gymnasium step info."""

from __future__ import annotations

from typing import Any

import gymnasium as gym


class RewardComponentInfo(gym.Wrapper):
    """Attach the latest decomposed reward terms to each transition's info."""

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        reward_fn = getattr(self.unwrapped, "reward_fn", None)
        components = getattr(reward_fn, "last_components", None)
        result = dict(info)
        if isinstance(components, dict):
            result["reward_components"] = dict(components)
        return observation, reward, terminated, truncated, result

    def action_masks(self) -> Any:
        """Preserve Jackdaw's mask API through this Gymnasium wrapper."""
        return self.env.action_masks()  # type: ignore[attr-defined]
