"""Gymnasium-compatible grid-world environment for HW3 DQN experiments.

If the instructor's custom environment is later added, keep `make_env` as the
single integration point and swap `GridEnv` internals here.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridEnv(gym.Env):
    """A compact grid-world matching the static/player/random modes in HW3."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        mode: str = "static",
        size: int = 5,
        max_steps: int | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        if mode not in {"static", "player", "random"}:
            raise ValueError("mode must be one of: static, player, random")
        if size < 3:
            raise ValueError("size must be at least 3")

        self.mode = mode
        self.size = size
        self.max_steps = max_steps or size * size * 2
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self.agent_pos = np.zeros(2, dtype=np.int64)
        self.goal_pos = np.array([size - 1, size - 1], dtype=np.int64)

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(8,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(4)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0

        if self.mode == "static":
            self.agent_pos = np.array([0, 0], dtype=np.int64)
            self.goal_pos = np.array([self.size - 1, self.size - 1], dtype=np.int64)
        elif self.mode == "player":
            self.goal_pos = np.array([self.size - 1, self.size - 1], dtype=np.int64)
            self.agent_pos = self._sample_empty(excluding=[self.goal_pos])
        else:
            self.goal_pos = self._sample_cell()
            self.agent_pos = self._sample_empty(excluding=[self.goal_pos])

        return self._obs(), {}

    def step(self, action: int):
        self._step_count += 1
        old_distance = self._manhattan_distance()
        delta = {
            0: np.array([-1, 0]),  # up
            1: np.array([0, 1]),   # right
            2: np.array([1, 0]),   # down
            3: np.array([0, -1]),  # left
        }[int(action)]
        self.agent_pos = np.clip(self.agent_pos + delta, 0, self.size - 1)

        new_distance = self._manhattan_distance()
        terminated = bool(np.array_equal(self.agent_pos, self.goal_pos))
        truncated = self._step_count >= self.max_steps

        reward = -0.01
        if new_distance < old_distance:
            reward += 0.02
        elif new_distance > old_distance:
            reward -= 0.02
        if terminated:
            reward = 1.0

        info = {"distance": new_distance, "steps": self._step_count}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        grid = np.full((self.size, self.size), ".", dtype=object)
        grid[tuple(self.goal_pos)] = "G"
        grid[tuple(self.agent_pos)] = "A"
        return "\n".join(" ".join(row) for row in grid)

    def _obs(self) -> np.ndarray:
        scale = max(self.size - 1, 1)
        agent = self.agent_pos.astype(np.float32) / scale
        goal = self.goal_pos.astype(np.float32) / scale
        delta = goal - agent
        mode_bits = np.array(
            [self.mode == "player", self.mode == "random"],
            dtype=np.float32,
        )
        return np.concatenate([agent, goal, delta, mode_bits]).astype(np.float32)

    def _sample_cell(self) -> np.ndarray:
        return self._rng.integers(0, self.size, size=2, dtype=np.int64)

    def _sample_empty(self, excluding: list[np.ndarray]) -> np.ndarray:
        while True:
            pos = self._sample_cell()
            if not any(np.array_equal(pos, other) for other in excluding):
                return pos

    def _manhattan_distance(self) -> int:
        return int(np.abs(self.agent_pos - self.goal_pos).sum())


def make_env(mode: str = "static", **kwargs) -> GridEnv:
    return GridEnv(mode=mode, **kwargs)
