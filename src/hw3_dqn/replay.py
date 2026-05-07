from collections import deque
import random
from typing import Any

import numpy as np


class ReplayBuffer:
    """Fixed-size experience replay buffer for off-policy DQN training."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if batch_size > len(self._buf):
            raise ValueError("batch_size cannot exceed current buffer length")
        batch: list[tuple[Any, ...]] = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "next_states": np.asarray(next_states, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self._buf)
