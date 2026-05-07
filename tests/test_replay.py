import numpy as np
import pytest

from hw3_dqn.replay import ReplayBuffer


def test_push_and_sample():
    buf = ReplayBuffer(capacity=100)
    for _ in range(10):
        buf.push(
            state=np.zeros(4),
            action=0,
            reward=1.0,
            next_state=np.ones(4),
            done=False,
        )

    assert len(buf) == 10
    batch = buf.sample(5)
    assert batch["states"].shape == (5, 4)
    assert batch["actions"].shape == (5,)
    assert batch["rewards"].shape == (5,)
    assert batch["next_states"].shape == (5, 4)
    assert batch["dones"].shape == (5,)


def test_capacity_overflow():
    buf = ReplayBuffer(capacity=5)
    for i in range(10):
        buf.push(np.array([float(i)]), 0, 0.0, np.array([0.0]), False)

    assert len(buf) == 5


def test_sample_too_many_raises():
    buf = ReplayBuffer(capacity=5)
    buf.push(np.zeros(1), 0, 0.0, np.zeros(1), False)

    with pytest.raises(ValueError):
        buf.sample(2)
