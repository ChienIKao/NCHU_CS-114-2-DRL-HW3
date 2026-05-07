import numpy as np

from hw3_dqn.envs.grid_env import make_env


def test_env_reset_and_step():
    env = make_env(mode="static")
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == env.observation_space.shape
    assert isinstance(info, dict)

    obs2, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert isinstance(obs2, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_modes_reset():
    for mode in ["static", "player", "random"]:
        env = make_env(mode=mode)
        obs, _ = env.reset(seed=123)
        assert env.observation_space.contains(obs)
