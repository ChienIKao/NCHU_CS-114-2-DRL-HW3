"""Load a saved DQN checkpoint and evaluate it for several episodes."""

import argparse

import numpy as np
import torch

from hw3_dqn.envs.grid_env import make_env
from hw3_dqn.models.dqn import QNetwork
from hw3_dqn.models.dueling_dqn import DuelingQNetwork


ARCH_MAP = {
    "dqn": QNetwork,
    "dueling": DuelingQNetwork,
}


def evaluate(cfg: argparse.Namespace) -> None:
    env = make_env(mode=cfg.mode, max_steps=cfg.max_steps)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = ARCH_MAP[cfg.arch](obs_dim, n_actions, cfg.hidden)
    net.load_state_dict(torch.load(cfg.checkpoint, map_location="cpu"))
    net.eval()

    rewards = []
    for episode in range(cfg.episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        for _ in range(cfg.max_steps):
            with torch.no_grad():
                state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = int(net(state).argmax(dim=1).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break
        rewards.append(ep_reward)
        print(f"Episode {episode + 1}: reward = {ep_reward:.2f}")

    mean = np.mean(rewards)
    std = np.std(rewards)
    print(f"\nMean reward over {cfg.episodes} episodes: {mean:.2f} +/- {std:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", choices=["dqn", "dueling"], default="dqn")
    parser.add_argument("--mode", choices=["static", "player", "random"], default="static")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
