"""HW3-2: Double DQN and Dueling Double DQN for player mode."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from hw3_dqn.envs.grid_env import make_env
from hw3_dqn.models.dqn import QNetwork
from hw3_dqn.models.dueling_dqn import DuelingQNetwork
from hw3_dqn.replay import ReplayBuffer


DEFAULTS = dict(
    episodes=500,
    max_steps=200,
    gamma=0.99,
    lr=1e-3,
    batch_size=64,
    buffer_capacity=10_000,
    min_buffer=500,
    train_freq=4,
    target_update_freq=100,
    eps_start=1.0,
    eps_end=0.01,
    eps_decay=500,
    hidden=128,
    seed=42,
    variant="double",
)


def epsilon(episode: int, cfg: argparse.Namespace) -> float:
    ratio = min(episode / max(cfg.eps_decay, 1), 1.0)
    return cfg.eps_start + ratio * (cfg.eps_end - cfg.eps_start)


def build_network(variant: str, obs_dim: int, n_actions: int, hidden: int):
    if variant == "dueling":
        return DuelingQNetwork(obs_dim, n_actions, hidden)
    if variant == "double":
        return QNetwork(obs_dim, n_actions, hidden)
    raise ValueError("variant must be 'double' or 'dueling'")


def compute_double_dqn_target(
    online,
    target,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    with torch.no_grad():
        best_actions = online(next_states).argmax(dim=1, keepdim=True)
        q_next = target(next_states).gather(1, best_actions).squeeze(1)
        return rewards + gamma * q_next * (1.0 - dones)


def train(cfg: argparse.Namespace) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    run_dir = Path(f"runs/hw3_2_{cfg.variant}_dqn")
    run_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(mode="player", max_steps=cfg.max_steps, seed=cfg.seed)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    online = build_network(cfg.variant, obs_dim, n_actions, cfg.hidden)
    target = build_network(cfg.variant, obs_dim, n_actions, cfg.hidden)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    replay = ReplayBuffer(cfg.buffer_capacity)
    writer = SummaryWriter(str(run_dir))
    global_step = 0

    for episode in trange(cfg.episodes, desc=f"HW3-2 {cfg.variant} DQN"):
        obs, _ = env.reset()
        ep_reward = 0.0
        eps = epsilon(episode, cfg)

        for _ in range(cfg.max_steps):
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    action = int(online(state).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay.push(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            global_step += 1

            ready = len(replay) >= max(cfg.min_buffer, cfg.batch_size)
            if ready and global_step % cfg.train_freq == 0:
                batch = replay.sample(cfg.batch_size)
                states = torch.as_tensor(batch["states"])
                actions = torch.as_tensor(batch["actions"])
                rewards = torch.as_tensor(batch["rewards"])
                next_states = torch.as_tensor(batch["next_states"])
                dones = torch.as_tensor(batch["dones"])

                td_target = compute_double_dqn_target(
                    online,
                    target,
                    rewards,
                    next_states,
                    dones,
                    cfg.gamma,
                )
                q_pred = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = loss_fn(q_pred, td_target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                writer.add_scalar("train/loss", float(loss.item()), global_step)

            if global_step % cfg.target_update_freq == 0:
                target.load_state_dict(online.state_dict())

            if done:
                break

        writer.add_scalar("reward/episode", ep_reward, episode)
        writer.add_scalar("epsilon", eps, episode)

    torch.save(online.state_dict(), run_dir / "model.pth")
    writer.close()
    print(f"Done. Model saved to {run_dir / 'model.pth'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for key, value in DEFAULTS.items():
        if key == "variant":
            parser.add_argument("--variant", choices=["double", "dueling"], default=value)
        else:
            parser.add_argument(f"--{key}", type=type(value), default=value)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
