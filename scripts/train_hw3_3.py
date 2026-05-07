"""HW3-3: PyTorch Lightning DQN for random mode."""

import argparse
import random
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, IterableDataset
from tqdm import trange

from hw3_dqn.envs.grid_env import make_env
from hw3_dqn.models.lightning_dqn import LightningDQN
from hw3_dqn.replay import ReplayBuffer


DEFAULTS = dict(
    outer_epochs=50,
    collect_episodes=10,
    train_epochs=5,
    batches_per_epoch=20,
    max_steps=200,
    batch_size=64,
    buffer_capacity=10_000,
    min_buffer=500,
    lr=1e-3,
    gamma=0.99,
    hidden=128,
    eps_start=1.0,
    eps_end=0.01,
    eps_decay=40,
    seed=42,
)


class ReplayDataset(IterableDataset):
    """Yields pre-batched tensors sampled from a replay buffer."""

    def __init__(
        self,
        replay: ReplayBuffer,
        batch_size: int,
        batches_per_epoch: int,
    ):
        self.replay = replay
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            batch_size = min(self.batch_size, len(self.replay))
            batch = self.replay.sample(batch_size)
            yield (
                torch.as_tensor(batch["states"]),
                torch.as_tensor(batch["actions"]),
                torch.as_tensor(batch["rewards"]),
                torch.as_tensor(batch["next_states"]),
                torch.as_tensor(batch["dones"]),
            )


def epsilon(outer_epoch: int, cfg: argparse.Namespace) -> float:
    ratio = min(outer_epoch / max(cfg.eps_decay, 1), 1.0)
    return cfg.eps_start + ratio * (cfg.eps_end - cfg.eps_start)


def collect_experience(
    env,
    model: LightningDQN,
    replay: ReplayBuffer,
    episodes: int,
    max_steps: int,
    eps: float,
) -> float:
    total_reward = 0.0
    for _ in range(episodes):
        obs, _ = env.reset()
        for _ in range(max_steps):
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    action = int(model.online(state).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay.push(obs, action, reward, next_obs, done)
            obs = next_obs
            total_reward += reward
            if done:
                break
    return total_reward / max(episodes, 1)


def train(cfg: argparse.Namespace) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    pl.seed_everything(cfg.seed, workers=True)

    run_dir = Path("runs/hw3_3_lightning_dqn")
    run_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(mode="random", max_steps=cfg.max_steps, seed=cfg.seed)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    replay = ReplayBuffer(cfg.buffer_capacity)
    model = LightningDQN(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden=cfg.hidden,
        lr=cfg.lr,
        gamma=cfg.gamma,
        eps_decay=cfg.eps_decay,
    )

    warmup_episodes = max(cfg.min_buffer // max(cfg.max_steps, 1) + 1, 1)
    collect_experience(env, model, replay, warmup_episodes, cfg.max_steps, eps=1.0)

    logger = TensorBoardLogger("runs", name="hw3_3_lightning_dqn")
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(run_dir),
        filename="best-{epoch:02d}",
        monitor="train/loss",
        save_top_k=1,
        mode="min",
    )

    for outer in trange(cfg.outer_epochs, desc="HW3-3 outer loop"):
        eps = epsilon(outer, cfg)
        avg_reward = collect_experience(
            env,
            model,
            replay,
            cfg.collect_episodes,
            cfg.max_steps,
            eps,
        )
        if len(replay) < cfg.min_buffer:
            continue

        dataset = ReplayDataset(replay, cfg.batch_size, cfg.batches_per_epoch)
        loader = DataLoader(dataset, batch_size=None)
        trainer = pl.Trainer(
            max_epochs=cfg.train_epochs,
            gradient_clip_val=10.0,
            logger=logger,
            callbacks=[checkpoint_cb],
            enable_progress_bar=True,
            log_every_n_steps=1,
            enable_model_summary=False,
        )
        trainer.logger.log_metrics(
            {"rollout/avg_reward": avg_reward, "rollout/epsilon": eps},
            step=outer,
        )
        trainer.fit(model, loader)

    torch.save(model.online.state_dict(), run_dir / "model.pth")
    print(f"Training complete. Model saved to {run_dir / 'model.pth'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key}", type=type(value), default=value)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
