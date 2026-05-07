# HW3: DQN and Its Variants — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Naive DQN, Double DQN, and Dueling DQN for the custom grid-world environment provided by the instructor, then port to PyTorch Lightning with training stabilization techniques.

**Architecture:** Three self-contained training scripts sharing a common `envs/` wrapper and `models/` module. Each script writes checkpoints and TensorBoard logs to `runs/`. A shared `replay.py` provides the experience replay buffer used by all variants.

**Tech Stack:** Python 3.10+, PyTorch 2.x, PyTorch Lightning 2.x, Gymnasium (or custom env), NumPy, TensorBoard, tqdm

---

## Project Structure

```
hw3/
├── .gitignore
├── requirements.txt
├── README.md
├── spec/
│   └── spec.md               # this file
├── tasks/
│   └── tasks.md
├── envs/
│   └── grid_env.py           # thin Gymnasium wrapper around instructor's env
├── models/
│   ├── __init__.py
│   ├── dqn.py                # base Q-network (MLP)
│   ├── dueling_dqn.py        # dueling architecture
│   └── lightning_dqn.py      # PyTorch Lightning module (HW3-3)
├── replay.py                 # ExperienceReplayBuffer
├── train_hw3_1.py            # Naive DQN — static mode
├── train_hw3_2.py            # Double DQN + Dueling DQN — player mode
├── train_hw3_3.py            # PyTorch Lightning DQN — random mode
├── evaluate.py               # load checkpoint, run episodes, print stats
└── runs/                     # TensorBoard logs (git-ignored)
```

---

## Environment Notes

The instructor provides a custom grid-world environment with three modes:

| Mode | Description |
|------|-------------|
| `static` | Fixed start/goal positions |
| `player` | Player-controlled start position |
| `random` | Randomized start/goal each episode |

Assume the environment follows a Gymnasium-compatible API:
```python
obs, info = env.reset()          # obs: np.ndarray, shape (obs_dim,)
obs, reward, terminated, truncated, info = env.step(action)  # action: int
```
If the instructor's env uses the old Gym API (`obs = env.reset()`, `done` flag), wrap it in `envs/grid_env.py` to expose the new API.

---

## Task 0: Project Scaffolding

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `envs/__init__.py`
- Create: `models/__init__.py`

- [ ] **Step 1: Create `.gitignore`**

```
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
.Python
*.egg-info/
dist/
build/
.eggs/

# Virtual environment
venv/
.venv/
env/
ENV/

# TensorBoard / checkpoints
runs/
*.pth
*.ckpt

# Jupyter
.ipynb_checkpoints/
*.ipynb

# OS
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
```

- [ ] **Step 2: Create `requirements.txt`**

```
torch>=2.1.0
torchvision>=0.16.0
pytorch-lightning>=2.1.0
gymnasium>=0.29.0
numpy>=1.24.0
tensorboard>=2.14.0
tqdm>=4.66.0
matplotlib>=3.7.0
```

- [ ] **Step 3: Create virtual environment and install dependencies**

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

- [ ] **Step 4: Create empty `__init__.py` files**

`envs/__init__.py` — empty file  
`models/__init__.py` — empty file

- [ ] **Step 5: Commit**

```bash
git init
git add .gitignore requirements.txt envs/__init__.py models/__init__.py
git commit -m "chore: project scaffold, venv, gitignore, requirements"
```

---

## Task 1: Experience Replay Buffer (`replay.py`)

**Files:**
- Create: `replay.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_replay.py`:

```python
import numpy as np
import pytest
from replay import ReplayBuffer

def test_push_and_sample():
    buf = ReplayBuffer(capacity=100)
    for i in range(10):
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
    assert len(buf) == 5  # oldest transitions discarded
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_replay.py -v
```

Expected: `ImportError` or `ModuleNotFoundError`

- [ ] **Step 3: Implement `replay.py`**

```python
from collections import deque
import random
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> dict:
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return {
            "states":      np.array(states,      dtype=np.float32),
            "actions":     np.array(actions,     dtype=np.int64),
            "rewards":     np.array(rewards,     dtype=np.float32),
            "next_states": np.array(next_states, dtype=np.float32),
            "dones":       np.array(dones,       dtype=np.float32),
        }

    def __len__(self):
        return len(self._buf)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_replay.py -v
```

Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add replay.py tests/test_replay.py
git commit -m "feat: experience replay buffer with deque"
```

---

## Task 2: Base Q-Network (`models/dqn.py`)

**Files:**
- Create: `models/dqn.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_models.py`:

```python
import torch
from models.dqn import QNetwork

def test_qnetwork_output_shape():
    net = QNetwork(obs_dim=8, n_actions=4, hidden=128)
    x = torch.randn(32, 8)
    out = net(x)
    assert out.shape == (32, 4)

def test_qnetwork_different_batch():
    net = QNetwork(obs_dim=8, n_actions=4, hidden=128)
    out = net(torch.randn(1, 8))
    assert out.shape == (1, 4)
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_models.py::test_qnetwork_output_shape -v
```

Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement `models/dqn.py`**

```python
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_models.py -v
```

Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add models/dqn.py tests/test_models.py
git commit -m "feat: base Q-network MLP"
```

---

## Task 3: Environment Wrapper (`envs/grid_env.py`)

**Files:**
- Create: `envs/grid_env.py`

> **Note:** Replace the body of `GridEnv` with the instructor's actual environment. The wrapper below assumes the instructor's env exposes `.reset() -> obs` and `.step(a) -> (obs, reward, done, info)`. Adjust as needed.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_env.py`:

```python
import numpy as np
from envs.grid_env import make_env

def test_env_reset_and_step():
    env = make_env(mode="static")
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    obs2, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert isinstance(obs2, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_env.py -v
```

Expected: `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Implement `envs/grid_env.py`**

```python
"""
Gymnasium-compatible wrapper for the instructor's grid-world environment.
Replace _InstructorEnv with the actual import once the env package is installed.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridEnv(gym.Env):
    """
    Wraps the instructor's custom env to the Gymnasium API.
    mode: "static" | "player" | "random"
    """

    def __init__(self, mode: str = "static"):
        super().__init__()
        self.mode = mode
        # ---- INSERT INSTRUCTOR ENV HERE ----
        # from instructor_pkg import GridWorld
        # self._env = GridWorld(mode=mode)
        # Example placeholder — replace with actual values:
        self._obs_dim = 8       # update to match instructor's obs size
        self._n_actions = 4     # update to match instructor's action count
        # ------------------------------------
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._obs_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self._n_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # obs = self._env.reset()  # instructor's call
        obs = np.zeros(self._obs_dim, dtype=np.float32)   # placeholder
        return obs, {}

    def step(self, action: int):
        # obs, reward, done, info = self._env.step(action)  # instructor's call
        obs = np.zeros(self._obs_dim, dtype=np.float32)    # placeholder
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info

    def render(self):
        pass


def make_env(mode: str = "static") -> GridEnv:
    return GridEnv(mode=mode)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_env.py -v
```

Expected: 1 passed (placeholder values)

- [ ] **Step 5: Commit**

```bash
git add envs/grid_env.py tests/test_env.py
git commit -m "feat: gymnasium wrapper for instructor grid-world env"
```

---

## Task 4: HW3-1 — Naive DQN, Static Mode (`train_hw3_1.py`)

**Files:**
- Create: `train_hw3_1.py`

**Algorithm:**
1. Collect `(s, a, r, s', done)` tuples into `ReplayBuffer`.
2. Every `train_freq` steps, sample a batch and compute TD target:
   - `y = r + γ * max_a' Q_target(s', a')` if not done, else `y = r`
3. Minimize MSE loss between `Q(s, a)` and `y`.
4. Every `target_update_freq` steps, copy online weights → target network.

- [ ] **Step 1: Write `train_hw3_1.py`**

```python
"""HW3-1: Naive DQN — static mode."""
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from envs.grid_env import make_env
from models.dqn import QNetwork
from replay import ReplayBuffer

# ── Hyperparameters ──────────────────────────────────────────────────────────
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
    eps_decay=500,   # episodes over which ε decays linearly
    hidden=128,
    seed=42,
)


def epsilon(episode: int, cfg) -> float:
    ratio = min(episode / cfg.eps_decay, 1.0)
    return cfg.eps_start + ratio * (cfg.eps_end - cfg.eps_start)


def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = make_env(mode="static")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    online = QNetwork(obs_dim, n_actions, cfg.hidden)
    target = QNetwork(obs_dim, n_actions, cfg.hidden)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    buf = ReplayBuffer(cfg.buffer_capacity)
    writer = SummaryWriter("runs/hw3_1_naive_dqn")

    global_step = 0

    for ep in trange(cfg.episodes, desc="HW3-1"):
        obs, _ = env.reset()
        ep_reward = 0.0
        eps = epsilon(ep, cfg)

        for _ in range(cfg.max_steps):
            # ε-greedy action selection
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = online(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = q.argmax(dim=1).item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buf.push(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            global_step += 1

            # Training step
            if len(buf) >= cfg.min_buffer and global_step % cfg.train_freq == 0:
                batch = buf.sample(cfg.batch_size)
                s  = torch.tensor(batch["states"])
                a  = torch.tensor(batch["actions"])
                r  = torch.tensor(batch["rewards"])
                s2 = torch.tensor(batch["next_states"])
                d  = torch.tensor(batch["dones"])

                with torch.no_grad():
                    q_next = target(s2).max(dim=1).values
                    y = r + cfg.gamma * q_next * (1 - d)

                q_pred = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
                loss = loss_fn(q_pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if global_step % cfg.target_update_freq == 0:
                    target.load_state_dict(online.state_dict())

            if done:
                break

        writer.add_scalar("reward/episode", ep_reward, ep)
        writer.add_scalar("epsilon", eps, ep)

    torch.save(online.state_dict(), "runs/hw3_1_naive_dqn/model.pth")
    writer.close()
    print("Training complete. Model saved to runs/hw3_1_naive_dqn/model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        parser.add_argument(f"--{k}", type=type(v), default=v)
    train(parser.parse_args())
```

- [ ] **Step 2: Run a smoke test (1 episode)**

```bash
python train_hw3_1.py --episodes 1 --max_steps 10 --min_buffer 5
```

Expected: no crash, prints "Training complete."

- [ ] **Step 3: Full training run**

```bash
python train_hw3_1.py
tensorboard --logdir runs/hw3_1_naive_dqn
```

- [ ] **Step 4: Commit**

```bash
git add train_hw3_1.py
git commit -m "feat: hw3-1 naive DQN static mode"
```

---

## Task 5: Dueling Q-Network (`models/dueling_dqn.py`)

**Files:**
- Create: `models/dueling_dqn.py`

**Architecture:**
- Shared feature extractor (2 linear layers + ReLU)
- Value stream: `V(s)` — scalar
- Advantage stream: `A(s,a)` — vector of size `n_actions`
- Combined: `Q(s,a) = V(s) + A(s,a) − mean_a A(s,a)`

- [ ] **Step 1: Add failing test to `tests/test_models.py`**

```python
from models.dueling_dqn import DuelingQNetwork

def test_dueling_output_shape():
    net = DuelingQNetwork(obs_dim=8, n_actions=4, hidden=128)
    out = net(torch.randn(32, 8))
    assert out.shape == (32, 4)
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_models.py::test_dueling_output_shape -v
```

Expected: `ImportError`

- [ ] **Step 3: Implement `models/dueling_dqn.py`**

```python
import torch
import torch.nn as nn


class DuelingQNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value_stream = nn.Linear(hidden, 1)
        self.advantage_stream = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature(x)
        v = self.value_stream(feat)                      # (B, 1)
        a = self.advantage_stream(feat)                  # (B, n_actions)
        return v + a - a.mean(dim=1, keepdim=True)       # (B, n_actions)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_models.py -v
```

Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add models/dueling_dqn.py tests/test_models.py
git commit -m "feat: dueling Q-network architecture"
```

---

## Task 6: HW3-2 — Double DQN + Dueling DQN, Player Mode (`train_hw3_2.py`)

**Files:**
- Create: `train_hw3_2.py`

**Double DQN change from Naive DQN:**
- Target: `y = r + γ * Q_target(s', argmax_a' Q_online(s', a'))`
- This decouples action selection (online net) from action evaluation (target net).

**Dueling DQN change:**
- Use `DuelingQNetwork` instead of `QNetwork`.

Run both variants and log separately so reward curves can be compared in TensorBoard.

- [ ] **Step 1: Write `train_hw3_2.py`**

```python
"""HW3-2: Double DQN + Dueling DQN — player mode."""
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from envs.grid_env import make_env
from models.dqn import QNetwork
from models.dueling_dqn import DuelingQNetwork
from replay import ReplayBuffer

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
    variant="double",   # "double" | "dueling"
)


def epsilon(episode, cfg):
    ratio = min(episode / cfg.eps_decay, 1.0)
    return cfg.eps_start + ratio * (cfg.eps_end - cfg.eps_start)


def build_network(variant, obs_dim, n_actions, hidden):
    if variant == "dueling":
        return DuelingQNetwork(obs_dim, n_actions, hidden)
    return QNetwork(obs_dim, n_actions, hidden)


def compute_target_double(online, target_net, r, s2, d, gamma):
    """Double DQN target: use online net to select action, target net to evaluate."""
    with torch.no_grad():
        best_actions = online(s2).argmax(dim=1, keepdim=True)
        q_next = target_net(s2).gather(1, best_actions).squeeze(1)
    return r + gamma * q_next * (1 - d)


def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = make_env(mode="player")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    online = build_network(cfg.variant, obs_dim, n_actions, cfg.hidden)
    target_net = build_network(cfg.variant, obs_dim, n_actions, cfg.hidden)
    target_net.load_state_dict(online.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    buf = ReplayBuffer(cfg.buffer_capacity)
    run_name = f"hw3_2_{cfg.variant}_dqn"
    writer = SummaryWriter(f"runs/{run_name}")

    global_step = 0

    for ep in trange(cfg.episodes, desc=f"HW3-2 [{cfg.variant}]"):
        obs, _ = env.reset()
        ep_reward = 0.0
        eps = epsilon(ep, cfg)

        for _ in range(cfg.max_steps):
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = online(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = q.argmax(dim=1).item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buf.push(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            global_step += 1

            if len(buf) >= cfg.min_buffer and global_step % cfg.train_freq == 0:
                batch = buf.sample(cfg.batch_size)
                s  = torch.tensor(batch["states"])
                a  = torch.tensor(batch["actions"])
                r  = torch.tensor(batch["rewards"])
                s2 = torch.tensor(batch["next_states"])
                d  = torch.tensor(batch["dones"])

                y = compute_target_double(online, target_net, r, s2, d, cfg.gamma)
                q_pred = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
                loss = loss_fn(q_pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if global_step % cfg.target_update_freq == 0:
                    target_net.load_state_dict(online.state_dict())

            if done:
                break

        writer.add_scalar("reward/episode", ep_reward, ep)
        writer.add_scalar("epsilon", eps, ep)

    torch.save(online.state_dict(), f"runs/{run_name}/model.pth")
    writer.close()
    print(f"Done. Model saved to runs/{run_name}/model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        parser.add_argument(f"--{k}", type=type(v), default=v)
    train(parser.parse_args())
```

- [ ] **Step 2: Smoke test both variants**

```bash
python train_hw3_2.py --variant double --episodes 1 --max_steps 10 --min_buffer 5
python train_hw3_2.py --variant dueling --episodes 1 --max_steps 10 --min_buffer 5
```

Expected: no crash for either run.

- [ ] **Step 3: Full training — run both variants**

```bash
python train_hw3_2.py --variant double
python train_hw3_2.py --variant dueling
tensorboard --logdir runs
```

Compare `hw3_2_double_dqn` vs `hw3_2_dueling_dqn` reward curves.

- [ ] **Step 4: Commit**

```bash
git add train_hw3_2.py
git commit -m "feat: hw3-2 double DQN and dueling DQN player mode"
```

---

## Task 7: PyTorch Lightning Module (`models/lightning_dqn.py`)

**Files:**
- Create: `models/lightning_dqn.py`

**Training techniques to include (HW3-3 bonus):**
- Gradient clipping (`gradient_clip_val` in Lightning Trainer)
- Learning rate scheduling (cosine annealing)
- Soft target update (Polyak averaging: `τ=0.005`) instead of hard copy

- [ ] **Step 1: Add failing test to `tests/test_models.py`**

```python
import pytorch_lightning as pl
from models.lightning_dqn import LightningDQN

def test_lightning_module_instantiates():
    module = LightningDQN(obs_dim=8, n_actions=4, hidden=128)
    assert isinstance(module, pl.LightningModule)
    assert hasattr(module, "configure_optimizers")
```

- [ ] **Step 2: Run to verify it fails**

```bash
pytest tests/test_models.py::test_lightning_module_instantiates -v
```

Expected: `ImportError`

- [ ] **Step 3: Implement `models/lightning_dqn.py`**

```python
import torch
import torch.nn as nn
import pytorch_lightning as pl

from models.dqn import QNetwork
from replay import ReplayBuffer


class LightningDQN(pl.LightningModule):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,           # soft target update coefficient
        batch_size: int = 64,
        buffer_capacity: int = 10_000,
        min_buffer: int = 500,
        train_freq: int = 4,
        eps_start: float = 1.0,
        eps_end: float = 0.01,
        eps_decay: int = 500,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.n_actions = n_actions
        self.online = QNetwork(obs_dim, n_actions, hidden)
        self.target = QNetwork(obs_dim, n_actions, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.buf = ReplayBuffer(buffer_capacity)
        self.loss_fn = nn.MSELoss()
        self._step = 0

    # Called by training_step; stores a manual batch from the buffer
    def training_step(self, batch, batch_idx):
        s, a, r, s2, d = batch
        with torch.no_grad():
            best_a = self.online(s2).argmax(dim=1, keepdim=True)
            q_next = self.target(s2).gather(1, best_a).squeeze(1)
            y = r + self.hparams.gamma * q_next * (1 - d)
        q_pred = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_pred, y)
        self.log("train/loss", loss, prog_bar=True)
        self._soft_update()
        return loss

    def _soft_update(self):
        tau = self.hparams.tau
        for p_online, p_target in zip(self.online.parameters(), self.target.parameters()):
            p_target.data.copy_(tau * p_online.data + (1 - tau) * p_target.data)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.online.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.eps_decay
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_models.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add models/lightning_dqn.py tests/test_models.py
git commit -m "feat: pytorch lightning DQN module with soft update and LR scheduling"
```

---

## Task 8: HW3-3 — PyTorch Lightning Training, Random Mode (`train_hw3_3.py`)

**Files:**
- Create: `train_hw3_3.py`

Because Lightning manages the training loop, we wrap the environment interaction in a custom `DataModule`-like iterator that feeds batches from the replay buffer. The env stepping happens in a pre-training hook.

- [ ] **Step 1: Write `train_hw3_3.py`**

```python
"""
HW3-3: PyTorch Lightning DQN — random mode.
Gradient clipping and LR scheduling are handled by Lightning Trainer.
"""
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from tqdm import trange

from envs.grid_env import make_env
from models.lightning_dqn import LightningDQN
from replay import ReplayBuffer


class ReplayDataset(IterableDataset):
    """Yields random batches from a shared replay buffer."""
    def __init__(self, buf: ReplayBuffer, batch_size: int, batches_per_epoch: int):
        self.buf = buf
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            batch = self.buf.sample(self.batch_size)
            yield (
                torch.tensor(batch["states"]),
                torch.tensor(batch["actions"]),
                torch.tensor(batch["rewards"]),
                torch.tensor(batch["next_states"]),
                torch.tensor(batch["dones"]),
            )


def collect_experience(env, model, buf, episodes, max_steps, eps):
    """Rollout episodes using ε-greedy policy; store in buf."""
    for _ in range(episodes):
        obs, _ = env.reset()
        for _ in range(max_steps):
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = model.online(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = q.argmax(dim=1).item()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buf.push(obs, action, reward, next_obs, done)
            obs = next_obs
            if done:
                break


DEFAULTS = dict(
    outer_epochs=50,        # number of collect→train cycles
    collect_episodes=10,    # episodes to collect per outer epoch
    train_epochs=5,         # Lightning Trainer epochs per outer cycle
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
    eps_decay=40,           # outer_epochs over which ε decays
    seed=42,
)


def main(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = make_env(mode="random")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    buf = ReplayBuffer(cfg.buffer_capacity)
    model = LightningDQN(
        obs_dim=obs_dim, n_actions=n_actions, hidden=cfg.hidden,
        lr=cfg.lr, gamma=cfg.gamma, batch_size=cfg.batch_size,
        buffer_capacity=cfg.buffer_capacity, min_buffer=cfg.min_buffer,
        eps_decay=cfg.eps_decay,
    )

    logger = TensorBoardLogger("runs", name="hw3_3_lightning_dqn")
    checkpoint_cb = ModelCheckpoint(
        dirpath="runs/hw3_3_lightning_dqn",
        filename="best-{epoch:02d}",
        monitor="train/loss",
        save_top_k=1,
        mode="min",
    )

    # Pre-fill buffer with random experience
    collect_experience(env, model, buf, episodes=cfg.min_buffer // cfg.max_steps + 5,
                       max_steps=cfg.max_steps, eps=1.0)

    trainer = pl.Trainer(
        max_epochs=cfg.train_epochs,
        gradient_clip_val=10.0,        # gradient clipping
        logger=logger,
        callbacks=[checkpoint_cb],
        enable_progress_bar=True,
        log_every_n_steps=1,
    )

    for outer in trange(cfg.outer_epochs, desc="HW3-3 outer loop"):
        eps = cfg.eps_start + min(outer / cfg.eps_decay, 1.0) * (cfg.eps_end - cfg.eps_start)
        collect_experience(env, model, buf, cfg.collect_episodes, cfg.max_steps, eps)

        if len(buf) < cfg.min_buffer:
            continue

        dataset = ReplayDataset(buf, cfg.batch_size, cfg.batches_per_epoch)
        loader = DataLoader(dataset, batch_size=None)  # dataset already batched
        trainer.fit(model, loader)

    print("Training complete. Check runs/hw3_3_lightning_dqn/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        parser.add_argument(f"--{k}", type=type(v), default=v)
    main(parser.parse_args())
```

- [ ] **Step 2: Smoke test**

```bash
python train_hw3_3.py --outer_epochs 2 --collect_episodes 2 --min_buffer 5 --batches_per_epoch 2 --train_epochs 1
```

Expected: no crash, TensorBoard log created.

- [ ] **Step 3: Full training run**

```bash
python train_hw3_3.py
tensorboard --logdir runs/hw3_3_lightning_dqn
```

- [ ] **Step 4: Commit**

```bash
git add train_hw3_3.py
git commit -m "feat: hw3-3 pytorch lightning DQN random mode with gradient clipping and LR scheduling"
```

---

## Task 9: Evaluation Script (`evaluate.py`)

**Files:**
- Create: `evaluate.py`

- [ ] **Step 1: Write `evaluate.py`**

```python
"""Load a saved model and evaluate it for N episodes."""
import argparse
import numpy as np
import torch

from envs.grid_env import make_env
from models.dqn import QNetwork
from models.dueling_dqn import DuelingQNetwork

ARCH_MAP = {
    "dqn": QNetwork,
    "dueling": DuelingQNetwork,
}


def evaluate(cfg):
    env = make_env(mode=cfg.mode)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    NetClass = ARCH_MAP[cfg.arch]
    net = NetClass(obs_dim, n_actions, cfg.hidden)
    net.load_state_dict(torch.load(cfg.checkpoint, map_location="cpu"))
    net.eval()

    rewards = []
    for ep in range(cfg.episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        for _ in range(cfg.max_steps):
            with torch.no_grad():
                q = net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
            action = q.argmax(dim=1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break
        rewards.append(ep_reward)
        print(f"Episode {ep+1}: reward = {ep_reward:.2f}")

    print(f"\nMean reward over {cfg.episodes} episodes: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", choices=["dqn", "dueling"], default="dqn")
    parser.add_argument("--mode", choices=["static", "player", "random"], default="static")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    evaluate(parser.parse_args())
```

- [ ] **Step 2: Smoke test**

```bash
python train_hw3_1.py --episodes 1 --max_steps 10 --min_buffer 5
python evaluate.py --checkpoint runs/hw3_1_naive_dqn/model.pth --episodes 2 --max_steps 10
```

Expected: prints rewards for 2 episodes.

- [ ] **Step 3: Commit**

```bash
git add evaluate.py
git commit -m "feat: evaluation script for saved checkpoints"
```

---

## Task 10: Tests Directory Setup

**Files:**
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `tests/__init__.py`**

Empty file to make `tests/` a Python package.

- [ ] **Step 2: Run full test suite**

```bash
pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 3: Final commit**

```bash
git add tests/__init__.py
git commit -m "chore: finalize test suite"
```

---

## Self-Review Checklist

| Requirement | Covered in |
|-------------|-----------|
| Naive DQN, static mode | Task 4 |
| Experience Replay Buffer | Task 1 |
| Double DQN, player mode | Task 6 (`--variant double`) |
| Dueling DQN, player mode | Tasks 5 + 6 (`--variant dueling`) |
| PyTorch Lightning port | Tasks 7 + 8 |
| Random mode training | Task 8 |
| Gradient clipping | Task 8 (`gradient_clip_val=10.0`) |
| LR scheduling (cosine annealing) | Task 7 |
| Soft target update | Task 7 |
| venv setup | Task 0 |
| requirements.txt | Task 0 |
| .gitignore | Task 0 |
| Good project structure | File Structure section |
| Evaluation script | Task 9 |

---

## Running Everything End-to-End

```bash
# Setup
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# HW3-1
python train_hw3_1.py

# HW3-2
python train_hw3_2.py --variant double
python train_hw3_2.py --variant dueling

# HW3-3
python train_hw3_3.py

# Evaluate
python evaluate.py --checkpoint runs/hw3_1_naive_dqn/model.pth

# TensorBoard (compare all runs)
tensorboard --logdir runs
```
