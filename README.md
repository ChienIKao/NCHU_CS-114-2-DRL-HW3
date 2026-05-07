# HW3: DQN and Its Variants

This project implements the three HW3 tracks with a package-first structure:

- `src/hw3_dqn/`: reusable environment, replay buffer, and model code
- `scripts/`: training and evaluation entry points
- `tests/`: package-level tests

The HW3 entry points are:

- `scripts/train_hw3_1.py`: naive DQN in `static` mode
- `scripts/train_hw3_2.py`: Double DQN and Dueling Double DQN in `player` mode
- `scripts/train_hw3_3.py`: PyTorch Lightning DQN in `random` mode with gradient clipping, cosine LR scheduling, and soft target updates
- `scripts/evaluate.py`: checkpoint evaluation

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install -e .
```

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -v
```

## Smoke Runs

```powershell
.\.venv\Scripts\python scripts\train_hw3_1.py --episodes 1 --max_steps 10 --min_buffer 5
.\.venv\Scripts\python scripts\train_hw3_2.py --variant double --episodes 1 --max_steps 10 --min_buffer 5
.\.venv\Scripts\python scripts\train_hw3_2.py --variant dueling --episodes 1 --max_steps 10 --min_buffer 5
.\.venv\Scripts\python scripts\train_hw3_3.py --outer_epochs 1 --collect_episodes 1 --min_buffer 5 --batches_per_epoch 1 --train_epochs 1
```

## Full Training

```powershell
.\.venv\Scripts\python scripts\train_hw3_1.py
.\.venv\Scripts\python scripts\train_hw3_2.py --variant double
.\.venv\Scripts\python scripts\train_hw3_2.py --variant dueling
.\.venv\Scripts\python scripts\train_hw3_3.py
```

TensorBoard logs and checkpoints are written under `runs/`.

```powershell
.\.venv\Scripts\tensorboard --logdir runs
```

## Short-Run Results

These results were executed on May 7, 2026 with the fallback grid-world in
`src/hw3_dqn/envs/grid_env.py`. They are meant as a quick implementation check,
not as final hyperparameter-tuned scores for the instructor environment.

```powershell
.\.venv\Scripts\python -m pytest tests -v

.\.venv\Scripts\python scripts\train_hw3_1.py --episodes 80 --max_steps 50 --min_buffer 32 --batch_size 32 --eps_decay 80 --seed 42
.\.venv\Scripts\python scripts\train_hw3_2.py --variant double --episodes 80 --max_steps 50 --min_buffer 32 --batch_size 32 --eps_decay 80 --seed 42
.\.venv\Scripts\python scripts\train_hw3_2.py --variant dueling --episodes 80 --max_steps 50 --min_buffer 32 --batch_size 32 --eps_decay 80 --seed 42
.\.venv\Scripts\python scripts\train_hw3_3.py --outer_epochs 10 --collect_episodes 2 --train_epochs 1 --batches_per_epoch 5 --max_steps 50 --min_buffer 32 --batch_size 32 --eps_decay 10 --seed 42

.\.venv\Scripts\python scripts\plot_results.py
.\.venv\Scripts\python scripts\make_gifs.py
```

Generated visual artifacts:

- `results/env_modes.png`: examples of `static`, `player`, and `random` modes
- `results/reward_curves.png`: smoothed reward curves for DQN variants
- `results/reward_summary_bars.png`: first-10, last-10, and best reward comparison
- `results/dqn_loss_curves.png`: training loss curves for the PyTorch DQN scripts
- `results/epsilon_decay.png`: epsilon-greedy exploration schedules
- `results/lightning_metrics.png`: PyTorch Lightning loss and rollout reward
- `results/reward_curves_animation.gif`: animated reward-curve build-up
- `results/naive_static_rollout.gif`: static-mode policy rollout
- `results/double_player_rollout.gif`: player-mode Double DQN policy rollout

Test result:

```text
9 passed in 3.00s
```

Reward summary:

| Run | Episodes | First 10 mean | Last 10 mean | Best episode | Final episode |
|---|---:|---:|---:|---:|---:|
| Naive DQN / static | 80 | 0.305 | -0.069 | 1.060 | -0.500 |
| Double DQN / player | 80 | 0.342 | 0.995 | 1.060 | 1.030 |
| Dueling Double DQN / player | 80 | 0.512 | 0.863 | 1.050 | 1.030 |

Lightning summary:

| Metric | Points | First | Last | Min | Max |
|---|---:|---:|---:|---:|---:|
| `train/loss` | 50 | 0.0121 | 0.0012 | 0.0012 | 0.0681 |
| `rollout/avg_reward` | 10 | -0.480 | -0.460 | -0.530 | 0.995 |
| `rollout/epsilon` | 10 | 1.000 | 0.109 | 0.109 | 1.000 |

## Visualization Analysis

### Environment Modes

![Environment modes](results/env_modes.png)

The fallback grid-world keeps the same API shape expected by the assignment
while making the three task modes visually distinct. In `static` mode, the
agent and goal are fixed. In `player` mode, the goal remains fixed but the
agent start position changes. In `random` mode, both agent and goal positions
are randomized at reset time, which makes learning harder and motivates the
HW3-3 stabilization techniques.

### Reward Curves

![DQN reward curves](results/reward_curves.png)

![Reward curve animation](results/reward_curves_animation.gif)

The 10-episode moving average shows that Double DQN in `player` mode becomes
the most stable run in this short experiment, ending near a last-10 mean reward
of `0.995`. Dueling Double DQN also learns quickly and reaches near-optimal
episodes, but it is less stable near the end of this short run. Naive DQN in
`static` mode initially improves, then collapses after exploration decreases;
that is a useful warning sign that the basic max-target update can overfit or
oscillate even in a small environment.

### Reward Summary

![Reward summary bars](results/reward_summary_bars.png)

The bar chart makes the improvement from early training to late training easier
to compare. Double DQN improves from a first-10 mean of `0.342` to a last-10
mean of `0.995`, while Dueling Double DQN improves from `0.512` to `0.863`.
Naive DQN has a high best episode but a poor last-10 mean, so the best single
episode alone is not enough evidence of stable learning.

### Training Loss

![DQN loss curves](results/dqn_loss_curves.png)

The loss curves are plotted on a log scale because TD errors can vary by an
order of magnitude. Double DQN and Dueling Double DQN show lower and smoother
losses during this short run. Naive DQN has longer training because episodes
often run to the step limit after its policy becomes unstable, and its loss
keeps oscillating instead of settling cleanly.

### Exploration Schedule

![Epsilon decay](results/epsilon_decay.png)

All PyTorch DQN runs use a linear epsilon decay from `1.0` toward `0.01` across
80 episodes. The Lightning random-mode run decays epsilon faster across 10
outer epochs because the smoke run is intentionally short. This chart is useful
for interpreting reward curves: early improvements can come from exploration,
while late instability may appear when epsilon becomes small and the learned
policy dominates behavior.

### Policy Rollout GIFs

![Naive DQN rollout](results/naive_static_rollout.gif)

![Double DQN rollout](results/double_player_rollout.gif)

The rollout GIFs visualize what the saved policies do inside the fallback
grid-world. The static-mode GIF uses the HW3-1 naive DQN checkpoint, while the
player-mode GIF uses the HW3-2 Double DQN checkpoint. These animations are
useful for sanity checking that the learned policy is more than a scalar reward
curve: the agent position, goal position, step reward, and accumulated reward
are visible frame by frame.

### Lightning Metrics

![Lightning metrics](results/lightning_metrics.png)

The Lightning DQN run verifies the HW3-3 training mechanics: replay sampling,
soft target updates, cosine LR scheduling, and gradient clipping all execute
without crashing. The loss trends down to a low final value, but random-mode
rollout reward remains noisy because each outer epoch collects only two
episodes in this quick check. For a final report, increase `outer_epochs`,
`collect_episodes`, and `batches_per_epoch`, then regenerate these figures with
`scripts/plot_results.py`.

## Homework Task Answers

### 1. Setup & Reference

This implementation follows the DQN workflow used in *Deep Reinforcement
Learning in Action*: a Q-network estimates action values, a replay buffer breaks
correlation between consecutive transitions, and a target network stabilizes TD
targets. The project is organized as a reusable Python package under
`src/hw3_dqn/`, with runnable experiment scripts under `scripts/`.

Because the instructor starter environment was not present in this workspace, I
implemented a Gymnasium-compatible fallback grid-world in
`src/hw3_dqn/envs/grid_env.py`. It preserves the required `make_env(mode=...)`
interface and supports the three assignment modes: `static`, `player`, and
`random`. When the instructor environment is available, only this wrapper needs
to be replaced.

### 2. HW3-1: Naive DQN for Static Mode

The naive DQN implementation is in `scripts/train_hw3_1.py`. It uses:

- `QNetwork` from `src/hw3_dqn/models/dqn.py`
- `ReplayBuffer` from `src/hw3_dqn/replay.py`
- epsilon-greedy exploration
- TD target: `r + gamma * max_a Q_target(s_next, a)`
- hard target-network update every `target_update_freq` steps

Understanding summary:

Basic DQN learns an approximation of the optimal action-value function
`Q(s, a)`. During each environment step, the agent stores
`(state, action, reward, next_state, done)` in the replay buffer. Once the
buffer has enough samples, training batches are sampled randomly instead of
using only the newest transition. This makes updates less correlated and
improves sample efficiency because each transition can be reused many times.

The target network is a delayed copy of the online Q-network. Without it, the
model would chase a target produced by its own rapidly changing predictions,
which often causes unstable learning. The naive DQN is simple and works in easy
settings, but it can overestimate action values because the same max operation
both selects and evaluates the next action.

In the short fallback-environment run, naive DQN reached good rewards early but
became unstable later. Its last-10 mean reward was `-0.069`, which suggests that
the basic update is more sensitive to exploration decay and value
overestimation in this setup.

### 3. HW3-2: Double DQN and Dueling DQN for Player Mode

The HW3-2 implementation is in `scripts/train_hw3_2.py`.

Double DQN improvement:

Naive DQN uses the target network to compute:

```text
target = r + gamma * max_a Q_target(s_next, a)
```

Double DQN separates action selection from action evaluation:

```text
best_action = argmax_a Q_online(s_next, a)
target = r + gamma * Q_target(s_next, best_action)
```

This reduces overestimation bias because the online network chooses the action,
but the target network evaluates it. In the short run, Double DQN was the most
stable variant, ending with a last-10 mean reward of `0.995`.

Dueling DQN improvement:

Dueling DQN changes the network architecture instead of only changing the TD
target. It decomposes Q-values into:

```text
Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)
```

`V(s)` estimates how good the state is overall, while `A(s, a)` estimates the
relative advantage of each action. This helps when many actions have similar
value, because the model can still learn useful state values even before it
perfectly separates action advantages. In the short run, Dueling Double DQN
learned quickly and reached near-optimal episodes, with a last-10 mean reward
of `0.863`.

Comparison:

| Variant | Main change | Expected benefit | Short-run observation |
|---|---|---|---|
| Naive DQN | Replay buffer + target network | Basic stable Q-learning | Learned early but later became unstable |
| Double DQN | Decouples next-action selection and evaluation | Reduces overestimation bias | Best short-run stability |
| Dueling Double DQN | Adds value and advantage streams | Better state-value learning when action differences are small | Fast learning, slightly noisier ending |

### 4. HW3-3: PyTorch Lightning DQN for Random Mode

The PyTorch Lightning conversion is implemented in:

- `src/hw3_dqn/models/lightning_dqn.py`
- `scripts/train_hw3_3.py`

This version keeps the DQN model in PyTorch but moves the optimization logic
into a `LightningModule`. The environment interaction and replay collection are
handled outside the Lightning training step, then replay batches are passed into
Lightning through an iterable dataset.

Training stabilization techniques included:

- gradient clipping: `gradient_clip_val=10.0` in `pl.Trainer`
- learning-rate scheduling: `CosineAnnealingLR`
- soft target updates: Polyak averaging with `tau=0.005`
- replay buffer reuse across collect-train outer loops
- epsilon decay across outer epochs

The short Lightning run verifies that the random-mode training loop executes
correctly. The final logged training loss decreased from `0.0121` to `0.0012`.
Rollout reward remained noisy because the quick check used only 10 outer epochs
and 2 collection episodes per epoch. For a stronger final result, the main
settings to increase are `outer_epochs`, `collect_episodes`, and
`batches_per_epoch`.

## Instructor Environment Integration

The repository currently includes a small fallback grid-world so the training
code is runnable without external starter files. When the instructor's custom
environment is available, update only `src/hw3_dqn/envs/grid_env.py` and keep
the `make_env(mode=...)` API unchanged.
