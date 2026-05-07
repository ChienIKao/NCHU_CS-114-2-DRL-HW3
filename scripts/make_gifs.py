"""Create animated GIFs for README visualization."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from hw3_dqn.envs.grid_env import make_env
from hw3_dqn.models.dqn import QNetwork


RUNS = {
    "Naive DQN / static": Path("runs/hw3_1_naive_dqn"),
    "Double DQN / player": Path("runs/hw3_2_double_dqn"),
    "Dueling Double DQN / player": Path("runs/hw3_2_dueling_dqn"),
}


def scalar_values(run_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    values = accumulator.Scalars(tag)
    steps = np.asarray([item.step for item in values], dtype=np.int64)
    scalars = np.asarray([item.value for item in values], dtype=np.float32)
    return steps, scalars


def make_reward_animation(results_dir: Path, frame_count: int = 48) -> None:
    series = {}
    for label, run_dir in RUNS.items():
        if run_dir.exists():
            try:
                series[label] = scalar_values(run_dir, "reward/episode")
            except KeyError:
                continue
    if not series:
        return

    max_len = max(len(rewards) for _, rewards in series.values())
    frames: list[Image.Image] = []
    for stop in np.linspace(2, max_len, frame_count, dtype=int):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for label, (steps, rewards) in series.items():
            limit = min(stop, len(rewards))
            if limit < 2:
                continue
            ax.plot(steps[:limit], rewards[:limit], linewidth=1.6, alpha=0.35)
            window = min(10, limit)
            if limit >= window:
                smooth = np.convolve(rewards[:limit], np.ones(window) / window, mode="valid")
                ax.plot(steps[window - 1 : limit], smooth, linewidth=2.4, label=f"{label} MA{window}")

        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        ax.set_xlim(0, max_len)
        ax.set_ylim(-0.6, 1.15)
        ax.set_title("Reward Curve Build-Up")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode reward")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right")
        fig.tight_layout()

        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=120)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE))

    save_gif(frames, results_dir / "reward_curves_animation.gif", duration=120)


def load_policy(checkpoint: Path, obs_dim: int, n_actions: int, hidden: int = 128) -> QNetwork | None:
    if not checkpoint.exists():
        return None
    model = QNetwork(obs_dim, n_actions, hidden)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    return model


def rollout_frames(
    mode: str,
    checkpoint: Path,
    seed: int,
    max_steps: int,
    title: str,
) -> list[Image.Image]:
    env = make_env(mode=mode, size=5, max_steps=max_steps, seed=seed)
    obs, _ = env.reset(seed=seed)
    model = load_policy(checkpoint, env.observation_space.shape[0], env.action_space.n)
    frames = [draw_grid(env, title, step=0, reward=0.0, total_reward=0.0)]
    total_reward = 0.0
    rng = random.Random(seed)

    for step in range(1, max_steps + 1):
        if model is None:
            action = rng.randrange(env.action_space.n)
        else:
            with torch.no_grad():
                state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = int(model(state).argmax(dim=1).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        frames.append(draw_grid(env, title, step=step, reward=reward, total_reward=total_reward))
        if terminated or truncated:
            break

    # Hold the final state briefly.
    frames.extend([frames[-1]] * 6)
    return frames


def draw_grid(env, title: str, step: int, reward: float, total_reward: float) -> Image.Image:
    cell = 76
    margin_top = 78
    margin = 24
    width = env.size * cell + margin * 2
    height = env.size * cell + margin_top + margin
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    try:
        font_title = ImageFont.truetype("arial.ttf", 22)
        font_text = ImageFont.truetype("arial.ttf", 16)
        font_big = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font_title = ImageFont.load_default()
        font_text = ImageFont.load_default()
        font_big = ImageFont.load_default()

    draw.text((margin, 14), title, fill=(20, 20, 20), font=font_title)
    draw.text(
        (margin, 44),
        f"step={step}  reward={reward:+.2f}  total={total_reward:+.2f}",
        fill=(70, 70, 70),
        font=font_text,
    )

    for row in range(env.size):
        for col in range(env.size):
            x0 = margin + col * cell
            y0 = margin_top + row * cell
            x1 = x0 + cell
            y1 = y0 + cell
            fill = (246, 248, 241)
            if np.array_equal(env.goal_pos, np.array([row, col])):
                fill = (147, 197, 253)
            if np.array_equal(env.agent_pos, np.array([row, col])):
                fill = (34, 197, 94)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(230, 230, 230), width=2)

            if np.array_equal(env.goal_pos, np.array([row, col])):
                draw.text((x0 + 27, y0 + 21), "G", fill=(15, 23, 42), font=font_big)
            if np.array_equal(env.agent_pos, np.array([row, col])):
                draw.text((x0 + 27, y0 + 21), "A", fill=(15, 23, 42), font=font_big)

    return image


def make_rollout_gifs(results_dir: Path, max_steps: int) -> None:
    jobs = [
        (
            "static",
            Path("runs/hw3_1_naive_dqn/model.pth"),
            "Naive DQN Static Rollout",
            results_dir / "naive_static_rollout.gif",
        ),
        (
            "player",
            Path("runs/hw3_2_double_dqn/model.pth"),
            "Double DQN Player Rollout",
            results_dir / "double_player_rollout.gif",
        ),
    ]
    for mode, checkpoint, title, output in jobs:
        frames = rollout_frames(mode, checkpoint, seed=42, max_steps=max_steps, title=title)
        save_gif(frames, output, duration=220)


def save_gif(frames: list[Image.Image], output: Path, duration: int) -> None:
    if not frames:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-steps", type=int, default=18)
    parser.add_argument("--reward-frames", type=int, default=48)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    make_reward_animation(args.results_dir, frame_count=args.reward_frames)
    make_rollout_gifs(args.results_dir, max_steps=args.max_steps)
    print(f"Wrote GIFs to {args.results_dir}")


if __name__ == "__main__":
    main()
