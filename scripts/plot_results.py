"""Build summary tables and plots from TensorBoard event logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hw3_dqn.envs.grid_env import make_env


DQN_RUNS = {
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


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="valid")


def safe_scalar_values(run_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        return scalar_values(run_dir, tag)
    except KeyError:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float32)


def plot_dqn_rewards(results_dir: Path, window: int) -> list[dict[str, float | int | str]]:
    summary: list[dict[str, float | int | str]] = []

    plt.figure(figsize=(10, 5.5))
    for label, run_dir in DQN_RUNS.items():
        if not run_dir.exists():
            continue
        steps, rewards = scalar_values(run_dir, "reward/episode")
        if len(rewards) == 0:
            continue

        actual_window = min(window, len(rewards))
        smoothed = moving_average(rewards, actual_window)
        smoothed_steps = steps[actual_window - 1 :] if len(rewards) >= actual_window else steps
        plt.plot(smoothed_steps, smoothed, linewidth=2, label=f"{label} (MA{actual_window})")

        summary.append(
            {
                "run": label,
                "episodes": int(len(rewards)),
                "first_10_mean": float(np.mean(rewards[:10])),
                "last_10_mean": float(np.mean(rewards[-10:])),
                "best_episode_reward": float(np.max(rewards)),
                "final_episode_reward": float(rewards[-1]),
            }
        )

    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    plt.title("HW3 DQN Short-Run Reward Curves")
    plt.xlabel("Episode")
    plt.ylabel(f"Episode reward, {window}-episode moving average")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "reward_curves.png", dpi=160)
    plt.close()

    return summary


def plot_reward_summary(results_dir: Path, summary: list[dict[str, float | int | str]]) -> None:
    if not summary:
        return

    labels = [str(row["run"]).replace(" / ", "\n") for row in summary]
    first = np.asarray([float(row["first_10_mean"]) for row in summary])
    last = np.asarray([float(row["last_10_mean"]) for row in summary])
    best = np.asarray([float(row["best_episode_reward"]) for row in summary])

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - width, first, width, label="First 10 mean", color="#93c5fd")
    ax.bar(x, last, width, label="Last 10 mean", color="#22c55e")
    ax.bar(x + width, best, width, label="Best episode", color="#f97316")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    ax.set_title("Short-Run Reward Summary")
    ax.set_ylabel("Episode reward")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "reward_summary_bars.png", dpi=160)
    plt.close(fig)


def plot_dqn_losses(results_dir: Path, window: int) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    plotted = False
    for label, run_dir in DQN_RUNS.items():
        if not run_dir.exists():
            continue
        steps, losses = safe_scalar_values(run_dir, "train/loss")
        if len(losses) == 0:
            continue
        actual_window = min(window, len(losses))
        smoothed = moving_average(losses, actual_window)
        smoothed_steps = steps[actual_window - 1 :] if len(losses) >= actual_window else steps
        ax.plot(smoothed_steps, smoothed, linewidth=1.8, label=f"{label} (MA{actual_window})")
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_title("DQN Training Loss Curves")
    ax.set_xlabel("Environment step")
    ax.set_ylabel("MSE loss, moving average")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "dqn_loss_curves.png", dpi=160)
    plt.close(fig)


def plot_epsilon_decay(results_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    plotted = False
    for label, run_dir in DQN_RUNS.items():
        if not run_dir.exists():
            continue
        steps, eps = safe_scalar_values(run_dir, "epsilon")
        if len(eps) == 0:
            continue
        ax.plot(steps, eps, linewidth=1.9, label=label)
        plotted = True

    lightning_dir = Path("runs/hw3_3_lightning_dqn/version_0")
    if lightning_dir.exists():
        _, eps = safe_scalar_values(lightning_dir, "rollout/epsilon")
        if len(eps) > 0:
            ax.plot(
                np.arange(len(eps)),
                eps,
                linewidth=2.2,
                linestyle="--",
                label="Lightning DQN / random",
            )
            plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_title("Epsilon-Greedy Exploration Schedule")
    ax.set_xlabel("Episode or outer epoch")
    ax.set_ylabel("epsilon")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "epsilon_decay.png", dpi=160)
    plt.close(fig)


def plot_env_modes(results_dir: Path) -> None:
    modes = ["static", "player", "random"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, mode in zip(axes, modes):
        env = make_env(mode=mode, size=5, seed=42)
        env.reset(seed=42)
        grid = np.zeros((env.size, env.size), dtype=np.float32)
        grid[tuple(env.goal_pos)] = 0.75
        grid[tuple(env.agent_pos)] = 1.0
        ax.imshow(grid, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_title(f"{mode} mode")
        ax.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        ax.text(env.agent_pos[1], env.agent_pos[0], "A", ha="center", va="center", weight="bold")
        ax.text(env.goal_pos[1], env.goal_pos[0], "G", ha="center", va="center", weight="bold")
    fig.suptitle("Fallback Grid-World Mode Examples")
    fig.tight_layout()
    fig.savefig(results_dir / "env_modes.png", dpi=160)
    plt.close(fig)


def plot_lightning_metrics(results_dir: Path) -> list[dict[str, float | int | str]]:
    run_dir = Path("runs/hw3_3_lightning_dqn/version_0")
    if not run_dir.exists():
        return []

    tags = ["train/loss", "rollout/avg_reward", "rollout/epsilon"]
    series = {}
    summary: list[dict[str, float | int | str]] = []
    for tag in tags:
        _, values = scalar_values(run_dir, tag)
        if len(values) == 0:
            continue
        series[tag] = values
        summary.append(
            {
                "metric": tag,
                "points": int(len(values)),
                "first": float(values[0]),
                "last": float(values[-1]),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    if "train/loss" in series:
        loss = series["train/loss"]
        axes[0].plot(np.arange(len(loss)), loss, color="#3b82f6", linewidth=1.8)
        axes[0].set_title("Lightning DQN training loss")
        axes[0].set_xlabel("Logged optimization step")
        axes[0].set_ylabel("MSE loss")
        axes[0].grid(True, alpha=0.25)
    if "rollout/avg_reward" in series:
        rewards = series["rollout/avg_reward"]
        axes[1].plot(np.arange(len(rewards)), rewards, color="#16a34a", marker="o", linewidth=1.8)
        axes[1].set_title("Random-mode rollout reward")
        axes[1].set_xlabel("Outer epoch")
        axes[1].set_ylabel("Average reward")
        axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(results_dir / "lightning_metrics.png", dpi=160)
    plt.close(fig)

    return summary


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    dqn_summary = plot_dqn_rewards(args.results_dir, args.window)
    lightning_summary = plot_lightning_metrics(args.results_dir)
    plot_reward_summary(args.results_dir, dqn_summary)
    plot_dqn_losses(args.results_dir, args.window)
    plot_epsilon_decay(args.results_dir)
    plot_env_modes(args.results_dir)
    write_csv(args.results_dir / "short_run_summary.csv", dqn_summary)
    write_csv(args.results_dir / "lightning_summary.csv", lightning_summary)

    print(f"Wrote figures and summaries to {args.results_dir}")


if __name__ == "__main__":
    main()
