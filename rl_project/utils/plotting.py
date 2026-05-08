import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

sns.set_theme(style="whitegrid")


def plot_cumulative_reward(dfs, output_path="results/cumulative_reward.png"):
    """Plot mean cumulative reward ± std across seeds for each agent."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["cum_reward"].agg(["mean", "std"])
        steps = grouped.index
        ax.plot(steps, grouped["mean"], label=name)
        ax.fill_between(steps, grouped["mean"] - grouped["std"], grouped["mean"] + grouped["std"], alpha=0.2)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("Cumulative Reward")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_regret(dfs, output_path="results/regret.png"):
    """Plot mean cumulative regret ± std across seeds for each agent."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["regret"].agg(["mean", "std"])
        steps = grouped.index
        ax.plot(steps, grouped["mean"], label=name)
        ax.fill_between(steps, grouped["mean"] - grouped["std"], grouped["mean"] + grouped["std"], alpha=0.2)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative regret")
    ax.set_title("Cumulative Regret")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_action_frequencies(dfs, n_arms, output_path="results/action_frequencies.png", window=50):
    """Plot smoothed action-selection proportions over time (rolling average).

    Parameters
    ----------
    dfs : dict of DataFrames
        Must contain an 'action' column (requires track_actions=True in runner).
    n_arms : int
        Total number of arms.
    output_path : str
    window : int
        Rolling window size for smoothing.
    """
    fig, axes = plt.subplots(1, len(dfs), figsize=(6 * len(dfs), 5), sharey=True)
    if len(dfs) == 1:
        axes = [axes]

    for ax, (name, df) in zip(axes, dfs.items()):
        if "action" not in df.columns:
            ax.set_title(f"{name} — no action data")
            continue

        # Build binary matrix: rows=steps, cols=arms
        pivot = df.pivot_table(index="step", columns="action", values="seed", aggfunc="count")
        pivot = pivot.reindex(columns=range(n_arms), fill_value=0)
        # Normalize to proportions within each step across seeds
        pivot = pivot.div(pivot.sum(axis=1), axis=0)
        # Rolling mean for smoothing
        smoothed = pivot.rolling(window=window, min_periods=1).mean()

        for arm in range(n_arms):
            ax.plot(smoothed.index, smoothed[arm], label=f"Arm {arm}")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Selection proportion")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize="small")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_hyperparameter_sensitivity(summary_df, metric="cum_reward", output_path="results/hyperparam_sensitivity.png"):
    """Plot sensitivity of cumulative reward to hyperparameter values.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Columns expected: agent, param_value, mean, std.
    metric : str
        Name of the metric for the y-axis label.
    output_path : str
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for agent_name, sub in summary_df.groupby("agent"):
        ax.errorbar(sub["param_value"], sub["mean"], yerr=sub["std"], marker="o", label=agent_name, capsize=4)
    ax.set_xlabel("Hyperparameter value")
    ax.set_ylabel(f"Final {metric} (mean ± std)")
    ax.set_title("Hyperparameter Sensitivity")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_ctr_over_time(dfs, output_path="results/ctr_over_time.png", window=50):
    """Plot smoothed per-step click-through rate (reward rate) over time.

    Parameters
    ----------
    dfs : dict of DataFrames
    output_path : str
    window : int
        Rolling window size for smoothing.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["reward"].agg(["mean"])
        steps = grouped.index
        smoothed = grouped["mean"].rolling(window=window, min_periods=1).mean()
        ax.plot(steps, smoothed, label=name)
    ax.set_xlabel("Time step")
    ax.set_ylabel(f"Click-through rate (rolling-{window} mean)")
    ax.set_title("Instantaneous CTR Over Time")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
