"""
Hyperparameter sweep script.
Reads configuration from config.yaml.
Run with: python run_hyperparam_sweep.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from rl_project.envs.bernoulli_mab import BernoulliMAB
from rl_project.agents.bandit_agents import EpsilonGreedyAgent, UCBAgent
from rl_project.runners.experiment_runner import ExperimentRunner
from rl_project.utils.plotting import plot_hyperparameter_sensitivity
from rl_project.utils.config_loader import load_config


def main():
    cfg = load_config("config.yaml")
    env_cfg = cfg["environment"]
    exp_cfg = cfg["experiment"]
    sweep_cfg = cfg["hyperparam_sweep"]

    probs = env_cfg["probs"]
    n_rounds = exp_cfg["n_rounds"]
    n_seeds = exp_cfg["n_seeds"]
    OUT_DIR = Path(exp_cfg["output_dir"]) / "hyperparam_sweep"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env_factory = lambda seed: BernoulliMAB(probs, seed=seed)

    # Sweep epsilon values
    eps_records = []
    for eps in sweep_cfg["epsilon_values"]:
        agent = EpsilonGreedyAgent(n_arms=len(probs), epsilon=eps, seed=0)
        runner = ExperimentRunner(
            env_factory=env_factory,
            agents=[agent],
            n_rounds=n_rounds,
            n_seeds=n_seeds,
            output_dir=OUT_DIR / f"eps_{eps}",
        )
        dfs = runner.run()
        df = dfs[agent.name]
        last = df[df["step"] == n_rounds].groupby("seed")["cum_reward"].mean()
        eps_records.append({
            "agent": f"EpsilonGreedy",
            "param_value": eps,
            "mean": last.mean(),
            "std": last.std(),
        })

    # Sweep UCB c values
    ucb_records = []
    for c in sweep_cfg["ucb_c_values"]:
        agent = UCBAgent(n_arms=len(probs), c=c, seed=0)
        runner = ExperimentRunner(
            env_factory=env_factory,
            agents=[agent],
            n_rounds=n_rounds,
            n_seeds=n_seeds,
            output_dir=OUT_DIR / f"c_{c}",
        )
        dfs = runner.run()
        df = dfs[agent.name]
        last = df[df["step"] == n_rounds].groupby("seed")["cum_reward"].mean()
        ucb_records.append({
            "agent": f"UCB",
            "param_value": c,
            "mean": last.mean(),
            "std": last.std(),
        })

    summary = pd.DataFrame(eps_records + ucb_records)
    summary.to_csv(OUT_DIR / "hyperparam_summary.csv", index=False)
    print(summary.to_string(index=False))

    plot_hyperparameter_sensitivity(
        summary,
        metric="cumulative reward",
        output_path=OUT_DIR / "hyperparam_sensitivity.png",
    )
    print(f"\nDone. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
