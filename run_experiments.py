"""
Main experiment script with full analysis.
Reads configuration from config.yaml.
Run with: python run_experiments.py
"""

from rl_project.envs.bernoulli_mab import BernoulliMAB
from rl_project.agents.bandit_agents import RandomAgent, EpsilonGreedyAgent, UCBAgent
from rl_project.runners.experiment_runner import ExperimentRunner
from rl_project.utils.plotting import (
    plot_cumulative_reward,
    plot_regret,
    plot_action_frequencies,
    plot_ctr_over_time,
)
from rl_project.utils.summary import make_summary_table
from rl_project.utils.config_loader import load_config


def main():
    cfg = load_config("config.yaml")

    env_cfg = cfg["environment"]
    exp_cfg = cfg["experiment"]
    agent_cfg = cfg["agents"]
    plot_cfg = cfg.get("plotting", {})

    probs = env_cfg["probs"]
    n_rounds = exp_cfg["n_rounds"]
    n_seeds = exp_cfg["n_seeds"]
    output_dir = exp_cfg["output_dir"]
    track_actions = exp_cfg.get("track_actions", True)

    env_factory = lambda seed: BernoulliMAB(probs, seed=seed)

    agents = []
    if agent_cfg["random"]["enabled"]:
        agents.append(RandomAgent(n_arms=len(probs), seed=0))
    if agent_cfg["epsilon_greedy"]["enabled"]:
        eps = agent_cfg["epsilon_greedy"]["epsilon"]
        decay = agent_cfg["epsilon_greedy"].get("decay")
        agents.append(EpsilonGreedyAgent(n_arms=len(probs), epsilon=eps, decay=decay, seed=0))
    if agent_cfg["ucb"]["enabled"]:
        c = agent_cfg["ucb"]["c"]
        agents.append(UCBAgent(n_arms=len(probs), c=c, seed=0))

    runner = ExperimentRunner(
        env_factory=env_factory,
        agents=agents,
        n_rounds=n_rounds,
        n_seeds=n_seeds,
        output_dir=output_dir,
        track_actions=track_actions,
    )

    print("Running experiments...")
    dfs = runner.run()

    print("Generating plots...")
    plot_cumulative_reward(dfs, output_path=f"{output_dir}/cumulative_reward.png")
    plot_regret(dfs, output_path=f"{output_dir}/regret.png")
    if track_actions:
        plot_action_frequencies(dfs, n_arms=len(probs), output_path=f"{output_dir}/action_frequencies.png", window=plot_cfg.get("action_freq_window", 50))
    plot_ctr_over_time(dfs, output_path=f"{output_dir}/ctr_over_time.png", window=plot_cfg.get("ctr_window", 50))

    print("\nGenerating summary table...")
    summary = make_summary_table(dfs, n_rounds=n_rounds)
    print(summary.to_markdown(index=False))
    summary.to_csv(f"{output_dir}/summary.csv", index=False)

    print(f"\nDone. Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
