"""
Non-stationary experiment script.
Tests how agents adapt when the best arm switches mid-experiment.
Run with: python run_nonstationary.py
"""

from rl_project.envs.nonstationary_mab import NonStationaryBernoulliMAB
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
    ns_cfg = cfg["nonstationary"]
    plot_cfg = cfg.get("plotting", {})

    initial_probs = ns_cfg["initial_probs"]
    new_probs = ns_cfg["new_probs"]
    shift_step = ns_cfg["shift_step"]
    n_rounds = ns_cfg["n_rounds"]
    n_seeds = ns_cfg["n_seeds"]
    output_dir = "results/nonstationary"

    env_factory = lambda seed: NonStationaryBernoulliMAB(
        probs=initial_probs,
        shift_step=shift_step,
        new_probs=new_probs,
        seed=seed,
    )

    agents = [
        RandomAgent(n_arms=len(initial_probs), seed=0),
        EpsilonGreedyAgent(n_arms=len(initial_probs), epsilon=0.1, seed=0),
        UCBAgent(n_arms=len(initial_probs), c=1.5, seed=0),
    ]

    runner = ExperimentRunner(
        env_factory=env_factory,
        agents=agents,
        n_rounds=n_rounds,
        n_seeds=n_seeds,
        output_dir=output_dir,
        track_actions=True,
    )

    print("Running non-stationary experiments...")
    dfs = runner.run()

    print("Generating plots...")
    plot_cumulative_reward(dfs, output_path=f"{output_dir}/cumulative_reward.png")
    plot_regret(dfs, output_path=f"{output_dir}/regret.png")
    plot_action_frequencies(dfs, n_arms=len(initial_probs), output_path=f"{output_dir}/action_frequencies.png", window=plot_cfg.get("action_freq_window", 50))
    plot_ctr_over_time(dfs, output_path=f"{output_dir}/ctr_over_time.png", window=plot_cfg.get("ctr_window", 50))

    print("\nGenerating summary table...")
    summary = make_summary_table(dfs, n_rounds=n_rounds)
    print(summary.to_markdown(index=False))
    summary.to_csv(f"{output_dir}/summary.csv", index=False)

    print(f"\nDone. Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
