import numpy as np
import pandas as pd
from pathlib import Path


class ExperimentRunner:
    """Run bandit experiments across multiple agents and random seeds.

    Parameters
    ----------
    env_factory : callable
        Function that takes a seed and returns an environment instance.
    agents : list
        List of agent instances (must expose ``select_action`` and ``update``).
    n_rounds : int
        Number of time steps per run.
    n_seeds : int
        Number of independent random seeds.
    output_dir : str or Path
        Directory to write CSV logs.
    track_actions : bool
        If True, log action selections per step for frequency analysis.
    """

    def __init__(self, env_factory, agents, n_rounds=1000, n_seeds=30, output_dir="results", track_actions=False):
        self.env_factory = env_factory
        self.agents = agents
        self.n_rounds = n_rounds
        self.n_seeds = n_seeds
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.track_actions = track_actions

    def run(self):
        """Execute all experiments and return aggregated DataFrames.

        Returns
        -------
        dict : {agent_name: DataFrame with columns [seed, step, reward, cum_reward, regret, action (optional)]}
        """
        records = {agent.name: [] for agent in self.agents}

        for seed in range(self.n_seeds):
            env = self.env_factory(seed=seed)
            optimal_reward = np.max(env.probs)

            for agent in self.agents:
                agent.reset()
                if hasattr(agent, "rng"):
                    agent.rng = np.random.default_rng(seed)
                cum_reward = 0.0
                cum_regret = 0.0
                for step in range(self.n_rounds):
                    action = agent.select_action()
                    reward = env.step(action)
                    agent.update(action, reward)
                    cum_reward += reward
                    cum_regret += optimal_reward - reward
                    row = {
                        "seed": seed,
                        "step": step + 1,
                        "reward": reward,
                        "cum_reward": cum_reward,
                        "regret": cum_regret,
                    }
                    if self.track_actions:
                        row["action"] = action
                    records[agent.name].append(row)

        dfs = {name: pd.DataFrame(data) for name, data in records.items()}
        for name, df in dfs.items():
            df.to_csv(self.output_dir / f"{name.replace(' ', '_').replace('=', '')}.csv", index=False)
        return dfs
