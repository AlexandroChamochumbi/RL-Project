import numpy as np
import pytest

from rl_project.envs.bernoulli_mab import BernoulliMAB
from rl_project.envs.nonstationary_mab import NonStationaryBernoulliMAB
from rl_project.agents.bandit_agents import RandomAgent, EpsilonGreedyAgent, UCBAgent
from rl_project.runners.experiment_runner import ExperimentRunner
from rl_project.utils.summary import make_summary_table


class TestBernoulliMAB:
    def test_reproducibility(self):
        env1 = BernoulliMAB([0.1, 0.5, 0.9], seed=42)
        env2 = BernoulliMAB([0.1, 0.5, 0.9], seed=42)
        for _ in range(100):
            assert env1.step(0) == env2.step(0)

    def test_reward_range(self):
        env = BernoulliMAB([0.5, 0.5])
        for _ in range(50):
            r = env.step(0)
            assert r in (0.0, 1.0)

    def test_invalid_action(self):
        env = BernoulliMAB([0.5])
        with pytest.raises(ValueError):
            env.step(5)


class TestNonStationaryMAB:
    def test_shift(self):
        env = NonStationaryBernoulliMAB(
            probs=[0.1, 0.9], shift_step=5, new_probs=[0.9, 0.1], seed=1
        )
        pre = [env.step(0) for _ in range(4)]
        env.step(0)  # step 5 triggers shift
        post = [env.step(0) for _ in range(100)]
        # After shift, arm 0 should have much higher CTR
        assert np.mean(pre) < np.mean(post)

    def test_reset(self):
        env = NonStationaryBernoulliMAB(
            probs=[0.1, 0.9], shift_step=5, new_probs=[0.9, 0.1], seed=1
        )
        env.step(0)
        env.reset(seed=1)
        assert env.step_count == 0
        assert env.probs[0] == 0.1


class TestRandomAgent:
    def test_select_action(self):
        agent = RandomAgent(n_arms=5, seed=1)
        actions = [agent.select_action() for _ in range(1000)]
        assert all(0 <= a < 5 for a in actions)


class TestEpsilonGreedyAgent:
    def test_tie_breaking(self):
        agent = EpsilonGreedyAgent(n_arms=3, epsilon=0.0, seed=1)
        actions = [agent.select_action() for _ in range(300)]
        assert set(actions) == {0, 1, 2}

    def test_update(self):
        agent = EpsilonGreedyAgent(n_arms=2, epsilon=0.0, seed=1)
        agent.select_action()
        agent.update(0, 1.0)
        assert agent.q_values[0] == 1.0
        agent.update(0, 0.0)
        assert agent.q_values[0] == 0.5

    def test_decay(self):
        agent = EpsilonGreedyAgent(n_arms=2, epsilon=1.0, decay=0.9, seed=1)
        assert agent.epsilon == 1.0
        agent.select_action()
        agent.update(0, 1.0)
        assert agent.epsilon == 0.9


class TestUCBAgent:
    def test_initial_exploration(self):
        agent = UCBAgent(n_arms=3, c=2.0, seed=1)
        pulled = set()
        for _ in range(3):
            a = agent.select_action()
            pulled.add(a)
            agent.update(a, 0.0)
        assert pulled == {0, 1, 2}

    def test_update(self):
        agent = UCBAgent(n_arms=2, c=1.0, seed=1)
        agent.select_action()
        agent.update(0, 1.0)
        assert agent.q_values[0] == 1.0
        agent.update(0, 0.0)
        assert agent.q_values[0] == 0.5


class TestExperimentRunner:
    def test_run(self):
        env_factory = lambda seed: BernoulliMAB([0.1, 0.5], seed=seed)
        agents = [RandomAgent(n_arms=2, seed=0)]
        runner = ExperimentRunner(env_factory, agents, n_rounds=10, n_seeds=2, output_dir="results/test")
        dfs = runner.run()
        assert "Random" in dfs
        assert len(dfs["Random"]) == 20  # 10 rounds * 2 seeds

    def test_track_actions(self):
        env_factory = lambda seed: BernoulliMAB([0.1, 0.5], seed=seed)
        agents = [RandomAgent(n_arms=2, seed=0)]
        runner = ExperimentRunner(env_factory, agents, n_rounds=5, n_seeds=1, output_dir="results/test", track_actions=True)
        dfs = runner.run()
        assert "action" in dfs["Random"].columns


class TestSummary:
    def test_make_summary(self):
        import pandas as pd
        # Build minimal mock DataFrames
        rows = []
        for seed in range(2):
            for step in range(1, 11):
                rows.append({"seed": seed, "step": step, "reward": 0.0, "cum_reward": step * 0.5, "regret": step * 0.1})
        mock_df = pd.DataFrame(rows)
        dfs = {"Random": mock_df, "UCB": mock_df}
        summary = make_summary_table(dfs, n_rounds=10)
        assert "Agent" in summary.columns
        assert "Mean_Cum_Reward" in summary.columns
        assert len(summary) == 2
