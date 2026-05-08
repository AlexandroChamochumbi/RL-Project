import numpy as np


class RandomAgent:
    """Baseline agent that selects actions uniformly at random."""

    def __init__(self, n_arms, seed=None):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.name = "Random"

    def select_action(self):
        return int(self.rng.integers(self.n_arms))

    def reset(self):
        pass

    def update(self, action, reward):
        pass


class EpsilonGreedyAgent:
    """ε-greedy bandit agent with optional epsilon decay.

    Parameters
    ----------
    n_arms : int
    epsilon : float
        Initial exploration probability.
    decay : float, optional
        Multiplicative decay applied to epsilon after each step.
    seed : int, optional
    """

    def __init__(self, n_arms, epsilon=0.1, decay=None, seed=None):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.decay = decay
        self.rng = np.random.default_rng(seed)
        self.name = f"EpsilonGreedy(eps={epsilon})"
        self.reset()

    def reset(self):
        self.q_values = np.zeros(self.n_arms, dtype=float)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.t = 0
        self.epsilon = self.initial_epsilon

    def select_action(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        # break ties randomly
        max_q = np.max(self.q_values)
        best = np.where(self.q_values == max_q)[0]
        return int(self.rng.choice(best))

    def update(self, action, reward):
        self.t += 1
        self.counts[action] += 1
        # incremental update
        self.q_values[action] += (reward - self.q_values[action]) / self.counts[action]
        if self.decay is not None:
            self.epsilon *= self.decay


class UCBAgent:
    """Upper Confidence Bound (UCB1) agent.

    Parameters
    ----------
    n_arms : int
    c : float
        Exploration constant.
    seed : int, optional
    """

    def __init__(self, n_arms, c=2.0, seed=None):
        self.n_arms = n_arms
        self.c = c
        self.rng = np.random.default_rng(seed)
        self.name = f"UCB(c={c})"
        self.reset()

    def reset(self):
        self.q_values = np.zeros(self.n_arms, dtype=float)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.t = 0

    def select_action(self):
        self.t += 1
        # force initial exploration of every arm once
        zero_visits = np.where(self.counts == 0)[0]
        if len(zero_visits) > 0:
            return int(self.rng.choice(zero_visits))
        ucb_values = self.q_values + self.c * np.sqrt(np.log(self.t) / self.counts)
        max_ucb = np.max(ucb_values)
        best = np.where(ucb_values == max_ucb)[0]
        return int(self.rng.choice(best))

    def update(self, action, reward):
        self.counts[action] += 1
        self.q_values[action] += (reward - self.q_values[action]) / self.counts[action]
