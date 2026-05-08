import numpy as np


class BernoulliMAB:
    """Multi-Armed Bandit environment with Bernoulli reward distributions.

    Parameters
    ----------
    probs : array-like, shape (n_arms,)
        Hidden click-through rates (probabilities of reward=1) for each arm.
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(self, probs, seed=None):
        self.probs = np.asarray(probs, dtype=float)
        self.n_arms = len(self.probs)
        self.rng = np.random.default_rng(seed)

    def step(self, action):
        """Pull an arm and return a stochastic binary reward.

        Parameters
        ----------
        action : int
            Index of the arm to pull.

        Returns
        -------
        reward : float (0.0 or 1.0)
        """
        if not (0 <= action < self.n_arms):
            raise ValueError(f"Action {action} out of range [0, {self.n_arms}).")
        return float(self.rng.random() < self.probs[action])

    def reset(self, seed=None):
        """Reset the internal RNG (useful between independent runs)."""
        self.rng = np.random.default_rng(seed)
