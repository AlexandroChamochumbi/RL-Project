import numpy as np


class NonStationaryBernoulliMAB:
    """Non-stationary MAB where reward probabilities can shift at a given step.

    Parameters
    ----------
    probs : array-like, shape (n_arms,)
        Initial click-through rates.
    shift_step : int
        Time step at which probabilities change.
    new_probs : array-like, shape (n_arms,)
        New click-through rates after shift_step.
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(self, probs, shift_step, new_probs, seed=None):
        self.initial_probs = np.asarray(probs, dtype=float)
        self.new_probs = np.asarray(new_probs, dtype=float)
        self.shift_step = shift_step
        self.n_arms = len(self.initial_probs)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.probs = self.initial_probs.copy()

    def step(self, action):
        if not (0 <= action < self.n_arms):
            raise ValueError(f"Action {action} out of range [0, {self.n_arms}).")
        self.step_count += 1
        if self.step_count == self.shift_step:
            self.probs = self.new_probs.copy()
        return float(self.rng.random() < self.probs[action])

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.probs = self.initial_probs.copy()
