# RL Project — Adaptive Ad Recommender (P1)

**Course**: Reinforcement Learning (2026-I), UTEC  
**Deliverable**: P1 — Tabular Multi-Armed Bandits  
**Due**: Week 7

---

## Table of Contents

1. [Product Overview](#1-product-overview)
2. [MDP Formulation](#2-mdp-formulation)
3. [Project Structure](#3-project-structure)
4. [Quick Start](#4-quick-start)
5. [Running Experiments](#5-running-experiments)
6. [Interpreting Results](#6-interpreting-results)
7. [Configuration Guide](#7-configuration-guide)
8. [Testing](#8-testing)
9. [Extending the Project](#9-extending-the-project)
10. [Deliverables Checklist](#10-deliverables-checklist)
11. [Troubleshooting](#11-troubleshooting)
12. [References](#12-references)

---

## 1. Product Overview

This project implements an **adaptive ad recommendation system** that learns, through interaction with a simulated environment, which ads to display to users in order to maximize the long-term click-through rate (CTR). The problem is formally modeled as a **Markov Decision Process (MDP)** under uncertainty.

For P1, we focus on **tabular Multi-Armed Bandit (MAB) algorithms**:
- **Upper Confidence Bound (UCB)** — principled exploration via optimism in the face of uncertainty.
- **ε-greedy** — simple but effective exploration via random sampling.
- **Random baseline** — uniform random action selection for comparison.

Deep RL (DQN, PPO, etc.) and Contextual Bandits with neural networks are explicitly deferred to **P2**.

### Success Metrics
- Cumulative reward over the time horizon.
- Cumulative regret compared to the optimal arm in hindsight.
- Convergence speed (how quickly the agent commits to the best arm).
- Statistical robustness across multiple random seeds.

---

## 2. MDP Formulation

### 2.1 State Space
The MAB baseline uses a **single dummy state** (independence assumption):

$$\mathcal{S} = \{s_0\}$$

This means the reward distribution for each action does not depend on the current state or previous history. Contextual states (user profiles, browsing history) will be introduced in P2.

### 2.2 Action Space
The action space is the finite set of available ads (arms):

$$\mathcal{A} = \{0, 1, \dots, K-1\}$$

In the default experiments, $K = 5$ with hidden CTRs:

| Arm | 0 | 1 | 2 | 3 | 4 |
|-----|---|---|---|---|---|
| $p_a$ | 0.10 | 0.15 | 0.25 | 0.35 | **0.45** |

Arm 4 is the optimal arm.

### 2.3 Reward Function
Binary click signal drawn from a Bernoulli distribution:

$$R_t \sim \text{Bernoulli}(p_{A_t})$$

- $R_t = 1$ if the user clicks the ad.
- $R_t = 0$ otherwise.

### 2.4 Transitions
Because the MAB has a single state, transitions are deterministic and trivial:

$$P(s' \mid s, a) = \mathbf{1}\{s' = s_0\}$$

### 2.5 Objective
Maximize expected cumulative reward over horizon $T$:

$$\max_{\pi} \mathbb{E}\left[\sum_{t=1}^{T} R_t \mid \pi\right]$$

Equivalently, minimize **cumulative regret**:

$$\text{Regret}(T) = \sum_{t=1}^{T} \left( p^* - \mathbb{E}[R_t] \right), \quad p^* = \max_a p_a$$

### 2.6 Assumptions
- **Stationarity**: Reward distributions are fixed over time (default). A non-stationary variant is provided as a stretch goal.
- **Independence**: Each round is independent of previous rounds (no Markov state transitions).
- **Known horizon**: The agent knows the total number of rounds $T$.
- **No context**: The agent does not observe user features (deferred to P2).

---

## 3. Project Structure

```
rl-project/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── pytest.ini                    # Test configuration
├── run_experiments.py            # Main experiment script
├── run_hyperparam_sweep.py       # Hyperparameter sensitivity analysis
├── rl_project/                   # Core package
│   ├── __init__.py
│   ├── envs/
│   │   ├── __init__.py
│   │   ├── bernoulli_mab.py      # Stationary Bernoulli MAB environment
│   │   └── nonstationary_mab.py  # Non-stationary variant (stretch goal)
│   ├── agents/
│   │   ├── __init__.py
│   │   └── bandit_agents.py      # Random, ε-greedy, UCB agents
│   ├── runners/
│   │   ├── __init__.py
│   │   └── experiment_runner.py  # Multi-seed experiment orchestration
│   └── utils/
│       ├── __init__.py
│       ├── plotting.py           # Visualization utilities
│       └── summary.py            # Summary table generation
├── tests/
│   └── test_bandits.py           # Unit tests (14 tests)
├── report/
│   └── report.md                 # Technical report scaffold
└── results/                      # Generated outputs (gitignored)
    ├── cumulative_reward.png
    ├── regret.png
    ├── action_frequencies.png
    ├── summary.csv
    ├── Random.csv
    ├── EpsilonGreedy(...).csv
    ├── UCB(...).csv
    └── hyperparam_sweep/         # Hyperparameter sweep outputs
```

---

## 4. Quick Start

### 4.1 Clone and setup

```bash
# Clone the repository
git clone <repo-url>
cd rl-project

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4.2 Run everything with one command

```bash
source venv/bin/activate
python run_experiments.py
```

This will:
1. Run Random, ε-greedy, and UCB agents across 30 seeds.
2. Log per-step rewards, cumulative rewards, and regret to CSV.
3. Generate publication-quality plots in `results/`.
4. Print a summary comparison table.

### 4.3 Expected runtime
- Main experiments (~30 seeds × 1000 rounds × 3 agents): **< 5 seconds** on a modern laptop.
- Hyperparameter sweep (~6 ε-values + 6 c-values × 30 seeds): **< 2 minutes**.

---

## 5. Running Experiments

### 5.1 Main comparison (`run_experiments.py`)

Compares the three agents on the default environment:

```bash
python run_experiments.py
```

**Outputs**:
- `results/cumulative_reward.png` — Mean cumulative reward ± std across seeds.
- `results/regret.png` — Mean cumulative regret ± std across seeds.
- `results/action_frequencies.png` — How arm-selection proportions evolve over time.
- `results/summary.csv` — Final metrics per agent.
- `results/*.csv` — Per-step raw data for each agent.

### 5.2 Hyperparameter sensitivity (`run_hyperparam_sweep.py`)

Systematically tests different values of ε and the UCB constant `c`:

```bash
python run_hyperparam_sweep.py
```

**Swept values**:
- ε-greedy: ε ∈ {0.0, 0.05, 0.1, 0.2, 0.3, 0.5}
- UCB: c ∈ {0.5, 1.0, 1.5, 2.0, 3.0, 5.0}

**Outputs**:
- `results/hyperparam_sweep/hyperparam_sensitivity.png` — Error-bar plot of final cumulative reward vs. hyperparameter value.
- `results/hyperparam_sweep/hyperparam_summary.csv` — Numerical results table.
- `results/hyperparam_sweep/eps_*/` and `results/hyperparam_sweep/c_*/` — Raw CSVs per configuration.

### 5.3 Non-stationary experiments (stretch goal)

The `NonStationaryBernoulliMAB` environment is available but not yet wired to a standalone script. To run non-stationary experiments, create a small script:

```python
from rl_project.envs.nonstationary_mab import NonStationaryBernoulliMAB
from rl_project.agents.bandit_agents import EpsilonGreedyAgent, UCBAgent
from rl_project.runners.experiment_runner import ExperimentRunner

env_factory = lambda seed: NonStationaryBernoulliMAB(
    probs=[0.1, 0.45], shift_step=500, new_probs=[0.45, 0.1], seed=seed
)
agents = [
    EpsilonGreedyAgent(n_arms=2, epsilon=0.1, seed=0),
    UCBAgent(n_arms=2, c=1.5, seed=0),
]
runner = ExperimentRunner(env_factory, agents, n_rounds=1000, n_seeds=30)
dfs = runner.run()
```

This simulates a scenario where the optimal arm switches at step 500, testing the agents' adaptability.

---

## 6. Interpreting Results

### 6.1 Cumulative Reward Plot
- **Y-axis**: Total clicks accumulated up to each time step.
- **Random**: Linear growth with slope ≈ mean(p_a) = 0.26. Expected final reward ≈ 260.
- **ε-greedy / UCB**: Faster growth as they identify the best arm (Arm 4, p=0.45).
- **Confidence bands** (shaded regions): Show variance across seeds. Narrower bands = more stable.

### 6.2 Regret Plot
- **Y-axis**: Cumulative opportunity loss from not always pulling the optimal arm.
- **Random**: Grows linearly at rate ≈ p* - mean(p_a) = 0.45 - 0.26 = 0.19 per step.
- **Good learning algorithms**: Sub-linear regret growth (eventually flattening slope).
- **UCB** theoretically guarantees logarithmic regret; **ε-greedy** has linear regret in the long run unless ε decays to 0.

### 6.3 Action Frequencies Plot
- Shows the **proportion of times each arm is selected** over time (smoothed with a rolling window).
- **Random**: All arms converge to ~20% each.
- **ε-greedy**: The best arm (Arm 4) should rise to ~90% (since ε=0.1 leaves 10% exploration).
- **UCB**: The best arm should also dominate, but the convergence curve may differ due to the confidence-bound mechanism.

### 6.4 Summary Table Example

| Agent | Mean Cum. Reward | Std | Mean Regret | Std |
|-------|-----------------|-----|-------------|-----|
| Random | 260.1 | 12.04 | 189.9 | 12.04 |
| ε-greedy (ε=0.1) | **403.8** | 37.51 | **46.2** | 37.51 |
| UCB (c=1.5) | 361.1 | 18.85 | 88.9 | 18.85 |

### 6.5 Hyperparameter Sensitivity
- **Small ε (0.0)**: Pure exploitation — gets stuck on early lucky arms, high variance.
- **Mid ε (0.1–0.2)**: Good balance. ε=0.2 often performs well in practice.
- **Large ε (0.5)**: Too much exploration — wastes pulls on suboptimal arms.
- **Small c (0.5)**: Less exploration, faster convergence to best arm.
- **Large c (5.0)**: Over-exploration, wastes too many pulls.

---

## 7. Configuration Guide

All experiment parameters are centralized at the top of each script:

### `run_experiments.py`

```python
PROBS = [0.1, 0.15, 0.25, 0.35, 0.45]  # Hidden CTRs per arm
N_ROUNDS = 1000                          # Time horizon
N_SEEDS = 30                             # Independent runs for statistics
```

### `run_hyperparam_sweep.py`

```python
eps_values = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
c_values = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
```

### Agent hyperparameters

```python
# ε-greedy
EpsilonGreedyAgent(n_arms=5, epsilon=0.1, decay=None, seed=0)
# decay: multiplicative factor applied after each step (e.g., 0.995 for slow decay)

# UCB
UCBAgent(n_arms=5, c=1.5, seed=0)
# c: exploration constant. c=√2 is theoretically motivated for bounded rewards.
```

---

## 8. Testing

Run the full test suite:

```bash
source venv/bin/activate
python -m pytest tests/ -v
```

**Coverage** (14 tests):
- Environment reproducibility, reward ranges, invalid actions.
- Non-stationary shift and reset behavior.
- Random agent action distribution.
- ε-greedy tie-breaking, incremental updates, decay schedule.
- UCB forced initial exploration, incremental updates.
- Experiment runner with/without action tracking.
- Summary table generation.

**Add new tests**: Write test classes in `tests/test_bandits.py` following the existing `pytest` conventions.

---

## 9. Extending the Project

### 9.1 Add a new agent
Create a class in `rl_project/agents/bandit_agents.py` with:
- `__init__(self, n_arms, **kwargs)`
- `reset(self)` — reset internal state.
- `select_action(self)` — return an integer in `[0, n_arms)`.
- `update(self, action, reward)` — update estimates after observing reward.
- `name` attribute for labeling plots.

Then add it to `run_experiments.py`:
```python
agents = [..., YourNewAgent(n_arms=len(PROBS), ...)]
```

### 9.2 Add a new environment
Create a class in `rl_project/envs/` with:
- `step(action)` — return a scalar reward.
- `reset(seed)` — reset internal state/RNG.
- `probs` or equivalent attribute for computing regret.

### 9.3 Add new plots
Extend `rl_project/utils/plotting.py` with new functions following the existing pattern (group by step, compute mean/std, plot with `fill_between`).

### 9.4 Jupyter notebook (exploratory analysis)
To create an interactive notebook:
```bash
pip install jupyter
jupyter notebook
```
Import the package modules and experiment interactively:
```python
from rl_project.envs.bernoulli_mab import BernoulliMAB
from rl_project.agents.bandit_agents import UCBAgent

env = BernoulliMAB([0.1, 0.5], seed=1)
agent = UCBAgent(n_arms=2, c=1.0, seed=1)

for t in range(100):
    a = agent.select_action()
    r = env.step(a)
    agent.update(a, r)
    print(f"Step {t}: action={a}, reward={r}, Q={agent.q_values}")
```

---

## 10. Deliverables Checklist

Use this checklist to ensure P1 completeness before submission:

- [x] **MDP formulation** documented (states, actions, rewards, transitions, assumptions).
- [x] **Simulated environment** with configurable reward distributions and seed control.
- [x] **ε-greedy agent** with configurable ε and optional decay.
- [x] **UCB agent** with configurable exploration constant and forced initial exploration.
- [x] **Random baseline** for comparison.
- [x] **Multi-seed experiments** (mean ± std across seeds).
- [x] **Cumulative reward plot** with confidence bands.
- [x] **Regret plot** with confidence bands.
- [x] **Action frequency plot** showing convergence dynamics.
- [x] **Hyperparameter sensitivity analysis** (ε and c sweeps).
- [x] **Summary comparison table** (CSV + markdown).
- [x] **Unit tests** covering environment, agents, runner, and edge cases.
- [x] **`requirements.txt`** with pinned versions.
- [x] **Reproducible scripts** (`run_experiments.py`, `run_hyperparam_sweep.py`).
- [x] **README** with setup, execution, and interpretation instructions.
- [x] **Technical report scaffold** (`report/report.md`).
- [ ] **Technical report (PDF)** — Fill in `report.md` with your team's results and discussion, then convert to PDF.
- [ ] **Oral defense slides** — Prepare slides covering MDP, algorithms, results, and conclusions.
- [ ] **Team rehearsal** — Practice the defense at least once before the official presentation.

---

## 11. Troubleshooting

### `ModuleNotFoundError: No module named 'numpy'`
You are using the system Python instead of the virtual environment. Activate it:
```bash
source venv/bin/activate
```

### Plots not generating / Matplotlib backend issues
If running on a headless server, set the backend before importing matplotlib:
```bash
export MPLBACKEND=Agg
python run_experiments.py
```

### Tests fail with `AssertionError` on random seeds
The tests use fixed seeds for determinism. If you modified agent logic, ensure `reset()` properly reinitializes all state.

### `ImportError: attempted relative import with no known parent package`
Run scripts from the repository root, not from inside the package directories:
```bash
python run_experiments.py        # ✅ correct
cd rl_project && python ...      # ❌ incorrect
```

---

## 12. References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47(2–3), 235–256.
3. PRD: RL Project — Adaptive Ad Recommender, Version 1.0 (2026-I, UTEC).

---

**Team workflow tip**: Use feature branches for each phase (e.g., `git checkout -b feature/hyperparam-sweep`), and keep `main` stable for evaluators. Tag the final P1 submission with `git tag p1-submission`.
