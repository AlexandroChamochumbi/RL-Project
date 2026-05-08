# P1 Technical Report — Adaptive Ad Recommender

**Course**: Reinforcement Learning (2026-I), UTEC  
**Deliverable**: P1 — Tabular Multi-Armed Bandits  

---

## 1. Problem Formulation (MDP)

### 1.1 State Space
The problem is modeled as a **Multi-Armed Bandit (MAB)**, which corresponds to an MDP with a single state (or independent states per round). Formally:

$$\mathcal{S} = \{s_0\}$$

The independence assumption means that the reward distribution for each action does not depend on the current state or previous history. This simplification is justified for P1 because we are evaluating pure exploration-exploitation strategies before introducing context (deferred to P2).

### 1.2 Action Space
The action space is the finite set of available ads (arms):

$$\mathcal{A} = \{0, 1, \dots, K-1\}$$

In our experiments, $K = 5$ with hidden CTRs $[0.10, 0.15, 0.25, 0.35, 0.45]$.

### 1.3 Reward Function
The reward is a binary click signal drawn from a Bernoulli distribution:

$$R_t \sim \text{Bernoulli}(p_{A_t})$$

where $p_a$ is the hidden click-through rate of ad $a$. We assign:
- $R_t = 1$ if the user clicks.
- $R_t = 0$ otherwise.

### 1.4 Transitions
Because the MAB has a single state, transitions are deterministic and trivial:

$$P(s' \mid s, a) = \mathbf{1}\{s' = s_0\}$$

### 1.5 Objective
The agent seeks to maximize the expected cumulative reward over a finite horizon $T$:

$$\max_{\pi} \mathbb{E}\left[\sum_{t=1}^{T} R_t \mid \pi\right]$$

Equivalently, we minimize the **cumulative regret**:

$$\text{Regret}(T) = \sum_{t=1}^{T} \left( p^* - \mathbb{E}[R_t] \right)$$

where $p^* = \max_a p_a$.

---

## 2. Algorithms

### 2.1 Random Baseline
Selects $A_t \sim \text{Uniform}(\mathcal{A})$. This provides a lower bound on performance and serves as a sanity check.

### 2.2 ε-Greedy
Maintains sample-average estimates $Q(a)$ and selects:

$$A_t = \begin{cases}
\text{random action} & \text{with probability } \varepsilon \\
\arg\max_a Q(a) & \text{with probability } 1 - \varepsilon
\end{cases}$$

Ties are broken uniformly at random. Q-values are updated incrementally:

$$Q(A_t) \leftarrow Q(A_t) + \frac{1}{N(A_t)}\left(R_t - Q(A_t)\right)$$

Optional multiplicative decay: $\varepsilon \leftarrow \varepsilon \times \text{decay}$ after each step.

### 2.3 Upper Confidence Bound (UCB1)
Selects the action maximizing:

$$A_t = \arg\max_a \left[ Q(a) + c \sqrt{\frac{\ln t}{N(a)}} \right]$$

where $c$ is the exploration constant. To avoid division by zero, every arm is forced to be pulled exactly once before applying the UCB formula. Ties are broken uniformly at random.

---

## 3. Experimental Setup

- **Environment**: Bernoulli MAB with $K=5$ arms and hidden CTRs $[0.10, 0.15, 0.25, 0.35, 0.45]$.
- **Horizon**: $T = 1000$ rounds.
- **Seeds**: 30 independent random seeds for statistical robustness.
- **Metrics**: per-step reward, cumulative reward, cumulative regret.
- **Code**: modular Python package with unit tests (pytest) and reproducible scripts.

---

## 4. Results

### 4.1 Main Comparison
*(Insert cumulative_reward.png and regret.png here)*

### 4.2 Hyperparameter Sensitivity
*(Insert hyperparam_sensitivity.png here)*

### 4.3 Action Selection Dynamics
*(Insert action_frequencies.png here)*

### 4.4 Summary Table
*(Insert summary.csv or markdown table here)*

---

## 5. Discussion

- **ε-greedy vs. UCB**: which performs better and under what conditions?
- **Exploration-exploitation trade-off**: how does ε affect short-term vs. long-term regret?
- **Non-stationarity**: (if applicable) how do agents adapt when CTRs shift?

---

## 6. Conclusions

Summarize key findings and justify design choices for the oral defense.

---

## References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47(2-3), 235–256.
