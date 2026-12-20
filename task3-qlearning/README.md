# Project 3 — Tabular Q-Learning for MountainCar-v0

## Task 3: Q-Learning Agent

Reference: Chavali et al., IEEE MysuruCon 2022 (DOI: 10.1109/mysurucon55714.2022.9972352)

## Files

- `qagent.py` — Shared Q-Learning module (all team members import from here)
- `Project3_Q_Learning_MountainCar.ipynb` — Full experiment notebook

## Setup

```bash
pip install gymnasium[classic-control] numpy matplotlib pandas
```

## Usage

```python
from qagent import train, evaluate_greedy
import gymnasium as gym

env = gym.make("MountainCar-v0")
Q, rewards = train(env, n_episodes=20000, alpha=0.008, gamma=0.99,
                   eps_start=1.0, eps_min=0.01, eps_decay=0.9999,
                   bins=(12, 12), seed=42, schedule="log", decay=100)
scores = evaluate_greedy(env, Q, bins=(12, 12), n=500, seed=123)
```

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| alpha | 0.008 |
| gamma | 0.99 |
| epsilon_min | 0.01 |
| bins | 12 x 12 |
| episodes | 20k (standard) / 100k (extended) |

## Team

Task 3 — Q-Learning Agent implementation
