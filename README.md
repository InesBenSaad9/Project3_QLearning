# Project 3 — Reinforcement Learning: Tabular Q-Learning for MountainCar-v0

**Course:** Machine Learning — ESPRIT 2024-2025  
**Reference Paper:** Chavali et al., "Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization", IEEE MysuruCon 2022  
**DOI:** 10.1109/mysurucon55714.2022.9972352

## Project Overview

Implementation and analysis of a tabular Q-Learning agent for the MountainCar-v0 environment (Gymnasium). The agent learns to build momentum by swinging back and forth to reach a flag on a hill, using state discretization and epsilon-greedy exploration.

## Repository Structure

```
├── task1-environment/        # Task 1: environment exploration and baselines
├── task3-qlearning/          # Task 3: Q-Learning agent
│   ├── qagent.py             # Shared Q-Learning module
<<<<<<< HEAD
│   └── Project3_Q_Learning_MountainCar (3).ipynb
├── rapport/                  # Report sections (LaTeX)
├── requirements.txt
=======
│   └── Project3_Q_Learning_MountainCar.ipynb
├── task4-visualization/      # Task 4: Visualization & analysis
├── task5-comparison/         # Task 5: Experiments B (decay, ε min), figures, GIF
├── task6-integration/        # Task 6: Report assembly & README
├── rapport/                  # Final report (LaTeX)
├── presentation/             # Slides
>>>>>>> origin/task5-epsilon-decay
└── README.md
```

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Check the installation:

```bash
pytest task1-environment
```

## Baseline (Task 1)

```bash
python task1-environment/env_baseline.py
```

A random agent scores **-200 with 0% success** over 1,500 episodes: it never reaches the flag. Details in [`task1-environment/README.md`](task1-environment/README.md).

## Quick Start

```python
# Run from the repository root
import sys
sys.path.insert(0, "task3-qlearning")

import gymnasium as gym
from qagent import train, evaluate_greedy

env = gym.make("MountainCar-v0")

# Train with logarithmic decay (best schedule)
Q, rewards = train(env, n_episodes=20000, alpha=0.008, gamma=0.99,
                   eps_start=1.0, eps_min=0.01, eps_decay=0.9999,
                   bins=(12, 12), seed=42, schedule="log", decay=100)

# Evaluate
scores = evaluate_greedy(env, Q, bins=(12, 12), n=500, seed=123)
print(f"Mean greedy reward: {sum(scores)/len(scores):.2f}")
```

## Task Distribution

| Task | Description | Report sections |
|------|-------------|-----------------|
<<<<<<< HEAD
| 1 | Environment and baseline | §3 |
| 2 | Discretization | §4 part 1 |
| 3 | Q-Learning agent | §4 part 2, §5 |
| 4 | Experiments A: α and γ | §6 |
| 5 | Experiments B: ε, decay, plots | §7 |
| 6 | Literature and integration | §1, §2, §8, §9 |
=======
| 1 | Environment setup & exploration | §3 |
| 2 | Literature review | §2 |
| 3 | Q-Learning agent implementation | §4.2, §5 |
| 4 | Visualization & result analysis | §6 |
| 5 | Experiments B: effect of decay and ε min | §7 |
| 6 | Integration, intro, conclusion | §1, §8, §9 |
>>>>>>> origin/task5-epsilon-decay

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate (α) | 0.008 |
| Discount factor (γ) | 0.99 |
| Epsilon min | 0.01 |
| Discretization bins | 12 × 12 |
| Training episodes | 20,000 (standard) / 100,000 (extended) |
| Evaluation episodes | 500 per seed |

## References

- Chavali et al., IEEE MysuruCon 2022 — DOI: 10.1109/mysurucon55714.2022.9972352
- Gymnasium MountainCar-v0 — https://gymnasium.farama.org/environments/classic_control/mountain_car/
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2018
