# Project 3 — Reinforcement Learning: Tabular Q-Learning for MountainCar-v0

**Course:** Machine Learning — ESPRIT 2026-2027
**Reference paper:** Chavali et al., "Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization", IEEE MysuruCon 2022, [DOI 10.1109/mysurucon55714.2022.9972352](https://doi.org/10.1109/mysurucon55714.2022.9972352)

A tabular Q-Learning agent for MountainCar-v0 (Gymnasium), written from scratch, and a check of the paper's results over many random seeds.

![Trained agent](task5-comparison/figures/mountaincar_greedy.gif)

**Deliverables:** [all the code in one notebook](Project3_QLearning_Complete.ipynb) · [report (PDF)](rapport/main.pdf) · [slides (PPTX)](presentation/Project3_QLearning_MountainCar.pptx)

## Main results

Greedy score (500 episodes, ε = 0), higher is better. Average over 200 seeds with a 95% confidence interval.

| Configuration | Paper | Ours |
|---|---|---|
| Random agent (baseline) | – | -200, 0% success |
| **Reference** (α 0.008, γ 0.99, ε min 0.01, decay 100, 12 × 12, 20,000 episodes) | -108 | **-155.4 ± 3.1** |
| α = 0.05 | -164 | -151.9 ± 2.8 |
| γ = 0.55 | -200 | -171.6 ± 2.5 |
| ε min = 0.1 | -166 | -157.5 ± 2.2 |
| decay 10 | -109 | -163.2 ± 2.7 |
| decay 10 on ε only | – | -140.9 ± 3.0 |
| 100,000 episodes | – | -134.6 ± 2.8 |

The agent learns to reach the flag, but the paper's -108 is not a typical score: 7.5% of the seeds pass the -110 threshold with 20,000 episodes, and 21% with 100,000.

## Repository structure

```
<<<<<<< HEAD
├── task1-environment/        # Task 1: environment exploration and baselines
├── task3-qlearning/          # Task 3: Q-Learning agent
│   ├── qagent.py             # Shared Q-Learning module
│   └── Project3_Q_Learning_MountainCar (3).ipynb
├── task2-discretization/     # Task 2: state discretization
├── task4-experiments-alpha-gamma/  # Task 4: alpha and gamma
├── task5-comparison/         # Task 5: epsilon decay, figures, GIF
├── rapport/                  # Report sections (LaTeX)
├── requirements.txt
└── README.md
=======
├── Project3_QLearning_Complete.ipynb  # Code of all the tasks in one file
├── task1-environment/              # Environment exploration and baselines
├── task2-discretization/           # discretize() and grid sizes 8 / 12 / 20
├── task3-qlearning/                # Q-Learning agent
│   ├── qagent.py                   # Module shared by every experiment
│   └── Project3_Q_Learning_MountainCar.ipynb
├── task4-experiments-alpha-gamma/  # Experiments A: α and γ
├── task5-comparison/               # Experiments B: ε and decay, figures, GIF
├── task6-integration/              # Final rerun, checks, 200-seed study, figures
├── rapport/                        # Report (LaTeX): main.tex, sections/, main.pdf
├── presentation/                   # Slides and their generator
└── requirements.txt
>>>>>>> 1d4b99821c50ebeb36e72fcf01a1a7c647a6f24a
```

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                         # 9 checks, a few seconds
```

## Quick start

Open `Project3_QLearning_Complete.ipynb`: it contains Tasks 1 to 6 in order and needs no other code file. To use only the agent:

```python
# Run from the repository root
import sys
sys.path.insert(0, "task3-qlearning")

import gymnasium as gym
from qagent import train, evaluate_greedy

env = gym.make("MountainCar-v0")
Q, rewards = train(env, n_episodes=20000, alpha=0.008, gamma=0.99,
                   eps_start=1.0, eps_min=0.01, eps_decay=0.9999,
                   bins=(12, 12), seed=42, schedule="log", decay=100)
scores = evaluate_greedy(env, Q, bins=(12, 12), n=500, seed=1042)
print(f"Mean greedy score: {sum(scores) / len(scores):.2f}")     # -122.22
```

## Reproduce everything

<<<<<<< HEAD
| Task | Description | Report sections |
|------|-------------|-----------------|
| 1 | Environment and baseline | §3 |
| 2 | Discretization | §4 part 1 |
| 3 | Q-Learning agent | §4 part 2, §5 |
| 4 | Experiments A: α and γ | §6 |
| 5 | Experiments B: ε, decay, plots | §7 |
| 6 | Literature and integration | §1, §2, §8, §9 |
=======
```bash
python task1-environment/env_baseline.py         # baselines, about 30 s
python task6-integration/rerun_all.py            # 34 trainings, about 30 min on 2 cores
python task6-integration/check_results.py        # compares them with the published scores
python task6-integration/robustness_all.py       # 200 seeds: grid, α, γ, episodes
python task5-comparison/robustness_check.py      # 200 seeds: ε, decay
python task6-integration/make_figures.py         # figures of the report
cd rapport && latexmk -pdf main.tex              # report
```
>>>>>>> 1d4b99821c50ebeb36e72fcf01a1a7c647a6f24a

## Task distribution

| Task | Description | Report | Member |
|---|---|---|---|
| 1 | Environment and baseline | §3 | Farouk Kbada |
| 2 | Discretization | §4.1 | Med Aziz Sassi |
| 3 | Q-Learning agent | §4.2, §5 | Ines Ben Saad |
| 4 | Experiments A: α and γ | §6 | Feriel Kouka |
| 5 | Experiments B: ε, decay, plots | §7 | Mohamed Aziz Maghraoui |
| 6 | Literature and integration | §1, §2, §8, §9 | Youssef Slama |

## References

- Chavali et al., IEEE MysuruCon 2022 — DOI: 10.1109/mysurucon55714.2022.9972352
- Gymnasium MountainCar-v0 — https://gymnasium.farama.org/environments/classic_control/mountain_car/
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2018
