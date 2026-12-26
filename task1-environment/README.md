# Task 1: Environment and baseline

Explores MountainCar-v0 and measures agents that do not learn. The random agent is the baseline the Q-Learning agent (Task 3) must beat.

## Run

From the repository root, after `pip install -r requirements.txt`:

```bash
python task1-environment/env_baseline.py   # recomputes results/ and figures/ (about 30 s)
pytest task1-environment                   # 5 checks
jupyter notebook task1-environment/Task1_Environment_Baseline.ipynb
```

## Results

3 × 500 episodes, action seeds and first reset seeds 1042, 1123 and 1007 (the Task 4 evaluation protocol).

| Policy | Mean reward | Success rate | Best position (mean) |
|---|---|---|---|
| **Random (baseline)** | **-200.0** | **0%** | -0.39 |
| Always right | -200.0 | 0% | -0.26 |
| Momentum (hand-written reference) | -119.2 | 100% | 0.53 |

The flag is at 0.5. In a larger simulation, 0 of 100,000 random episodes reached it within 200 steps. Without the limit, the median is 31,326 steps.

## Files

| File | Content |
|---|---|
| `env_baseline.py` | Environment facts, policies, evaluation, full experiment |
| `make_figures.py` | The four figures, in French and English |
| `test_env_baseline.py` | Checks of the environment, the baselines and reproducibility |
| `Task1_Environment_Baseline.ipynb` | Commented notebook, already executed |
| `results/` | Per-episode data, summary, environment facts, state visits |
| `figures/fr`, `figures/en` | Figures for the report and the slides |

## Reuse in Tasks 4 and 5

```python
import env_baseline as eb
env = eb.make_env()
df = eb.evaluate_policy(env, eb.random_policy, n=500, seed=1042)
```

`evaluate_policy(..., seed=s)` starts from the same positions as `evaluate_greedy(..., seed=s)`.
