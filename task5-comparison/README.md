# Task 5 — Experiments B: `decay` and ε min (report §7)

Effect of the two exploration parameters, with the Task 3 `train()` function (unmodified).

| File | Content |
|---|---|
| `Task5_Epsilon_Decay.ipynb` | Full analysis, already executed |
| `run_experiments.py` | Trains 3 configurations × 3 seeds, writes `results/runs.*` |
| `make_figures.py` | Writes the figures and the GIF to `figures/` |
| `robustness_check.py` | Same comparison on 200 seeds, writes `results/robustness.csv` |
| `section7.tex` | Text of report §7 |

```bash
pip install "gymnasium[classic-control]" numpy matplotlib pandas pillow numba
python run_experiments.py --workers 2
python robustness_check.py
python make_figures.py
```

## Results

Greedy score (500 episodes, ε = 0), higher is better:

| Configuration | Paper | 3 seeds, 20k episodes | 200 seeds (95 % CI) |
|---|---|---|---|
| Base (decay 100, ε min 0.01) | −108 | −153.0 | −155.4 ± 3.1 |
| decay 10 | −109 | −159.9 | −163.2 ± 2.7 |
| ε min 0.1 | −166 | −154.5 | −157.5 ± 2.2 |
| decay 10 on ε only | – | – | −140.9 ± 3.0 |
| decay 10 on α only | – | – | −161.6 ± 2.5 |

![Learned policy](figures/mountaincar_greedy.gif)
