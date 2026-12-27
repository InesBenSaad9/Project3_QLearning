# Task 6: Literature and integration

Merges the work of Tasks 1 to 5, reruns every experiment and assembles the report and the slides.

| File | Content |
|---|---|
| `rerun_all.py` | Trains the 10 configurations of the report again (34 runs) with the Task 3 module |
| `check_results.py` | Compares the rerun with the scores published by Tasks 3, 4 and 5 |
| `robustness_all.py` | 200-seed check of the grid size, α, γ and the number of episodes (compiled copy) |
| `make_figures.py` | Figures of the report built from these results |
| `test_integration.py` | Checks: discretizers of Tasks 2 and 3 agree, update rule, schedule, reproducibility |
| `results/` | `rerun.csv`, `rerun.npz`, `robustness_all.csv` |
