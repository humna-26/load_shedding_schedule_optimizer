# Load-Shedding Schedule Optimizer

Design & Analysis of Algorithms project. Given a grid of feeders and an hourly
power shortfall, choose which feeders to switch off in each hour so the
shortfall is covered, operational constraints hold, and outage hours are
distributed as fairly as possible (minimum Gini coefficient).

This repository currently contains the foundation: data model, synthetic
instance generator, feasibility checker / metrics, and the solver interface.
See [CONTEXT.md](CONTEXT.md) for the precise specification.

## Setup

```bash
py -3.12 -m venv .venv            # or: python3 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest            # or just: pytest
```

## Compare solvers (CLI)

```bash
python -m loadshed.run --n 50 --D 1 --seed 0 --solvers all
python -m loadshed.run --n 200 --D 7 --seed 1 --solvers greedy,static --csv results.csv
```

Available solvers: `greedy`, `static`, `round_robin`, `random`, `ilp` (OR-Tools
CP-SAT; 60 s default time limit in the CLI) and `local_search` (simulated
annealing / hill climbing; 10 s by default). Options go through
`--solver-opts`, e.g. `--solvers greedy,ilp --time-limit 30 --solver-opts "fairness=range"`.
Report runs: `python scripts/ilp_report.py`, `python scripts/ls_report.py`.

## Quick example

```python
from loadshed import generate_instance, sanity_check, evaluate, Solution
import numpy as np

inst = generate_instance(50, D=1, seed=0)
print(sanity_check(inst))
sol = Solution(np.zeros((inst.n, inst.H), dtype=bool), solver_name="nothing")
print(evaluate(inst, sol))   # infeasible: coverage violated in every slot
```
