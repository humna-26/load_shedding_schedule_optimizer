# Load-Shedding Schedule Optimizer

Design and Analysis of Algorithms project — Fatima Ali, Adeena Reeham, Humna Tariq.

When there is not enough electricity, a utility switches off some feeders (power lines
serving an area) for a few hours at a time. Given each feeder's hourly load and the hourly
shortfall, this project decides **which feeders to switch off in each hour** so that

1. the shortfall is covered every hour,
2. critical feeders (hospitals etc.) are never cut,
3. no outage lasts more than 2 hours in a row,
4. a feeder gets at least 2 hours of power between outages,
5. no feeder is cut more than 6 hours a day,

while sharing outage hours as **fairly** as possible (lowest Gini coefficient) and cutting
as little extra power as possible:

    score = Gini(outage hours of non-critical feeders) + λ · overshoot / total shortfall

We compare seven solvers: three baselines (static, round-robin, random), a fairness-first
greedy method, an exact ILP (OR-Tools CP-SAT, Gini and range formulations), and local
search (hill climbing and simulated annealing).

**Main result.** With equal time per solver, simulated annealing started from the greedy
plan has the lowest score at every size from 10 to 1,000 feeders (0.0142 at 100 feeders,
against 0.0396 for greedy and 0.0340 for the best ILP). The ILP only helps on very small
grids. Full write-up: [`report/Load-Shedding_Project_Report.docx`](report/Load-Shedding_Project_Report.docx);
slides: [`report/Load-Shedding_Presentation.pptx`](report/Load-Shedding_Presentation.pptx).

## Repository layout

```
loadshed/                 the package
  model.py                Params, Instance, Solution
  generator.py            repeatable synthetic grids + sanity check
  evaluate.py             exact rule checker, Gini, overshoot, score
  run.py                  command-line solver comparison
  solvers/                baselines, greedy, ilp (CP-SAT), local_search, multistart
experiments/              experiment runners, aggregation and plotting
tests/                    pytest suite (231 tests)
dashboard/
  app.py                  Streamlit dashboard
  index.html              standalone browser version (no Python needed)
results_v2/, figures_v2/  FINAL results and figures (test seeds 200-209)
results/                  round-1 runs: source of E2 (ILP hardness), E3 (runtimes),
                          E6b-d and the tuning study (results/tuning.csv)
report/                   project report (Word) and presentation (PowerPoint)
run_dashboard.bat         one-click dashboard launcher for Windows
```

`results/` also contains the round-1 versions of E1, E4, E5 and E6a. These ran before the
ILP fixes and are superseded by `results_v2/`; they are kept only so `results/summary.md`
stays reproducible.

## Setup

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest
```

## Compare solvers from the command line

```bash
python -m loadshed.run --n 50 --D 1 --seed 0 --solvers all
python -m loadshed.run --n 200 --D 7 --seed 1 --solvers greedy,local_search --csv out.csv
```

Solvers: `static`, `round_robin`, `random`, `greedy`, `local_search`, `ilp`, plus the
parallel variants `ilp_range_8w`, `ilp_gini_8w`, `ls_sa_x8`, `ls_hill_x8`, `multistart`.
Time-limited solvers take `--time-limit` (seconds); solver options go through
`--solver-opts`, e.g. `--solvers ilp --solver-opts "fairness=range"`.

## Dashboard

On Windows, double-click `run_dashboard.bat`. Otherwise:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py          # from the repository root
```

Pages: **How it works** (plain-language intro), **Plan** (run any solver, see the outage
board, check the rules, edit a plan by hand), **Compare** (several solvers on one grid),
**About this grid**, and **Project results** (browse the saved results and figures).
`dashboard/index.html` is a self-contained version that opens in any browser.

## Reproduce the experiments

Final runs (writes `results_v2/`; a full run takes hours, `--quick` is a short test run
into `results_v2_quick/`):

```bash
python -m experiments.run_v2 tune-greedy        # tuning study, seeds 0-9 -> results/tuning.csv
python -m experiments.run_v2 tune-ls
python -m experiments.run_v2 all --jobs 4       # E1, E1mc, E4, E5, E6a on seeds 200+
python -m experiments.aggregate results_v2      # -> results_v2/summary.md, tables/
python -m experiments.plot results_v2           # -> figures_v2/
python -m experiments.tuning results            # -> results/tuning_summary.md
```

Round-1 experiments (E2, E3, E6b-d): `python -m experiments.run_experiments e2 e3 e6`, then
`python -m experiments.aggregate results`.

| Experiment | Question | Where |
|---|---|---|
| E1 / E1mc | quality vs grid size, 1 core / 8 cores | `results_v2/` |
| E2 | how fast the ILP becomes hard | `results/` |
| E3 | heuristic runtime scaling | `results/` |
| E4 | fairness over a 7-day horizon | `results_v2/` |
| E5 | burden by feeder class | `results_v2/` |
| E6a | fairness vs overshoot trade-off (λ) | `results_v2/` |
| E6b-d | greedy / annealing setting sensitivity, ILP worker scaling | `results/` |
