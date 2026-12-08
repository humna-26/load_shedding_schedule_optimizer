# Tuning summary (session 6)

Tuning instances: seeds 0..9 at n=50 (10 s) and n=200 (20 s), D=1, lam=1, one thread per job, 11 jobs in parallel. These seeds are tuning-only; reported results use test seeds 200+. Objective = true objective from `evaluate()` (lower is better). Selection rule: lowest mean over the 20 instances; ties 'within noise' (two-sided paired Wilcoxon over the 20 instances, p >= 0.05) go to the simpler / more robust option (cooling='auto' over a fixed schedule; hill over SA). An earlier draft of the tie test (mean paired difference < 1 std of the paired differences) ignored the sample size and would have called hill (worse on 19/20 instances, p=8e-5) a tie; it was replaced before any test seed was run.

Local search was tuned after the greedy defaults had been frozen, because greedy is its initial solution (and the ILP's warm start).

## Greedy (continue_bonus x tiebreak)

| config | runs | feasible_rate | objective (mean ± std, 20 inst.) | mean_n50 | mean_n200 |
|---|---|---|---|---|---|
| greedy[continue_bonus=True,tiebreak=load_asc] | 20 | 1.0000 | 0.0451 ± 0.0363 | 0.0761 | 0.0141 |
| greedy[continue_bonus=False,tiebreak=load_asc] | 20 | 1.0000 | 0.0603 ± 0.0377 | 0.0922 | 0.0285 |
| greedy[continue_bonus=False,tiebreak=load_desc] | 20 | 1.0000 | 0.0622 ± 0.0261 | 0.0776 | 0.0468 |
| greedy[continue_bonus=True,tiebreak=load_desc] | 20 | 1.0000 | 0.0656 ± 0.0367 | 0.0968 | 0.0344 |


**Winner: greedy[continue_bonus=True,tiebreak=load_asc]**


## Local search (mode, accept0, cooling)

`cooling=auto`: budget-aware geometric schedule T0 -> T0·1e-4. Fixed schedule: T *= 0.9995 every 100 iterations (independent of the budget).

| config | runs | feasible_rate | objective (mean ± std, 20 inst.) | mean_n50 | mean_n200 |
|---|---|---|---|---|---|
| ls_sa[accept0=0.1,cooling=0.9995] | 20 | 1.0000 | 0.0113 ± 0.0099 | 0.0187 | 0.0039 |
| ls_sa[accept0=0.05,cooling=0.9995] | 20 | 1.0000 | 0.0127 ± 0.0110 | 0.0217 | 0.0037 |
| ls_sa[accept0=0.1,cooling=auto] | 20 | 1.0000 | 0.0131 ± 0.0109 | 0.0213 | 0.0049 |
| ls_sa[accept0=0.05,cooling=auto] | 20 | 1.0000 | 0.0155 ± 0.0141 | 0.0275 | 0.0035 |
| ls_sa[accept0=0.02,cooling=0.9995] | 20 | 1.0000 | 0.0175 ± 0.0204 | 0.0315 | 0.0036 |
| ls_sa[accept0=0.2,cooling=auto] | 20 | 1.0000 | 0.0186 ± 0.0163 | 0.0280 | 0.0092 |
| ls_sa[accept0=0.2,cooling=0.9995] | 20 | 1.0000 | 0.0197 ± 0.0189 | 0.0305 | 0.0089 |
| ls_sa[accept0=0.02,cooling=auto] | 20 | 1.0000 | 0.0202 ± 0.0229 | 0.0360 | 0.0044 |
| ls_hill | 20 | 1.0000 | 0.0297 ± 0.0229 | 0.0499 | 0.0095 |


Paired hill − chosen SA (ls_sa[accept0=0.1,cooling=auto]): mean +0.0166, std 0.0172, Wilcoxon p=0.00017 over 20 instances.


Cooling: auto vs fixed (paired over the 20 instances, negative = auto better):

| accept0 | fixed | mean(auto - fixed) | std |
|---|---|---|---|
| 0.02 | 0.9995 | 0.0026 | 0.0037 |
| 0.05 | 0.9995 | 0.0028 | 0.0068 |
| 0.1 | 0.9995 | 0.0018 | 0.0040 |
| 0.2 | 0.9995 | -0.0011 | 0.0145 |


**Winner: ls_sa[accept0=0.1,cooling=auto]** — accept0=0.1 (best SA by mean); fixed vs auto cooling: mean -0.0018, Wilcoxon p=0.17 -> within noise, keep the budget-aware cooling='auto'; hill is worse than ls_sa[accept0=0.1,cooling=auto] by +0.0166 on average (Wilcoxon p=0.00017, not a tie) -> mode='sa'.
