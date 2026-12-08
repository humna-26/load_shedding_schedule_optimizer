# Results summary v2 (results_v2)

Session 6 re-run after the methodological fixes: ILP keep_best + hint repair, tuning on dedicated seeds 0-9 with frozen defaults, and an equal-compute comparison. Test seeds: 200..209 (fresh; never used for tuning or inspected before the defaults were frozen). All objectives are the true objective `gini + lam * overshoot / sum(S)` from `evaluate()` (lam = 1 unless stated); quality means and stds are over feasible runs. **1 core**: every solver single-threaded (ILP num_workers=1, one LS run). **8 cores**: ilp_*_8w (num_workers=8) vs ls_*_x8 (8 independent LS runs in 8 processes, best kept), the same wall budget. Budgets: 10 s (n <= 100), 20 s (n = 200), 30 s (n >= 500).

## Unsolved instances

| experiment | n | D | seed |
|---|---|---|---|
| E1 | 10 | 1 | 207 |


## Errors

0 job(s) with status=error.


## Tuning (seeds 0-9, frozen before the test runs)

Full details: results/tuning_summary.md.

Greedy:

| config | runs | feasible_rate | objective (mean ± std, 20 inst.) | mean_n50 | mean_n200 |
|---|---|---|---|---|---|
| greedy[continue_bonus=True,tiebreak=load_asc] | 20 | 1.0000 | 0.0451 ± 0.0363 | 0.0761 | 0.0141 |
| greedy[continue_bonus=False,tiebreak=load_asc] | 20 | 1.0000 | 0.0603 ± 0.0377 | 0.0922 | 0.0285 |
| greedy[continue_bonus=False,tiebreak=load_desc] | 20 | 1.0000 | 0.0622 ± 0.0261 | 0.0776 | 0.0468 |
| greedy[continue_bonus=True,tiebreak=load_desc] | 20 | 1.0000 | 0.0656 ± 0.0367 | 0.0968 | 0.0344 |


Winner: **greedy[continue_bonus=True,tiebreak=load_asc]**.

Local search:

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


Winner: **ls_sa[accept0=0.1,cooling=auto]** — accept0=0.1 (best SA by mean); fixed vs auto cooling: mean -0.0018, Wilcoxon p=0.17 -> within noise, keep the budget-aware cooling='auto'; hill is worse than ls_sa[accept0=0.1,cooling=auto] by +0.0166 on average (Wilcoxon p=0.00017, not a tie) -> mode='sa'.


## E1 — quality vs size, 1 core (D=1)

`ilp_source`: how many ILP runs returned CP-SAT's own schedule (strictly better than the greedy warm start) and how many times CP-SAT improved on it.


### n = 10

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 9 | 1.00 | 0.6540 ± 0.1552 | 0.2387 | 54.5890 | 0.0065 |  |
| round_robin | 9 | 1.00 | 0.5241 ± 0.1220 | 0.0080 | 68.5572 | 0.0107 |  |
| random | 9 | 0.89 | 0.5593 ± 0.0946 | 0.0268 | 69.0988 | 0.0395 |  |
| greedy | 9 | 1.00 | 0.3629 ± 0.1035 | 0.0333 | 44.1951 | 0.0165 |  |
| ls_hill | 9 | 1.00 | 0.3133 ± 0.0995 | 0.0293 | 37.6710 | 10.0245 |  |
| ls_sa | 9 | 1.00 | 0.2399 ± 0.0647 | 0.0201 | 28.8705 | 10.0352 |  |
| ilp_gini | 9 | 1.00 | 0.2581 ± 0.0601 | 0.0505 | 27.5549 | 10.0122 | cpsat 8/9, improved 8/9 |
| ilp_range | 9 | 1.00 | 0.2919 ± 0.0954 | 0.0297 | 34.1902 | 10.0143 | cpsat 7/9, improved 7/9 |


### n = 20

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6832 ± 0.1265 | 0.4245 | 72.1718 | 0.0069 |  |
| round_robin | 10 | 1.00 | 0.3479 ± 0.0645 | 0.0275 | 88.8001 | 0.0087 |  |
| random | 10 | 1.00 | 0.4098 ± 0.0454 | 0.1045 | 84.0385 | 0.0074 |  |
| greedy | 10 | 1.00 | 0.1689 ± 0.0373 | 0.0314 | 36.9926 | 0.0238 |  |
| ls_hill | 10 | 1.00 | 0.1378 ± 0.0412 | 0.0333 | 28.3921 | 10.0283 |  |
| ls_sa | 10 | 1.00 | 0.0793 ± 0.0345 | 0.0194 | 16.4414 | 10.0396 |  |
| ilp_gini | 10 | 1.00 | 0.1406 ± 0.0192 | 0.0502 | 25.2713 | 10.0227 | cpsat 5/10, improved 5/10 |
| ilp_range | 10 | 1.00 | 0.1527 ± 0.0272 | 0.0518 | 27.7367 | 10.0248 | cpsat 6/10, improved 6/10 |


### n = 50

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6993 ± 0.0454 | 0.5950 | 68.6441 | 0.0046 |  |
| round_robin | 10 | 1.00 | 0.1751 ± 0.0395 | 0.0443 | 84.9169 | 0.0074 |  |
| random | 10 | 1.00 | 0.2732 ± 0.0432 | 0.1577 | 75.6301 | 0.0063 |  |
| greedy | 10 | 1.00 | 0.0629 ± 0.0231 | 0.0226 | 26.0936 | 0.0252 |  |
| ls_hill | 10 | 1.00 | 0.0503 ± 0.0235 | 0.0227 | 17.8032 | 10.0482 |  |
| ls_sa | 10 | 1.00 | 0.0267 ± 0.0135 | 0.0063 | 13.4643 | 10.0549 |  |
| ilp_gini | 10 | 1.00 | 0.0629 ± 0.0231 | 0.0226 | 26.0936 | 10.0702 | cpsat 0/10, improved 0/10 |
| ilp_range | 10 | 1.00 | 0.0574 ± 0.0238 | 0.0189 | 24.9492 | 10.0485 | cpsat 2/10, improved 2/10 |


### n = 100

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6628 ± 0.0557 | 0.6102 | 67.0278 | 0.0044 |  |
| round_robin | 10 | 1.00 | 0.0930 ± 0.0194 | 0.0311 | 78.0670 | 0.0069 |  |
| random | 10 | 1.00 | 0.2416 ± 0.0246 | 0.1804 | 78.1745 | 0.0068 |  |
| greedy | 10 | 1.00 | 0.0396 ± 0.0182 | 0.0184 | 27.0481 | 0.0270 |  |
| ls_hill | 10 | 1.00 | 0.0302 ± 0.0149 | 0.0183 | 15.4404 | 10.0729 |  |
| ls_sa | 10 | 1.00 | 0.0142 ± 0.0098 | 0.0063 | 10.3533 | 10.0823 |  |
| ilp_gini | 10 | 1.00 | 0.0396 ± 0.0182 | 0.0184 | 27.0481 | 9.6983 | cpsat 0/10, improved 0/10 |
| ilp_range | 10 | 1.00 | 0.0340 ± 0.0159 | 0.0117 | 28.1095 | 10.0665 | cpsat 5/10, improved 5/10 |


### n = 200

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6621 ± 0.0192 | 0.6332 | 71.0977 | 0.0050 |  |
| round_robin | 10 | 1.00 | 0.0442 ± 0.0076 | 0.0149 | 71.9079 | 0.0068 |  |
| random | 10 | 1.00 | 0.2137 ± 0.0152 | 0.1843 | 73.0341 | 0.0053 |  |
| greedy | 10 | 1.00 | 0.0151 ± 0.0038 | 0.0054 | 24.1634 | 0.0407 |  |
| ls_hill | 10 | 1.00 | 0.0109 ± 0.0021 | 0.0055 | 13.0437 | 20.1258 |  |
| ls_sa | 10 | 1.00 | 0.0058 ± 0.0041 | 0.0035 | 5.7603 | 20.1260 |  |
| ilp_gini | 10 | 1.00 | 0.0151 ± 0.0038 | 0.0054 | 24.1634 | 20.4028 | cpsat 0/10, improved 0/10 |
| ilp_range | 10 | 1.00 | 0.0151 ± 0.0038 | 0.0054 | 24.1634 | 20.1352 | cpsat 0/10, improved 0/10 |


### n = 500

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 5 | 1.00 | 0.6597 ± 0.0201 | 0.6477 | 74.8435 | 0.0065 |  |
| round_robin | 5 | 1.00 | 0.0290 ± 0.0096 | 0.0163 | 78.4156 | 0.0076 |  |
| random | 5 | 1.00 | 0.2004 ± 0.0061 | 0.1877 | 78.6313 | 0.0078 |  |
| greedy | 5 | 1.00 | 0.0082 ± 0.0048 | 0.0056 | 16.1078 | 0.0772 |  |
| ls_hill | 5 | 1.00 | 0.0070 ± 0.0043 | 0.0056 | 8.4830 | 30.2851 |  |
| ls_sa | 5 | 1.00 | 0.0037 ± 0.0035 | 0.0027 | 6.1081 | 30.2731 |  |
| ilp_range | 5 | 1.00 | 0.0082 ± 0.0048 | 0.0056 | 16.1078 | 20.8947 | cpsat 0/5, improved 0/5 |


### n = 1000

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| static | 5 | 1.00 | 0.6518 ± 0.0127 | 0.6464 | 65.7169 | 0.0078 |  |
| round_robin | 5 | 1.00 | 0.0168 ± 0.0072 | 0.0112 | 68.2512 | 0.0143 |  |
| random | 5 | 1.00 | 0.2005 ± 0.0087 | 0.1945 | 73.6135 | 0.0098 |  |
| greedy | 5 | 1.00 | 0.0057 ± 0.0043 | 0.0041 | 19.9919 | 0.1682 |  |
| ls_hill | 5 | 1.00 | 0.0051 ± 0.0038 | 0.0041 | 12.7372 | 30.6105 |  |
| ls_sa | 5 | 1.00 | 0.0026 ± 0.0006 | 0.0024 | 2.7208 | 30.5775 |  |
| ilp_range | 5 | 1.00 | 0.0057 ± 0.0043 | 0.0041 | 19.9919 | 30.6194 | cpsat 0/5, improved 0/5 |


### Paired comparisons, 1 core

`first_wins` = fraction of instances where the first has a strictly lower objective (infeasible = +inf); `mean_diff` = mean(first − second) over instances where both are feasible (negative: first better); two-sided Wilcoxon signed-rank on the same pairs (skipped below 5 pairs). `ilp_best` = per-instance best of ilp_gini and ilp_range (generous to the ILP). All solvers here are single-threaded, so ILP vs LS is a fair pair.

| n | pair | instances | both_feasible | first_wins | mean_diff | wilcoxon_p |
|---|---|---|---|---|---|---|
| 10 | ls_sa vs greedy | 9 | 9 | 1.00 | -0.1230 | 0.00391 |
| 10 | ls_hill vs greedy | 9 | 9 | 1.00 | -0.0496 | 0.00391 |
| 10 | ilp_best vs greedy | 9 | 9 | 0.89 | -0.1114 | 0.00781 |
| 10 | ls_sa vs ilp_best | 9 | 9 | 0.56 | -0.0117 | 0.57 |
| 10 | ls_hill vs ilp_best | 9 | 9 | 0.11 | 0.0618 | 0.0117 |
| 10 | ls_hill vs ls_sa | 9 | 9 | 0.00 | 0.0734 | 0.00391 |
| 20 | ls_sa vs greedy | 10 | 10 | 1.00 | -0.0896 | 0.00195 |
| 20 | ls_hill vs greedy | 10 | 10 | 0.90 | -0.0311 | 0.00391 |
| 20 | ilp_best vs greedy | 10 | 10 | 0.60 | -0.0289 | 0.0312 |
| 20 | ls_sa vs ilp_best | 10 | 10 | 1.00 | -0.0607 | 0.00195 |
| 20 | ls_hill vs ilp_best | 10 | 10 | 0.50 | -0.0022 | 0.846 |
| 20 | ls_hill vs ls_sa | 10 | 10 | 0.00 | 0.0585 | 0.00195 |
| 50 | ls_sa vs greedy | 10 | 10 | 0.70 | -0.0362 | 0.0156 |
| 50 | ls_hill vs greedy | 10 | 10 | 0.80 | -0.0125 | 0.00781 |
| 50 | ilp_best vs greedy | 10 | 10 | 0.20 | -0.0054 | 0.5 |
| 50 | ls_sa vs ilp_best | 10 | 10 | 0.70 | -0.0307 | 0.0156 |
| 50 | ls_hill vs ilp_best | 10 | 10 | 0.60 | -0.0071 | 0.25 |
| 50 | ls_hill vs ls_sa | 10 | 10 | 0.10 | 0.0236 | 0.0156 |
| 100 | ls_sa vs greedy | 10 | 10 | 0.80 | -0.0254 | 0.00781 |
| 100 | ls_hill vs greedy | 10 | 10 | 0.90 | -0.0094 | 0.00391 |
| 100 | ilp_best vs greedy | 10 | 10 | 0.50 | -0.0056 | 0.0625 |
| 100 | ls_sa vs ilp_best | 10 | 10 | 0.80 | -0.0198 | 0.0273 |
| 100 | ls_hill vs ilp_best | 10 | 10 | 0.70 | -0.0038 | 0.301 |
| 100 | ls_hill vs ls_sa | 10 | 10 | 0.10 | 0.0159 | 0.00781 |
| 200 | ls_sa vs greedy | 10 | 10 | 0.90 | -0.0094 | 0.00391 |
| 200 | ls_hill vs greedy | 10 | 10 | 0.90 | -0.0043 | 0.00391 |
| 200 | ilp_best vs greedy | 10 | 10 | 0.00 | 0.0000 | 1 (all ties) |
| 200 | ls_sa vs ilp_best | 10 | 10 | 0.90 | -0.0094 | 0.00391 |
| 200 | ls_hill vs ilp_best | 10 | 10 | 0.90 | -0.0043 | 0.00391 |
| 200 | ls_hill vs ls_sa | 10 | 10 | 0.10 | 0.0051 | 0.0273 |
| 500 | ls_sa vs greedy | 5 | 5 | 0.80 | -0.0045 | 0.125 |
| 500 | ls_hill vs greedy | 5 | 5 | 1.00 | -0.0013 | 0.0625 |
| 500 | ilp_best vs greedy | 5 | 5 | 0.00 | 0.0000 | 1 (all ties) |
| 500 | ls_sa vs ilp_best | 5 | 5 | 0.80 | -0.0045 | 0.125 |
| 500 | ls_hill vs ilp_best | 5 | 5 | 1.00 | -0.0013 | 0.0625 |
| 500 | ls_hill vs ls_sa | 5 | 5 | 0.20 | 0.0033 | 0.125 |
| 1000 | ls_sa vs greedy | 5 | 5 | 1.00 | -0.0031 | 0.0625 |
| 1000 | ls_hill vs greedy | 5 | 5 | 1.00 | -0.0006 | 0.0625 |
| 1000 | ilp_best vs greedy | 5 | 5 | 0.00 | 0.0000 | 1 (all ties) |
| 1000 | ls_sa vs ilp_best | 5 | 5 | 1.00 | -0.0031 | 0.0625 |
| 1000 | ls_hill vs ilp_best | 5 | 5 | 1.00 | -0.0006 | 0.0625 |
| 1000 | ls_hill vs ls_sa | 5 | 5 | 0.20 | 0.0025 | 0.188 |


### Best solver by n, 1 core

| n | best (100% feasible) | mean objective | best (any) | mean objective (feasible runs) |
|---|---|---|---|---|
| 10 | ls_sa | 0.2399 | ls_sa | 0.2399 |
| 20 | ls_sa | 0.0793 | ls_sa | 0.0793 |
| 50 | ls_sa | 0.0267 | ls_sa | 0.0267 |
| 100 | ls_sa | 0.0142 | ls_sa | 0.0142 |
| 200 | ls_sa | 0.0058 | ls_sa | 0.0058 |
| 500 | ls_sa | 0.0037 | ls_sa | 0.0037 |
| 1000 | ls_sa | 0.0026 | ls_sa | 0.0026 |


## E1mc — quality vs size, 8 cores (equal compute)


### n = 20

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| ls_hill_x8 | 5 | 1.00 | 0.1198 ± 0.0294 | 0.0412 | 21.0256 | 9.9512 |  |
| ls_sa_x8 | 5 | 1.00 | 0.0596 ± 0.0326 | 0.0122 | 12.9424 | 9.9291 |  |
| ilp_gini_8w | 5 | 1.00 | 0.0654 ± 0.0259 | 0.0312 | 9.1652 | 10.0792 | cpsat 5/5, improved 5/5 |
| ilp_range_8w | 5 | 1.00 | 0.0560 ± 0.0365 | 0.0067 | 12.9378 | 10.0872 | cpsat 5/5, improved 5/5 |


### n = 50

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| ls_hill_x8 | 5 | 1.00 | 0.0480 ± 0.0218 | 0.0284 | 13.3278 | 10.0701 |  |
| ls_sa_x8 | 5 | 1.00 | 0.0149 ± 0.0073 | 0.0031 | 8.0351 | 9.9411 |  |
| ilp_gini_8w | 5 | 1.00 | 0.0317 ± 0.0238 | 0.0227 | 6.2948 | 10.1072 | cpsat 5/5, improved 5/5 |
| ilp_range_8w | 5 | 1.00 | 0.0214 ± 0.0236 | 0.0167 | 3.3142 | 10.0803 | cpsat 5/5, improved 5/5 |


### n = 100

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| ls_hill_x8 | 5 | 1.00 | 0.0268 ± 0.0152 | 0.0139 | 17.5306 | 10.2337 |  |
| ls_sa_x8 | 5 | 1.00 | 0.0119 ± 0.0096 | 0.0076 | 5.7084 | 9.9825 |  |
| ilp_gini_8w | 5 | 1.00 | 0.0187 ± 0.0209 | 0.0107 | 10.7780 | 10.2344 | cpsat 5/5, improved 5/5 |
| ilp_range_8w | 5 | 1.00 | 0.0261 ± 0.0246 | 0.0114 | 19.8497 | 10.1459 | cpsat 2/5, improved 2/5 |


### n = 200

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| ls_hill_x8 | 5 | 1.00 | 0.0094 ± 0.0019 | 0.0050 | 11.0533 | 20.4233 |  |
| ls_sa_x8 | 5 | 1.00 | 0.0040 ± 0.0027 | 0.0024 | 3.9692 | 20.4556 |  |
| ilp_gini_8w | 5 | 1.00 | 0.0128 ± 0.0067 | 0.0037 | 23.6541 | 20.5732 | cpsat 2/5, improved 2/5 |
| ilp_range_8w | 5 | 1.00 | 0.0102 ± 0.0050 | 0.0042 | 15.1206 | 21.4998 | cpsat 2/5, improved 2/5 |


### n = 500

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|
| ls_hill_x8 | 5 | 1.00 | 0.0068 ± 0.0044 | 0.0056 | 7.4741 | 30.5342 |  |
| ls_sa_x8 | 5 | 1.00 | 0.0043 ± 0.0028 | 0.0037 | 3.5346 | 30.4663 |  |
| ilp_range_8w | 5 | 1.00 | 0.0082 ± 0.0048 | 0.0056 | 16.1078 | 30.5725 | cpsat 0/5, improved 0/5 |


### Paired comparisons, 8 cores

Same conventions; `ilp_best_8w` = per-instance best of ilp_gini_8w and ilp_range_8w. Best 1-core LS vs best 8-core ILP is not a fair pair and is not computed.

| n | pair | instances | both_feasible | first_wins | mean_diff | wilcoxon_p |
|---|---|---|---|---|---|---|
| 20 | ls_sa_x8 vs ilp_best_8w | 5 | 5 | 0.20 | 0.0071 | 0.625 |
| 20 | ls_hill_x8 vs ilp_best_8w | 5 | 5 | 0.00 | 0.0673 | 0.0625 |
| 20 | ls_hill_x8 vs ls_sa_x8 | 5 | 5 | 0.00 | 0.0603 | 0.0625 |
| 50 | ls_sa_x8 vs ilp_best_8w | 5 | 5 | 0.40 | -0.0055 | 0.812 |
| 50 | ls_hill_x8 vs ilp_best_8w | 5 | 5 | 0.00 | 0.0276 | 0.0625 |
| 50 | ls_hill_x8 vs ls_sa_x8 | 5 | 5 | 0.00 | 0.0331 | 0.0625 |
| 100 | ls_sa_x8 vs ilp_best_8w | 5 | 5 | 0.40 | -0.0060 | 0.812 |
| 100 | ls_hill_x8 vs ilp_best_8w | 5 | 5 | 0.20 | 0.0089 | 0.125 |
| 100 | ls_hill_x8 vs ls_sa_x8 | 5 | 5 | 0.00 | 0.0149 | 0.0625 |
| 200 | ls_sa_x8 vs ilp_best_8w | 5 | 5 | 0.80 | -0.0043 | 0.188 |
| 200 | ls_hill_x8 vs ilp_best_8w | 5 | 5 | 0.60 | 0.0011 | 1 |
| 200 | ls_hill_x8 vs ls_sa_x8 | 5 | 5 | 0.00 | 0.0054 | 0.0625 |
| 500 | ls_sa_x8 vs ilp_best_8w | 5 | 5 | 1.00 | -0.0039 | 0.0625 |
| 500 | ls_hill_x8 vs ilp_best_8w | 5 | 5 | 1.00 | -0.0014 | 0.0625 |
| 500 | ls_hill_x8 vs ls_sa_x8 | 5 | 5 | 0.40 | 0.0025 | 0.438 |


### Same solver, 1 core vs 8 cores (descriptive; seeds 200-204)

| n | solver | 1 core | 8 cores | ratio 8c/1c |
|---|---|---|---|---|
| 20 | ls_sa | 0.0753 | 0.0596 | 0.7909 |
| 20 | ls_hill | 0.1372 | 0.1198 | 0.8734 |
| 20 | ilp_range | 0.1471 | 0.0560 | 0.3804 |
| 20 | ilp_gini | 0.1418 | 0.0654 | 0.4611 |
| 50 | ls_sa | 0.0231 | 0.0149 | 0.6445 |
| 50 | ls_hill | 0.0509 | 0.0480 | 0.9419 |
| 50 | ilp_range | 0.0629 | 0.0214 | 0.3398 |
| 50 | ilp_gini | 0.0693 | 0.0317 | 0.4567 |
| 100 | ls_sa | 0.0169 | 0.0119 | 0.7047 |
| 100 | ls_hill | 0.0286 | 0.0268 | 0.9372 |
| 100 | ilp_range | 0.0281 | 0.0261 | 0.9290 |
| 100 | ilp_gini | 0.0351 | 0.0187 | 0.5338 |
| 200 | ls_sa | 0.0052 | 0.0040 | 0.7617 |
| 200 | ls_hill | 0.0099 | 0.0094 | 0.9446 |
| 200 | ilp_range | 0.0148 | 0.0102 | 0.6911 |
| 200 | ilp_gini | 0.0148 | 0.0128 | 0.8688 |
| 500 | ls_sa | 0.0037 | 0.0043 | 1.1735 |
| 500 | ls_hill | 0.0070 | 0.0068 | 0.9763 |
| 500 | ilp_range | 0.0082 | 0.0082 | 1.0000 |


## E4 — fairness over the week (n=100, D=7)

Gini of cumulative shed hours through the end of each day (mean over seeds). `interim max` = max over days of the Gini of that day's own shed hours (per run, then mean over seeds): how unfair a single day can be.

| day | static | round_robin | greedy | ls_sa | ilp_range_8w |
|---|---|---|---|---|---|
| 1 | 0.6280 | 0.0281 | 0.0140 | 0.1427 | 0.0402 |
| 2 | 0.6246 | 0.0234 | 0.0033 | 0.0919 | 0.0192 |
| 3 | 0.6234 | 0.0145 | 0.0088 | 0.0684 | 0.0215 |
| 4 | 0.6220 | 0.0096 | 0.0071 | 0.0515 | 0.0140 |
| 5 | 0.6221 | 0.0093 | 0.0081 | 0.0385 | 0.0126 |
| 6 | 0.6215 | 0.0083 | 0.0046 | 0.0246 | 0.0079 |
| 7 | 0.6212 | 0.0059 | 0.0059 | 0.0024 | 0.0059 |
| interim max (per-day Gini) | 0.6326 | 0.0483 | 0.0431 | 0.1586 | 0.0667 |
| interim mean (per-day Gini) | 0.6214 | 0.0319 | 0.0257 | 0.1419 | 0.0504 |


Weighted Gini of cumulative hours:

| day | static | round_robin | greedy | ls_sa | ilp_range_8w |
|---|---|---|---|---|---|
| 1 | 0.3070 | 0.0321 | 0.0175 | 0.1288 | 0.0405 |
| 2 | 0.3032 | 0.0237 | 0.0079 | 0.0862 | 0.0219 |
| 3 | 0.3024 | 0.0144 | 0.0123 | 0.0665 | 0.0249 |
| 4 | 0.3010 | 0.0104 | 0.0086 | 0.0519 | 0.0155 |
| 5 | 0.3009 | 0.0095 | 0.0082 | 0.0400 | 0.0123 |
| 6 | 0.3004 | 0.0080 | 0.0057 | 0.0263 | 0.0092 |
| 7 | 0.3000 | 0.0059 | 0.0063 | 0.0054 | 0.0064 |


E4 run quality:

| n | solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s | ilp_source |
|---|---|---|---|---|---|---|---|---|
| 100 | static | 5 | 1.00 | 0.6753 ± 0.0667 | 0.6212 | 511.3030 | 0.0314 |  |
| 100 | round_robin | 5 | 1.00 | 0.0690 ± 0.0079 | 0.0059 | 594.1393 | 0.0425 |  |
| 100 | greedy | 5 | 1.00 | 0.0268 ± 0.0055 | 0.0059 | 196.9120 | 0.1768 |  |
| 100 | ls_sa | 5 | 1.00 | 0.0098 ± 0.0023 | 0.0024 | 69.9531 | 20.2164 |  |
| 100 | ilp_range_8w | 5 | 1.00 | 0.0266 ± 0.0053 | 0.0059 | 195.8575 | 20.3930 | cpsat 1/5, improved 1/5 |


## E5 — who bears the burden (D=1, mean over seeds)

Asserted: no critical feeder is shed in any saved schedule (critical rows are 0 for every solver and omitted below; they are in the CSV).

| n | solver | class | mean_shed_h | mwh_per_1000_consumers |
|---|---|---|---|---|
| 50 | static | industrial | 3.160 | 5.796 |
| 50 | static | residential | 2.250 | 5.186 |
| 50 | round_robin | industrial | 4.440 | 5.358 |
| 50 | round_robin | residential | 4.494 | 5.498 |
| 50 | random | industrial | 4.760 | 5.441 |
| 50 | random | residential | 4.456 | 5.342 |
| 50 | greedy | industrial | 4.100 | 4.868 |
| 50 | greedy | residential | 4.194 | 5.076 |
| 50 | ls_hill | industrial | 4.180 | 4.919 |
| 50 | ls_hill | residential | 4.172 | 4.953 |
| 50 | ls_sa | industrial | 4.020 | 4.923 |
| 50 | ls_sa | residential | 4.022 | 4.918 |
| 50 | ilp_gini_8w | industrial | 4.100 | 4.826 |
| 50 | ilp_gini_8w | residential | 4.189 | 4.940 |
| 50 | ilp_range_8w | industrial | 4.120 | 4.898 |
| 50 | ilp_range_8w | residential | 4.122 | 4.908 |
| 200 | static | industrial | 2.530 | 5.196 |
| 200 | static | residential | 2.074 | 4.939 |
| 200 | round_robin | industrial | 4.030 | 4.964 |
| 200 | round_robin | residential | 4.032 | 5.001 |
| 200 | random | industrial | 4.240 | 5.226 |
| 200 | random | residential | 4.076 | 4.963 |
| 200 | greedy | industrial | 4.000 | 4.993 |
| 200 | greedy | residential | 4.006 | 4.884 |
| 200 | ls_hill | industrial | 4.020 | 5.015 |
| 200 | ls_hill | residential | 3.999 | 4.848 |
| 200 | ls_sa | industrial | 3.990 | 4.917 |
| 200 | ls_sa | residential | 3.990 | 4.850 |
| 200 | ilp_gini_8w | industrial | 4.000 | 4.984 |
| 200 | ilp_gini_8w | residential | 4.004 | 4.880 |
| 200 | ilp_range_8w | industrial | 4.000 | 4.993 |
| 200 | ilp_range_8w | residential | 4.006 | 4.884 |


## E6a — lambda trade-off (Pareto)

Objective uses each run's own lam; baselines are lam-independent (lam=1).

| n | solver | lam | feasible_rate | gini | overshoot_mw | objective |
|---|---|---|---|---|---|---|
| 50 | static | 1.0000 | 1.0000 | 0.5906 | 75.7464 | 0.7006 |
| 50 | round_robin | 1.0000 | 1.0000 | 0.0478 | 89.0132 | 0.1784 |
| 50 | random | 1.0000 | 1.0000 | 0.1540 | 73.6561 | 0.2602 |
| 50 | greedy | 0.1000 | 1.0000 | 0.0284 | 27.8525 | 0.0325 |
| 50 | greedy | 0.3000 | 1.0000 | 0.0284 | 27.8525 | 0.0407 |
| 50 | greedy | 1.0000 | 1.0000 | 0.0284 | 27.8525 | 0.0693 |
| 50 | greedy | 3.0000 | 1.0000 | 0.0284 | 27.8525 | 0.1511 |
| 50 | greedy | 10.0000 | 1.0000 | 0.0284 | 27.8525 | 0.4375 |
| 50 | ls_sa | 0.1000 | 1.0000 | 0.0072 | 14.3126 | 0.0093 |
| 50 | ls_sa | 0.3000 | 1.0000 | 0.0063 | 14.0441 | 0.0126 |
| 50 | ls_sa | 1.0000 | 1.0000 | 0.0042 | 11.0129 | 0.0204 |
| 50 | ls_sa | 3.0000 | 1.0000 | 0.0144 | 5.3830 | 0.0378 |
| 50 | ls_sa | 10.0000 | 1.0000 | 0.0305 | 3.6184 | 0.0830 |
| 50 | ilp_range_8w | 0.1000 | 1.0000 | 0.0000 | 58.3671 | 0.0087 |
| 50 | ilp_range_8w | 0.3000 | 1.0000 | 0.0000 | 32.5273 | 0.0138 |
| 50 | ilp_range_8w | 1.0000 | 1.0000 | 0.0175 | 6.8094 | 0.0276 |
| 50 | ilp_range_8w | 3.0000 | 1.0000 | 0.0095 | 7.0437 | 0.0421 |
| 50 | ilp_range_8w | 10.0000 | 1.0000 | 0.0282 | 9.1151 | 0.1632 |
| 200 | static | 1.0000 | 1.0000 | 0.6362 | 71.2479 | 0.6643 |
| 200 | round_robin | 1.0000 | 1.0000 | 0.0161 | 71.1929 | 0.0442 |
| 200 | random | 1.0000 | 1.0000 | 0.1856 | 79.9131 | 0.2170 |
| 200 | greedy | 0.1000 | 1.0000 | 0.0048 | 25.5612 | 0.0058 |
| 200 | greedy | 0.3000 | 1.0000 | 0.0048 | 25.5612 | 0.0078 |
| 200 | greedy | 1.0000 | 1.0000 | 0.0048 | 25.5612 | 0.0148 |
| 200 | greedy | 3.0000 | 1.0000 | 0.0048 | 25.5612 | 0.0348 |
| 200 | greedy | 10.0000 | 1.0000 | 0.0048 | 25.5612 | 0.1047 |
| 200 | ls_sa | 0.1000 | 1.0000 | 0.0019 | 17.2399 | 0.0026 |
| 200 | ls_sa | 0.3000 | 1.0000 | 0.0016 | 14.5961 | 0.0033 |
| 200 | ls_sa | 1.0000 | 1.0000 | 0.0043 | 8.2160 | 0.0075 |
| 200 | ls_sa | 3.0000 | 1.0000 | 0.0104 | 1.0130 | 0.0116 |
| 200 | ls_sa | 10.0000 | 1.0000 | 0.0123 | 0.8522 | 0.0158 |
| 200 | ilp_range_8w | 0.1000 | 1.0000 | 0.0018 | 22.2734 | 0.0027 |
| 200 | ilp_range_8w | 0.3000 | 1.0000 | 0.0029 | 22.8271 | 0.0056 |
| 200 | ilp_range_8w | 1.0000 | 1.0000 | 0.0048 | 25.5612 | 0.0148 |
| 200 | ilp_range_8w | 3.0000 | 1.0000 | 0.0072 | 23.4129 | 0.0345 |
| 200 | ilp_range_8w | 10.0000 | 1.0000 | 0.0261 | 12.4259 | 0.0763 |


## Limitations and caveats

Generated from the data in this directory.

**Infeasible runs per experiment and solver** (all runs, including unsolved instances):

| experiment | solver | infeasible_runs |
|---|---|---|
| E1 | greedy | 1 |
| E1 | ilp_gini | 1 |
| E1 | ilp_range | 1 |
| E1 | ls_hill | 1 |
| E1 | ls_sa | 1 |
| E1 | random | 2 |
| E1 | round_robin | 1 |
| E1 | static | 1 |


**Unsolved instances** (no solver feasible; excluded from quality aggregates): E1 n=10 D=1 seed=207.


**Budget adherence** (runtime / wall budget; ILP time includes the greedy warm start and model build, x8 time includes process start-up):

| solver | runs | mean_ratio | max_ratio | over_10pct |
|---|---|---|---|---|
| ls_hill | 70 | 1.01 | 1.03 | 0 |
| ls_sa | 125 | 1.01 | 1.02 | 0 |
| ilp_gini | 50 | 1.00 | 1.03 | 0 |
| ilp_range | 60 | 0.98 | 1.02 | 0 |
| ls_hill_x8 | 25 | 1.01 | 1.05 | 0 |
| ls_sa_x8 | 25 | 1.00 | 1.03 | 0 |
| ilp_gini_8w | 30 | 1.02 | 1.04 | 0 |
| ilp_range_8w | 90 | 1.02 | 1.16 | 2 |


**Local-search variance** (E1, coefficient of variation std/mean of the objective over seeds; includes instance-to-instance variation):

| n | ls_sa_cv | ls_hill_cv |
|---|---|---|
| 10 | 0.27 | 0.32 |
| 20 | 0.43 | 0.30 |
| 50 | 0.51 | 0.47 |
| 100 | 0.69 | 0.49 |
| 200 | 0.70 | 0.19 |
| 500 | 0.96 | 0.62 |
| 1000 | 0.24 | 0.74 |


**Run-to-run spread of the 8 copies** inside x8 runs (max − min objective of the 8 seeds on the same instance), and the mean time until the last copy started:

| experiment | n | solver | mean_best | mean_spread_of_8 | startup_s |
|---|---|---|---|---|---|
| E1mc | 20 | ls_hill_x8 | 0.1198 | 0.0290 | 2.1267 |
| E1mc | 20 | ls_sa_x8 | 0.0596 | 0.0269 | 2.1277 |
| E1mc | 50 | ls_hill_x8 | 0.0480 | 0.0081 | 2.4924 |
| E1mc | 50 | ls_sa_x8 | 0.0149 | 0.0180 | 2.7036 |
| E1mc | 100 | ls_hill_x8 | 0.0268 | 0.0024 | 2.4466 |
| E1mc | 100 | ls_sa_x8 | 0.0119 | 0.0159 | 2.8593 |
| E1mc | 200 | ls_hill_x8 | 0.0094 | 0.0019 | 1.8844 |
| E1mc | 200 | ls_sa_x8 | 0.0040 | 0.0083 | 1.8321 |
| E1mc | 500 | ls_hill_x8 | 0.0068 | 0.0003 | 1.7094 |
| E1mc | 500 | ls_sa_x8 | 0.0043 | 0.0016 | 1.4546 |


**ILP source shares** (`from_cpsat`: CP-SAT's schedule had a strictly lower true objective than the greedy warm start and was returned; `no_cpsat_solution`: CP-SAT found nothing in the budget; `median_ttfs_s`: time to CP-SAT's first solution from the start of solve(); `hint_int_feasible`: greedy hint satisfied the integer coverage rows):

| experiment | n | solver | runs | from_cpsat | from_warm_start | cpsat_improved | no_cpsat_solution | median_ttfs_s | hint_int_feasible | statuses |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 10 | ilp_gini | 9 | 8 | 1 | 8 | 0 | 0.17 | 9/9 | FEASIBLE:9 |
| E1 | 10 | ilp_range | 9 | 7 | 2 | 7 | 0 | 0.23 | 9/9 | FEASIBLE:9 |
| E1 | 20 | ilp_gini | 10 | 5 | 5 | 5 | 0 | 0.33 | 9/10 | FEASIBLE:10 |
| E1 | 20 | ilp_range | 10 | 6 | 4 | 6 | 0 | 0.43 | 9/10 | FEASIBLE:10 |
| E1 | 50 | ilp_gini | 10 | 0 | 10 | 0 | 0 | 2.06 | 3/10 | FEASIBLE:10 |
| E1 | 50 | ilp_range | 10 | 2 | 8 | 2 | 0 | 1.12 | 3/10 | FEASIBLE:10 |
| E1 | 100 | ilp_gini | 10 | 0 | 10 | 0 | 0 | 5.10 | 0/10 | FEASIBLE:10 |
| E1 | 100 | ilp_range | 10 | 5 | 5 | 5 | 0 | 2.13 | 0/10 | FEASIBLE:10 |
| E1 | 200 | ilp_gini | 10 | 0 | 10 | 0 | 10 | – | 0/10 | UNKNOWN:10 |
| E1 | 200 | ilp_range | 10 | 0 | 10 | 0 | 0 | 5.29 | 0/10 | FEASIBLE:10 |
| E1 | 500 | ilp_range | 5 | 0 | 5 | 0 | 0 | 19.92 | 0/5 | FEASIBLE:5 |
| E1 | 1000 | ilp_range | 5 | 0 | 5 | 0 | 5 | – | 0/5 | UNKNOWN:5 |
| E1mc | 20 | ilp_gini_8w | 5 | 5 | 0 | 5 | 0 | 0.23 | 4/5 | FEASIBLE:5 |
| E1mc | 20 | ilp_range_8w | 5 | 5 | 0 | 5 | 0 | 0.18 | 4/5 | FEASIBLE:5 |
| E1mc | 50 | ilp_gini_8w | 5 | 5 | 0 | 5 | 0 | 0.59 | 2/5 | FEASIBLE:5 |
| E1mc | 50 | ilp_range_8w | 5 | 5 | 0 | 5 | 0 | 0.24 | 2/5 | FEASIBLE:5 |
| E1mc | 100 | ilp_gini_8w | 5 | 5 | 0 | 5 | 0 | 2.86 | 0/5 | FEASIBLE:5 |
| E1mc | 100 | ilp_range_8w | 5 | 2 | 3 | 2 | 0 | 0.92 | 0/5 | FEASIBLE:5 |
| E1mc | 200 | ilp_gini_8w | 5 | 2 | 3 | 2 | 0 | 10.47 | 0/5 | FEASIBLE:5 |
| E1mc | 200 | ilp_range_8w | 5 | 2 | 3 | 2 | 0 | 2.44 | 0/5 | FEASIBLE:5 |
| E1mc | 500 | ilp_range_8w | 5 | 0 | 5 | 0 | 0 | 3.87 | 0/5 | FEASIBLE:5 |
| E4 | 100 | ilp_range_8w | 5 | 1 | 4 | 1 | 0 | 8.63 | 0/5 | FEASIBLE:5 |
| E5 | 50 | ilp_gini_8w | 5 | 5 | 0 | 5 | 0 | 0.99 | 2/5 | FEASIBLE:5 |
| E5 | 50 | ilp_range_8w | 5 | 4 | 1 | 4 | 0 | 0.43 | 2/5 | FEASIBLE:5 |
| E5 | 200 | ilp_gini_8w | 5 | 1 | 4 | 1 | 0 | 10.46 | 0/5 | FEASIBLE:5 |
| E5 | 200 | ilp_range_8w | 5 | 0 | 5 | 0 | 0 | 1.92 | 0/5 | FEASIBLE:5 |
| E6a | 50 | ilp_range_8w | 25 | 25 | 0 | 25 | 0 | 0.48 | 10/25 | FEASIBLE:25 |
| E6a | 200 | ilp_range_8w | 25 | 11 | 14 | 11 | 0 | 2.46 | 0/25 | FEASIBLE:25 |


**Other caveats**

- Timings: 1-core jobs ran 11 at a time, 8-core jobs 2 at a time, on a laptop with a hybrid CPU (Intel Core Ultra 7 155H: 6 performance cores with SMT, 8 efficiency cores, 2 low-power efficiency cores; 22 hardware threads). A job's speed depends on which core type the OS schedules it on, which adds noise to every budgeted run (equally for all solvers on average), and parallel load makes wall-clock budgets slightly pessimistic. The `8 cores` are 8 OS-scheduled threads/processes, not 8 dedicated performance cores, the same for the ILP and the LS x8 runs.
- E2 (ILP hardness) and E3 (heuristic runtimes) were NOT re-run; F3/F4 come from results/ (session 5: seeds 100+, pre-fix ILP; the model and the constructive heuristics' run-time behaviour are unchanged, but greedy's defaults changed since then).
- results/ (session 5) used seeds 100+ and the pre-fix ILP (1 worker, no hint repair, no keep_best); it is superseded by this directory.
- The ILP gini model fixes the Gini denominator (H_ref); `range` is a surrogate. All reported objectives are the true objective from `evaluate()`.
