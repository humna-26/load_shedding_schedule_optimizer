# Results summary (results)

All objectives are the true objective `gini + lam * overshoot / sum(S)` from `evaluate()` (lam = 1 unless stated). Quality means and stds are over feasible runs only; `feasible_rate` is over all runs on solved instances. Every solver ran single-threaded (ILP num_workers=1), with parallel processes; timings are therefore slightly pessimistic for all solvers alike. Seeds 100+ (fresh, not used for tuning).

## Unsolved instances

Instances where no solver in the experiment produced a feasible schedule; they are excluded from all quality aggregates.

| experiment | n | D | seed |
|---|---|---|---|
| E1 | 10 | 1 | 108 |


## Errors

0 job(s) with status=error.


## E1 — quality vs size (D=1)


### n = 10

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 9 | 0.67 | 0.5670 ± 0.1528 | 0.2052 | 53.6385 | 0.0398 |
| round_robin | 9 | 0.44 | 0.4501 ± 0.0597 | 0.0104 | 62.6783 | 0.1763 |
| random | 9 | 0.56 | 0.4956 ± 0.1199 | 0.0311 | 74.3102 | 0.2193 |
| greedy | 9 | 0.78 | 0.3376 ± 0.0655 | 0.0601 | 40.7432 | 0.0819 |
| ls_hill | 9 | 0.78 | 0.2577 ± 0.0508 | 0.0301 | 32.4860 | 10.1999 |
| ls_sa | 9 | 0.89 | 0.1937 ± 0.0585 | 0.0208 | 24.2418 | 10.1671 |
| ilp_gini | 9 | 0.89 | 0.2593 ± 0.0525 | 0.0300 | 33.1160 | 10.0316 |
| ilp_range | 9 | 1.00 | 0.2137 ± 0.0800 | 0.0155 | 27.7892 | 10.0274 |


### n = 20

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6813 ± 0.0986 | 0.4646 | 59.9465 | 0.0180 |
| round_robin | 10 | 1.00 | 0.3516 ± 0.1376 | 0.0305 | 93.8662 | 0.0138 |
| random | 10 | 1.00 | 0.4282 ± 0.0824 | 0.1253 | 85.4520 | 0.0066 |
| greedy | 10 | 1.00 | 0.1679 ± 0.0161 | 0.0529 | 31.2854 | 0.0230 |
| ls_hill | 10 | 1.00 | 0.1011 ± 0.0273 | 0.0285 | 20.3830 | 10.0626 |
| ls_sa | 10 | 1.00 | 0.0770 ± 0.0394 | 0.0242 | 14.6399 | 10.1253 |
| ilp_gini | 10 | 1.00 | 0.1613 ± 0.0230 | 0.0491 | 30.6216 | 10.0200 |
| ilp_range | 10 | 1.00 | 0.2245 ± 0.0699 | 0.0707 | 42.2700 | 9.9688 |


### n = 50

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6890 ± 0.0722 | 0.5797 | 72.7308 | 0.0087 |
| round_robin | 10 | 1.00 | 0.1360 ± 0.0262 | 0.0343 | 67.6881 | 0.0081 |
| random | 10 | 1.00 | 0.2920 ± 0.0505 | 0.1686 | 81.3354 | 0.0079 |
| greedy | 10 | 1.00 | 0.0938 ± 0.0277 | 0.0440 | 33.4188 | 0.0410 |
| ls_hill | 10 | 1.00 | 0.0358 ± 0.0085 | 0.0156 | 13.5876 | 10.0874 |
| ls_sa | 10 | 1.00 | 0.0474 ± 0.0250 | 0.0318 | 9.7872 | 10.0823 |
| ilp_gini | 10 | 1.00 | 0.0893 ± 0.0248 | 0.0393 | 33.7303 | 10.0536 |
| ilp_range | 10 | 1.00 | 0.0967 ± 0.0237 | 0.0425 | 36.5450 | 10.0387 |


### n = 100

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6816 ± 0.0285 | 0.6255 | 71.7765 | 0.0022 |
| round_robin | 10 | 1.00 | 0.0964 ± 0.0260 | 0.0325 | 80.9530 | 0.0181 |
| random | 10 | 1.00 | 0.2453 ± 0.0161 | 0.1820 | 81.0033 | 0.0024 |
| greedy | 10 | 1.00 | 0.0501 ± 0.0164 | 0.0276 | 28.6433 | 0.0406 |
| ls_hill | 10 | 1.00 | 0.0166 ± 0.0027 | 0.0063 | 13.3191 | 10.1850 |
| ls_sa | 10 | 1.00 | 0.0247 ± 0.0194 | 0.0126 | 15.3588 | 10.2213 |
| ilp_gini | 10 | 1.00 | 0.0501 ± 0.0164 | 0.0276 | 28.6433 | 10.1156 |
| ilp_range | 10 | 1.00 | 0.0501 ± 0.0164 | 0.0276 | 28.6433 | 10.0958 |


### n = 200

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 10 | 1.00 | 0.6695 ± 0.0301 | 0.6429 | 66.6360 | 0.0236 |
| round_robin | 10 | 1.00 | 0.0493 ± 0.0124 | 0.0210 | 71.2057 | 0.0132 |
| random | 10 | 1.00 | 0.2249 ± 0.0165 | 0.1933 | 79.5883 | 0.0057 |
| greedy | 10 | 1.00 | 0.0572 ± 0.0283 | 0.0436 | 34.2285 | 0.1027 |
| ls_hill | 10 | 1.00 | 0.0163 ± 0.0052 | 0.0128 | 8.8551 | 20.2790 |
| ls_sa | 10 | 1.00 | 0.0092 ± 0.0027 | 0.0077 | 3.8623 | 20.2180 |
| ilp_gini | 10 | 1.00 | 0.0572 ± 0.0283 | 0.0436 | 34.2285 | 20.2049 |
| ilp_range | 10 | 1.00 | 0.0572 ± 0.0283 | 0.0436 | 34.2285 | 20.0754 |


### n = 500

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 5 | 1.00 | 0.6631 ± 0.0114 | 0.6521 | 67.2823 | 0.0119 |
| round_robin | 5 | 1.00 | 0.0248 ± 0.0086 | 0.0095 | 93.9581 | 0.0333 |
| random | 5 | 1.00 | 0.2083 ± 0.0093 | 0.1973 | 67.6553 | 0.0291 |
| greedy | 5 | 1.00 | 0.0526 ± 0.0193 | 0.0474 | 31.5723 | 0.2416 |
| ls_hill | 5 | 1.00 | 0.0082 ± 0.0036 | 0.0075 | 4.5666 | 30.6496 |
| ls_sa | 5 | 1.00 | 0.0055 ± 0.0018 | 0.0048 | 4.0534 | 30.6904 |
| ilp_range | 5 | 1.00 | 0.0526 ± 0.0193 | 0.0474 | 31.5723 | 30.1558 |


### n = 1000

| solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|
| static | 5 | 1.00 | 0.6593 ± 0.0105 | 0.6535 | 71.6679 | 0.0369 |
| round_robin | 5 | 1.00 | 0.0147 ± 0.0040 | 0.0090 | 69.4404 | 0.0284 |
| random | 5 | 1.00 | 0.2013 ± 0.0030 | 0.1953 | 74.4564 | 0.0170 |
| greedy | 5 | 1.00 | 0.0576 ± 0.0041 | 0.0555 | 25.7445 | 0.3323 |
| ls_hill | 5 | 1.00 | 0.0083 ± 0.0018 | 0.0080 | 3.2812 | 31.2403 |
| ls_sa | 5 | 1.00 | 0.0082 ± 0.0011 | 0.0079 | 3.8873 | 31.5944 |
| ilp_range | 5 | 1.00 | 0.0576 ± 0.0041 | 0.0555 | 25.7445 | 30.2331 |


### Paired comparisons per n

`first_wins` = fraction of instances where the first solver has a strictly lower objective (an infeasible run counts as +inf). `mean_diff` = mean of (first − second) over instances where both are feasible (negative: first is better). Wilcoxon signed-rank test (two-sided) on the same pairs. `ilp_best` = per-instance best of ilp_gini and ilp_range.

| n | pair | instances | both_feasible | first_wins | mean_diff | wilcoxon_p |
|---|---|---|---|---|---|---|
| 10 | ls_sa vs ilp_best | 9 | 8 | 0.56 | -0.0372 | 0.195 |
| 10 | ls_sa vs greedy | 9 | 7 | 0.89 | -0.1500 | 0.0156 |
| 10 | ls_hill vs ls_sa | 9 | 7 | 0.11 | 0.0700 | 0.0312 |
| 10 | ilp_best vs greedy | 9 | 7 | 1.00 | -0.1054 | 0.0156 |
| 20 | ls_sa vs ilp_best | 10 | 10 | 1.00 | -0.0843 | 0.00195 |
| 20 | ls_sa vs greedy | 10 | 10 | 1.00 | -0.0909 | 0.00195 |
| 20 | ls_hill vs ls_sa | 10 | 10 | 0.10 | 0.0240 | 0.0273 |
| 20 | ilp_best vs greedy | 10 | 10 | 0.80 | -0.0066 | 0.0977 |
| 50 | ls_sa vs ilp_best | 10 | 10 | 0.90 | -0.0385 | 0.00391 |
| 50 | ls_sa vs greedy | 10 | 10 | 0.90 | -0.0464 | 0.00391 |
| 50 | ls_hill vs ls_sa | 10 | 10 | 0.60 | -0.0115 | 0.232 |
| 50 | ilp_best vs greedy | 10 | 10 | 0.40 | -0.0079 | 0.125 |
| 100 | ls_sa vs ilp_best | 10 | 10 | 1.00 | -0.0254 | 0.00195 |
| 100 | ls_sa vs greedy | 10 | 10 | 1.00 | -0.0254 | 0.00195 |
| 100 | ls_hill vs ls_sa | 10 | 10 | 0.40 | -0.0081 | 1 |
| 100 | ilp_best vs greedy | 10 | 10 | 0.00 | 0.0000 | 1 (all ties) |
| 200 | ls_sa vs ilp_best | 10 | 10 | 1.00 | -0.0480 | 0.00195 |
| 200 | ls_sa vs greedy | 10 | 10 | 1.00 | -0.0480 | 0.00195 |
| 200 | ls_hill vs ls_sa | 10 | 10 | 0.10 | 0.0071 | 0.00391 |
| 200 | ilp_best vs greedy | 10 | 10 | 0.00 | 0.0000 | 1 (all ties) |
| 500 | ls_sa vs ilp_best | 5 | 5 | 1.00 | -0.0471 | 0.0625 |
| 500 | ls_sa vs greedy | 5 | 5 | 1.00 | -0.0471 | 0.0625 |
| 500 | ls_hill vs ls_sa | 5 | 5 | 0.20 | 0.0028 | 0.125 |
| 500 | ilp_best vs greedy | 5 | 5 | 0.00 | 0.0000 | 1 (all ties) |
| 1000 | ls_sa vs ilp_best | 5 | 5 | 1.00 | -0.0494 | 0.0625 |
| 1000 | ls_sa vs greedy | 5 | 5 | 1.00 | -0.0494 | 0.0625 |
| 1000 | ls_hill vs ls_sa | 5 | 5 | 0.40 | 0.0001 | 0.812 |
| 1000 | ilp_best vs greedy | 5 | 5 | 0.00 | 0.0000 | 1 (all ties) |


### Best solver by n

Lowest mean objective among solvers that were feasible on every solved instance of that size (and, for reference, regardless of feasibility rate).

| n | best (100% feasible) | mean objective | best (any) | mean objective (feasible runs) |
|---|---|---|---|---|
| 10 | ilp_range | 0.2137 | ls_sa | 0.1937 |
| 20 | ls_sa | 0.0770 | ls_sa | 0.0770 |
| 50 | ls_hill | 0.0358 | ls_hill | 0.0358 |
| 100 | ls_hill | 0.0166 | ls_hill | 0.0166 |
| 200 | ls_sa | 0.0092 | ls_sa | 0.0092 |
| 500 | ls_sa | 0.0055 | ls_sa | 0.0055 |
| 1000 | ls_sa | 0.0082 | ls_sa | 0.0082 |


## E2a — ILP time-to-optimal on H=8 slices (gini model, 1 worker)

Time limit 60 s per run. `timeouts` counts runs without an optimality proof (status FEASIBLE/UNKNOWN), plus proved-infeasible slices, which are listed separately.

| n | runs | optimal_rate | median_proof_s | max_proof_s | timeouts | infeasible_proved | median_gap_unproved |
|---|---|---|---|---|---|---|---|
| 4 | 5 | 0.60 | 0.053 | 0.070 | 2 | 2 | – |
| 6 | 5 | 1.00 | 0.657 | 1.411 | 0 | 0 | – |
| 8 | 5 | 0.60 | 20.018 | 22.111 | 2 | 0 | 3.586 |
| 10 | 5 | 0.40 | 42.122 | 45.926 | 3 | 0 | 3.718 |
| 12 | 5 | 0.00 | – | – | 5 | 0 | 6.950 |
| 14 | 5 | 0.00 | – | – | 5 | 0 | 6.832 |
| 16 | 5 | 0.00 | – | – | 5 | 0 | 5.030 |
| 20 | 5 | 0.00 | – | – | 5 | 0 | 6.099 |


## E2b — ILP model size at H=24

| n | mode | n_vars | n_pair_vars | n_constraints | build_s | status | error |
|---|---|---|---|---|---|---|---|
| 10 | ilp_gini | 261 | 36 | 510 | 0.02 | FEASIBLE |  |
| 10 | ilp_range | 227 | 0 | 456 | 0.02 | FEASIBLE |  |
| 20 | ilp_gini | 603 | 153 | 1158 | 0.04 | FEASIBLE |  |
| 20 | ilp_range | 452 | 0 | 888 | 0.03 | FEASIBLE |  |
| 50 | ilp_gini | 2185 | 1035 | 4210 | 0.11 | UNKNOWN |  |
| 50 | ilp_range | 1152 | 0 | 2232 | 0.07 | FEASIBLE |  |
| 100 | ilp_gini | 6486 | 4186 | 12628 | 0.31 | UNKNOWN |  |
| 100 | ilp_range | 2302 | 0 | 4440 | 0.16 | UNKNOWN |  |
| 200 | ilp_gini | 21436 | 16836 | 42160 | 1.01 | UNKNOWN |  |
| 200 | ilp_range | 4602 | 0 | 8856 | 0.39 | UNKNOWN |  |
| 400 | ilp_gini | 76728 | 67528 | 152008 | 3.58 | UNKNOWN |  |
| 400 | ilp_range | 9202 | 0 | 17688 | 0.64 | UNKNOWN |  |
| 1000 | ilp_gini | 445740 | 422740 | 887824 | 22.01 | UNKNOWN |  |
| 1000 | ilp_range | 23002 | 0 | 44184 | 1.59 | UNKNOWN |  |


## E3 — runtime scaling (jobs=1, mean over seeds, seconds)

D = 1:

| n | greedy | random | round_robin | static |
|---|---|---|---|---|
| 100 | 0.0070 | 0.0014 | 0.0019 | 0.0011 |
| 200 | 0.0102 | 0.0018 | 0.0016 | 0.0013 |
| 500 | 0.0202 | 0.0026 | 0.0019 | 0.0016 |
| 1000 | 0.0452 | 0.0030 | 0.0030 | 0.0021 |
| 2000 | 0.0962 | 0.0035 | 0.0034 | 0.0029 |
| 5000 | 0.3368 | 0.0074 | 0.0060 | 0.0053 |


Greedy vs horizon:

| n | D=1 | D=7 | D=14 |
|---|---|---|---|
| 100 | 0.0070 | – | – |
| 200 | 0.0102 | 0.0673 | 0.1358 |
| 500 | 0.0202 | – | – |
| 1000 | 0.0452 | 0.2973 | 0.6257 |
| 2000 | 0.0962 | – | – |
| 5000 | 0.3368 | – | – |


Local search (sa) iterations per second:

| n | mean | std |
|---|---|---|
| 50 | 136431 | 422 |
| 200 | 132580 | 597 |
| 1000 | 112344 | 615 |


## E4 — cumulative fairness over days (n=100, D=7)

Gini (and consumer-weighted Gini) of cumulative shed hours through the end of each day; mean over seeds (all runs, feasible or not; see the quality table for feasibility).

| day | static | round_robin | greedy | ls_sa | ilp_range |
|---|---|---|---|---|---|
| 1 | 0.6267 | 0.0256 | 0.0337 | 0.1762 | 0.0337 |
| 2 | 0.6247 | 0.0174 | 0.0246 | 0.1148 | 0.0246 |
| 3 | 0.6249 | 0.0111 | 0.0167 | 0.0832 | 0.0167 |
| 4 | 0.6254 | 0.0119 | 0.0124 | 0.0631 | 0.0124 |
| 5 | 0.6251 | 0.0102 | 0.0099 | 0.0484 | 0.0099 |
| 6 | 0.6257 | 0.0060 | 0.0074 | 0.0302 | 0.0074 |
| 7 | 0.6247 | 0.0067 | 0.0045 | 0.0030 | 0.0045 |


Weighted Gini:

| day | static | round_robin | greedy | ls_sa | ilp_range |
|---|---|---|---|---|---|
| 1 | 0.3166 | 0.0256 | 0.0208 | 0.1625 | 0.0208 |
| 2 | 0.3157 | 0.0176 | 0.0163 | 0.1066 | 0.0163 |
| 3 | 0.3157 | 0.0115 | 0.0145 | 0.0795 | 0.0145 |
| 4 | 0.3164 | 0.0123 | 0.0121 | 0.0593 | 0.0121 |
| 5 | 0.3161 | 0.0102 | 0.0099 | 0.0479 | 0.0099 |
| 6 | 0.3167 | 0.0061 | 0.0078 | 0.0315 | 0.0078 |
| 7 | 0.3158 | 0.0068 | 0.0048 | 0.0099 | 0.0048 |


E4 run quality:

| n | solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|---|
| 100 | static | 5 | 1.00 | 0.6781 ± 0.0260 | 0.6247 | 472.2648 | 0.0752 |
| 100 | round_robin | 5 | 1.00 | 0.0654 ± 0.0015 | 0.0067 | 520.7369 | 0.0339 |
| 100 | greedy | 5 | 1.00 | 0.0238 ± 0.0036 | 0.0045 | 171.2894 | 0.3934 |
| 100 | ls_sa | 5 | 1.00 | 0.0086 ± 0.0023 | 0.0030 | 49.6306 | 20.3314 |
| 100 | ilp_range | 5 | 1.00 | 0.0238 ± 0.0036 | 0.0045 | 171.2894 | 20.1466 |


## E5 — who bears the burden (D=1, mean over seeds)

Asserted: no critical feeder is shed in any saved schedule.

| n | solver | class | mean_shed_h | mwh_per_1000_consumers |
|---|---|---|---|---|
| 50 | static | critical | 0.000 | 0.000 |
| 50 | static | industrial | 3.500 | 6.274 |
| 50 | static | residential | 2.117 | 4.789 |
| 50 | round_robin | critical | 0.000 | 0.000 |
| 50 | round_robin | industrial | 4.160 | 5.234 |
| 50 | round_robin | residential | 4.250 | 5.081 |
| 50 | random | critical | 0.000 | 0.000 |
| 50 | random | industrial | 4.260 | 5.495 |
| 50 | random | residential | 4.083 | 5.125 |
| 50 | greedy | critical | 0.000 | 0.000 |
| 50 | greedy | industrial | 3.880 | 4.948 |
| 50 | greedy | residential | 3.850 | 4.898 |
| 50 | ls_sa | critical | 0.000 | 0.000 |
| 50 | ls_sa | industrial | 3.940 | 4.863 |
| 50 | ls_sa | residential | 3.856 | 4.725 |
| 50 | ilp_gini | critical | 0.000 | 0.000 |
| 50 | ilp_gini | industrial | 3.880 | 4.948 |
| 50 | ilp_gini | residential | 3.850 | 4.898 |
| 50 | ilp_range | critical | 0.000 | 0.000 |
| 50 | ilp_range | industrial | 4.080 | 5.079 |
| 50 | ilp_range | residential | 4.050 | 4.906 |
| 200 | static | critical | 0.000 | 0.000 |
| 200 | static | industrial | 2.935 | 5.611 |
| 200 | static | residential | 1.907 | 4.606 |
| 200 | round_robin | critical | 0.000 | 0.000 |
| 200 | round_robin | industrial | 4.025 | 4.931 |
| 200 | round_robin | residential | 3.999 | 4.837 |
| 200 | random | critical | 0.000 | 0.000 |
| 200 | random | industrial | 4.040 | 4.862 |
| 200 | random | residential | 4.006 | 4.860 |
| 200 | greedy | critical | 0.000 | 0.000 |
| 200 | greedy | industrial | 3.760 | 4.755 |
| 200 | greedy | residential | 3.771 | 4.786 |
| 200 | ls_sa | critical | 0.000 | 0.000 |
| 200 | ls_sa | industrial | 3.965 | 4.804 |
| 200 | ls_sa | residential | 3.972 | 4.717 |
| 200 | ilp_range | critical | 0.000 | 0.000 |
| 200 | ilp_range | industrial | 3.760 | 4.755 |
| 200 | ilp_range | residential | 3.771 | 4.786 |


## E6a — lambda trade-off (Pareto)

The objective column uses each run's own lam. Baselines are lam-independent (lam=1 row).

| n | solver | lam | feasible_rate | gini | overshoot_mw | objective |
|---|---|---|---|---|---|---|
| 50 | static | 1.0000 | 1.0000 | 0.5945 | 76.5297 | 0.7092 |
| 50 | round_robin | 1.0000 | 1.0000 | 0.0350 | 60.0364 | 0.1240 |
| 50 | random | 1.0000 | 1.0000 | 0.1786 | 73.1296 | 0.2871 |
| 50 | greedy | 0.1000 | 1.0000 | 0.0399 | 33.8428 | 0.0449 |
| 50 | greedy | 0.3000 | 1.0000 | 0.0399 | 33.8428 | 0.0549 |
| 50 | greedy | 1.0000 | 1.0000 | 0.0399 | 33.8428 | 0.0898 |
| 50 | greedy | 3.0000 | 1.0000 | 0.0399 | 33.8428 | 0.1897 |
| 50 | greedy | 10.0000 | 1.0000 | 0.0399 | 33.8428 | 0.5392 |
| 50 | ls_sa | 0.1000 | 1.0000 | 0.0234 | 18.5254 | 0.0262 |
| 50 | ls_sa | 0.3000 | 1.0000 | 0.0350 | 24.2661 | 0.0458 |
| 50 | ls_sa | 1.0000 | 1.0000 | 0.0534 | 10.4998 | 0.0701 |
| 50 | ls_sa | 3.0000 | 1.0000 | 0.0565 | 3.6276 | 0.0726 |
| 50 | ls_sa | 10.0000 | 1.0000 | 0.0419 | 3.0555 | 0.0864 |
| 50 | ilp_gini | 0.1000 | 1.0000 | 0.0399 | 33.8428 | 0.0449 |
| 50 | ilp_gini | 0.3000 | 1.0000 | 0.0399 | 33.8428 | 0.0549 |
| 50 | ilp_gini | 1.0000 | 1.0000 | 0.0399 | 33.8428 | 0.0898 |
| 50 | ilp_gini | 3.0000 | 1.0000 | 0.0399 | 33.8428 | 0.1897 |
| 50 | ilp_gini | 10.0000 | 1.0000 | 0.0399 | 33.8428 | 0.5392 |
| 200 | static | 1.0000 | 1.0000 | 0.6432 | 65.1286 | 0.6695 |
| 200 | round_robin | 1.0000 | 1.0000 | 0.0206 | 74.2184 | 0.0505 |
| 200 | random | 1.0000 | 1.0000 | 0.1906 | 75.7787 | 0.2211 |
| 200 | greedy | 0.1000 | 1.0000 | 0.0398 | 33.0805 | 0.0412 |
| 200 | greedy | 0.3000 | 1.0000 | 0.0398 | 33.0805 | 0.0438 |
| 200 | greedy | 1.0000 | 1.0000 | 0.0398 | 33.0805 | 0.0531 |
| 200 | greedy | 3.0000 | 1.0000 | 0.0398 | 33.0805 | 0.0796 |
| 200 | greedy | 10.0000 | 1.0000 | 0.0398 | 33.0805 | 0.1722 |
| 200 | ls_sa | 0.1000 | 1.0000 | 0.0283 | 15.1762 | 0.0289 |
| 200 | ls_sa | 0.3000 | 1.0000 | 0.0288 | 15.1584 | 0.0306 |
| 200 | ls_sa | 1.0000 | 1.0000 | 0.0069 | 4.8985 | 0.0089 |
| 200 | ls_sa | 3.0000 | 1.0000 | 0.0385 | 0.4448 | 0.0390 |
| 200 | ls_sa | 10.0000 | 1.0000 | 0.0329 | 0.4742 | 0.0348 |
| 200 | ilp_range | 0.1000 | 1.0000 | 0.0398 | 33.0805 | 0.0412 |
| 200 | ilp_range | 0.3000 | 1.0000 | 0.0398 | 33.0805 | 0.0438 |
| 200 | ilp_range | 1.0000 | 1.0000 | 0.0398 | 33.0805 | 0.0531 |
| 200 | ilp_range | 3.0000 | 1.0000 | 0.0398 | 33.0805 | 0.0796 |
| 200 | ilp_range | 10.0000 | 1.0000 | 0.0398 | 33.0805 | 0.1722 |


## E6b — greedy variants

| n | solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|---|
| 50 | greedy[continue_bonus=False,tiebreak=load_asc] | 10 | 1.00 | 0.0750 ± 0.0252 | 0.0311 | 29.3763 | 0.0683 |
| 50 | greedy[continue_bonus=False,tiebreak=load_desc] | 10 | 1.00 | 0.0938 ± 0.0277 | 0.0440 | 33.4188 | 0.0531 |
| 50 | greedy[continue_bonus=True,tiebreak=load_asc] | 10 | 1.00 | 0.0621 ± 0.0206 | 0.0183 | 29.4075 | 0.0481 |
| 50 | greedy[continue_bonus=True,tiebreak=load_desc] | 10 | 1.00 | 0.1056 ± 0.0216 | 0.0373 | 45.5272 | 0.1359 |
| 200 | greedy[continue_bonus=False,tiebreak=load_asc] | 10 | 1.00 | 0.0319 ± 0.0206 | 0.0223 | 24.2018 | 0.0703 |
| 200 | greedy[continue_bonus=False,tiebreak=load_desc] | 10 | 1.00 | 0.0572 ± 0.0283 | 0.0436 | 34.2285 | 0.0772 |
| 200 | greedy[continue_bonus=True,tiebreak=load_asc] | 10 | 1.00 | 0.0210 ± 0.0151 | 0.0117 | 23.4132 | 0.0730 |
| 200 | greedy[continue_bonus=True,tiebreak=load_desc] | 10 | 1.00 | 0.0526 ± 0.0215 | 0.0342 | 46.4724 | 0.1034 |


## E6c — SA accept0 and sa vs hill (n=50)

| n | solver | runs | feasible_rate | objective | gini | overshoot_mw | runtime_s |
|---|---|---|---|---|---|---|---|
| 50 | ls_hill | 10 | 1.00 | 0.0358 ± 0.0085 | 0.0156 | 13.5876 | 10.0994 |
| 50 | ls_sa[accept0=0.05] | 10 | 1.00 | 0.0227 ± 0.0079 | 0.0088 | 9.2950 | 10.1331 |
| 50 | ls_sa[accept0=0.2] | 10 | 1.00 | 0.0541 ± 0.0280 | 0.0310 | 15.3874 | 10.0836 |
| 50 | ls_sa[accept0=0.5] | 10 | 1.00 | 0.0616 ± 0.0263 | 0.0427 | 12.1727 | 10.0804 |


## E6d — ILP range with 8 workers (DIFFERENT compute budget: 8 threads) vs 1 worker (E1)

| n | config | runs | feasible_rate | objective | statuses | runtime_s |
|---|---|---|---|---|---|---|
| 50 | 1 worker (E1) | 5 | 1.0000 | 0.0957 ± 0.0225 | FEASIBLE:5 | 10.0189 |
| 50 | 8 workers (E6d) | 5 | 1.0000 | 0.0140 ± 0.0148 | FEASIBLE:5 | 10.0687 |
| 200 | 1 worker (E1) | 5 | 1.0000 | 0.0531 ± 0.0320 | UNKNOWN:5 | 20.1104 |
| 200 | 8 workers (E6d) | 5 | 1.0000 | 0.0184 ± 0.0164 | FEASIBLE:5 | 20.5070 |


## Anomalies

Infeasible runs per experiment and solver (including unsolved instances):

| experiment | solver | infeasible_runs |
|---|---|---|
| E1 | greedy | 3 |
| E1 | ilp_gini | 2 |
| E1 | ilp_range | 1 |
| E1 | ls_hill | 3 |
| E1 | ls_sa | 2 |
| E1 | random | 5 |
| E1 | round_robin | 6 |
| E1 | static | 4 |

ILP runs: `fallback` = CP-SAT found no solution in the budget, so the greedy warm start was returned; `same_as_greedy` = the returned schedule has exactly greedy's objective on that instance (fallback, or CP-SAT returned the hint unimproved). Where `same_as_greedy` = `runs`, the ILP rows are greedy in disguise.

| experiment | n | solver | runs | fallback | same_as_greedy | statuses |
|---|---|---|---|---|---|---|
| E1 | 10 | ilp_gini | 10 | 2 | 2 | FEASIBLE:8, UNKNOWN:2 |
| E1 | 10 | ilp_range | 10 | 1 | 1 | FEASIBLE:9, UNKNOWN:1 |
| E1 | 20 | ilp_gini | 10 | 0 | 1 | FEASIBLE:10 |
| E1 | 20 | ilp_range | 10 | 0 | 3 | FEASIBLE:10 |
| E1 | 50 | ilp_gini | 10 | 0 | 7 | FEASIBLE:10 |
| E1 | 50 | ilp_range | 10 | 0 | 7 | FEASIBLE:10 |
| E1 | 100 | ilp_gini | 10 | 4 | 10 | FEASIBLE:6, UNKNOWN:4 |
| E1 | 100 | ilp_range | 10 | 10 | 10 | UNKNOWN:10 |
| E1 | 200 | ilp_gini | 10 | 9 | 10 | UNKNOWN:9, FEASIBLE:1 |
| E1 | 200 | ilp_range | 10 | 10 | 10 | UNKNOWN:10 |
| E1 | 500 | ilp_range | 5 | 5 | 5 | UNKNOWN:5 |
| E1 | 1000 | ilp_range | 5 | 5 | 5 | UNKNOWN:5 |
| E4 | 100 | ilp_range | 5 | 5 | 5 | UNKNOWN:5 |
| E5 | 50 | ilp_gini | 5 | 0 | 5 | FEASIBLE:5 |
| E5 | 50 | ilp_range | 5 | 0 | 2 | FEASIBLE:5 |
| E5 | 200 | ilp_range | 5 | 5 | 5 | UNKNOWN:5 |
| E6a | 50 | ilp_gini | 25 | 0 | 25 | FEASIBLE:25 |
| E6a | 200 | ilp_range | 25 | 25 | 25 | UNKNOWN:25 |
| E6d | 50 | ilp_range[num_workers=8] | 5 | 0 | 0 | FEASIBLE:5 |
| E6d | 200 | ilp_range[num_workers=8] | 5 | 0 | 0 | FEASIBLE:5 |

Budgeted runs: runtime/budget max 1.10, mean 1.01; 1 run(s) exceeded the budget by >10%.

