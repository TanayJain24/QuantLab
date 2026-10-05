# Evolving strategy variants without overfitting

Scope: protocol for `evolve.py` over the 5 pre-registered families in `papertrader/variants/`.
TRAIN = 2020-01-01..2023-12-31 (generation **and** selection). TEST = 2024-01-01..latest (2026-10), touched **once**.

## 1. Principles from the literature

| Idea | What it guards against | Source |
|---|---|---|
| Single holdout, used once | Leakage of test info into design via repeated peeking | Bailey, Borwein, Lopez de Prado, Zhu (2014) "Pseudo-Mathematics and Financial Charlatanism" |
| Walk-forward inside TRAIN | Selecting on one lucky regime | Pardo; Lopez de Prado, *AFML* ch. 11-12 |
| Count every trial, deflate the Sharpe | Selection bias: max of N noisy Sharpes is positive even with zero skill | Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio" |
| PBO via CSCV | Probability the IS winner is below median OOS | Bailey, Borwein, Lopez de Prado, Zhu (2017) J. Comp. Finance |
| Minimum backtest length | Too many trials for the data length | Bailey et al. (2014) |
| Plateau / neighbour smoothing | "Parameter islands" fragile to small changes | plateau-score literature; Harbourfront Quant; robust GA optimisation (Univ. Malaga) |
| Rationale-first grids | Search space inflated by meaningless values | Lopez de Prado "Backtesting protocol"; Harvey & Liu |

### Why selection must use only in-sample data
Any decision informed by TEST (choosing a family, an elite, a grid edge, "re-running after a bad test") turns TEST into training data and the reported TEST Sharpe becomes an in-sample maximum with unknown trial count. Hence: no reading of `results/` during design, one final TEST evaluation of a frozen list, and every TEST number reported (including losers).

### Deflated Sharpe Ratio (DSR)
Per-period (daily, non-annualised) Sharpe `SR`, sample length `T`, skew `g3`, kurtosis `g4` (non-excess):

    PSR(SR*) = Phi( (SR - SR*) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2) )
    SR*      = sqrt(V) * [ (1-gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)) ]
    DSR      = PSR(SR*)

`gamma` = 0.5772 (Euler-Mascheroni), `V` = variance of the (daily) Sharpes across all trials, `N` = number of
**effectively independent** trials. N must include every evaluated candidate (count unique param sets actually
backtested, including seeds and discarded ones). Correlated variants inflate the raw count; an estimate of effective N
is the number of clusters of the candidate return-correlation matrix (e.g. hierarchical clustering at rho > 0.7), but report both raw and effective N.

### Minimum backtest length (MinBTL)
Expected max annualised Sharpe from N zero-skill trials over `y` years ~ `E[max_N]/sqrt(y)` where
`E[max_N] = (1-gamma) Z^-1(1-1/N) + gamma Z^-1(1-1/(N e))`. So `MinBTL ~ (E[max_N] / SR_target)^2` years.

| N trials | E[max_N] | MinBTL @ SR=1 | Annual SR that zero-skill max reaches on 4y TRAIN |
|---|---|---|---|
| 12 | 1.67 | 2.8 y | 0.83 |
| 48 (one family, 4x12) | 2.26 | 5.1 y | 1.13 |
| 240 (5 families) | 2.83 | 8.0 y | 1.41 |

Implication: with 4 years of TRAIN, the best of ~48 noise variants in a family will show an annual Sharpe near 1.1 by
luck alone. Treat train Sharpe gains below that as noise; keep grids small; never exceed ~60 evaluated per family.

### PBO via CSCV (exact algorithm)
1. Build matrix `M` (T x N): daily (excess) returns of all N evaluated candidates over TRAIN, same dates.
2. Split rows into `S` contiguous, equal-size blocks (S even; S = 8 -> ~126 trading days each for 4 years; drop the remainder rows at the start).
3. For each of the `C(S, S/2)` combinations (70 for S=8) of S/2 blocks:
   - `J` = those blocks concatenated (in time order) = in-sample; `Jbar` = the complementary blocks = out-of-sample.
   - Compute the performance vector `R` (Sharpe of each column on J) and `Rbar` (on Jbar).
   - `n*` = argmax(R) (the IS winner).
   - `w` = relative rank of `Rbar[n*]` among `Rbar`, scaled to (0,1): `w = rank / (N + 1)` (rank 1 = worst).
   - logit `lambda = ln( w / (1 - w) )`.
4. `PBO = fraction of combinations with lambda <= 0` (IS winner at or below OOS median).
5. Also report: distribution of lambda, regression of OOS vs IS performance (slope < 0 = overfit), probability of OOS loss `P(Rbar[n*] < 0)`, and stochastic dominance of the selected vs all candidates.
Interpretation: PBO < 0.2 good, 0.2-0.5 caution, > 0.5 selection is worse than random. CSCV is symmetric (each block is IS and OOS equally often) and uses only TRAIN data.

### Parameter stability / plateaus
Prefer settings whose grid neighbours (+/-1 step on each parameter) also do well. A peak surrounded by poor neighbours is
an island and almost always overfit. Report the fitness surface and the neighbour mean / min next to each elite.

### Economic-rationale-first grids
Each family's `SPACE` lists only values with a stated reason (`RATIONALE`), e.g. lookbacks at 1/3/6/12 months (documented
momentum horizons), 100/150/200-day trend filters, 20/55-day Turtle channels, deltas 0.3-0.7. Coarse, evenly spaced,
ordered values (<= 6 params x <= 6 values). Grids are frozen before any run (already enforced by the variant contract).

### Genetic-algorithm pitfalls and mitigations
| Pitfall | Mitigation |
|---|---|
| GA is an optimiser of noise: more generations = higher in-sample max, more selection bias | Few generations (4), small populations (12), count all evaluations, DSR + PBO on the full set |
| Fitness on a single path rewards one regime (e.g. 2020 crash rebound, 2022 bear) | Fitness from walk-forward folds / per-year; use median or mean minus dispersion |
| Elitism + mutation converges on an island | Neighbour-smoothed fitness; diversity rule (no two elites within 1 step on all params) |
| Re-evaluating same genome reported as new trial / cached luck | Deduplicate genomes; each unique genome counted once |
| Crossover over unrelated params makes nonsense combos | Only mutate +/-1 step on ordered grid; crossover within a family only |
| Iterating the engine after looking at TEST | One TEST pass, frozen list, all results published locally |
| Transaction cost blindness | Fitness computed on next-open fills with costs (existing backtest) and penalise turnover |

## 2. Recommended protocol for this project

### 2.1 Data split
- TRAIN 2020-01-01..2023-12-31 via `train_data.load_train()`: all generation, fitness, selection, PBO, DSR.
- Inside TRAIN: 4 calendar-year folds (2020, 2021, 2022, 2023). Strategies keep state across years (one continuous backtest); fold metrics are computed by slicing the daily equity curve, so warm-up is not wasted. Indicator warm-up uses data before 2020 only if `load_train()` provides it; otherwise first-fold warm-up period is excluded from fold 2020 metrics.
- TEST 2024-01-01..latest via `load_all()`: run once on the frozen finalist list after all selection is done.

### 2.2 Search budget (pre-registered)
- 5 families x 4 generations x 12 candidates = 240 evaluations max (unique genomes; duplicates are re-used and not re-counted, but the budget still stops at 4 generations).
- Generation 0: SEED (parent) + 11 candidates: random +/-1 or +/-2 step mutations of the seed, distinct.
- Generations 1-3: 3 elites carried over (not re-counted) + 9 new children: 6 single-parameter +/-1 step mutations of elites, 3 uniform crossovers between two elites followed by an optional +/-1 mutation. Reject duplicates and resample (max 50 tries), else allow fewer.
- Fixed RNG seed per family (e.g. `hash(FAMILY) % 2**32`) for reproducibility.

### 2.3 Fitness (TRAIN only)
For candidate `c`, from the TRAIN daily equity curve with risk-free from `train_data.risk_free()`:

    SR_y      = annualised excess Sharpe in year y (y in 2020..2023), as in backtest.metrics()
    core      = mean_y(SR_y) - 0.5 * std_y(SR_y)              # rewards consistency across regimes
    dd_pen    = max(0, |MaxDD_train| - 0.25) * 2               # drawdowns beyond 25% are penalised
    turn_pen  = 0.1 if trades_per_year > 100 else 0            # light churn penalty (costs already in fills)
    raw(c)    = core - dd_pen - turn_pen
    raw(c)    = -inf if fewer than 10 trades over TRAIN or any year has no exposure for multi-engine (degenerate)

Neighbour-smoothed fitness (plateau check), neighbours `Nb(c)` = genomes differing by exactly one step on one parameter that
have been evaluated (each costs a trial; evaluate missing neighbours of elites only, within budget):

    fit(c) = 0.5 * raw(c) + 0.5 * mean_{n in Nb(c)} raw(n)      if |Nb(c)| >= 2
    fit(c) = raw(c) - 0.25                                       otherwise (unverified plateau penalty)

Optional extra guard: `fit(c) = min(fit(c), raw(c))` so smoothing never raises a candidate above its own score.
Rank by `fit`; ties by fewer parameters away from SEED (simpler / closer to parent wins).

### 2.4 Elites and final selection
- 3 elites per generation per family (25% of 12), diversity rule: elites must differ by >= 2 steps total.
- After generation 3: per family, finalist = top `fit` genome **only if** (a) `fit(finalist) > fit(SEED)` by >= 0.15
  (smaller gains are within noise for 4 years of data), (b) neighbour mean raw >= 0.7 x raw(finalist),
  (c) family PBO (CSCV, S=8, 70 splits, all evaluated genomes in that family) < 0.5, and (d) DSR of the finalist >= 0.90 using N = family trial count (also report with N = 240 global).
  Otherwise the finalist is the SEED (no evolved variant promoted). Max 1 finalist per family, 5 total.
- Freeze the finalist list (write JSON with params, train metrics, fitness, trial counts, timestamp) **before** the TEST run.

### 2.5 TEST (once)
Run all 5 finalists **and** their parents on TEST. Report every TEST number; never re-select on it. If the run is repeated
for any reason, increment and report a "test peeks" counter.

### 2.6 What to report
- Per family: SPACE + RATIONALE, trial count (raw and effective N), fitness table for every evaluated genome, the fitness surface/heatmap over the two most important params, elites per generation.
- Finalist: train Sharpe per year, mean/std, MaxDD, trades, raw vs smoothed fitness, neighbour scores.
- Overfitting diagnostics (TRAIN only): PBO with lambda histogram, IS-vs-OOS performance degradation slope, DSR (family N and global N), MinBTL vs the 4 years available, expected max Sharpe from noise for that N.
- TEST: finalist vs parent Sharpe/CAGR/MaxDD, TEST-minus-TRAIN Sharpe decay; explicitly state "one look, frozen list".

## Sources
- Bailey, Borwein, Lopez de Prado, Zhu, "The Probability of Backtest Overfitting", J. Computational Finance (2017): https://papers.ssrn.com/abstract=2326253 ; https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting
- R `pbo` package README: https://ftp.fau.de/cran/web/packages/pbo/readme/README.html ; fynance PBO docs: https://fynance.readthedocs.io/en/latest/generated/fynance.research.pbo.html
- Deflated Sharpe ratio: https://en.wikipedia.org/wiki/Deflated_Sharpe_ratio ; Bailey & Lopez de Prado (2014), J. Portfolio Management
- Bailey et al., "Pseudo-Mathematics and Financial Charlatanism": https://carmamaths.org/jon/backtest.pdf ; https://scholarworks.wmich.edu/math_pubs/40/
- Plateau / parameter selection: https://harbourfrontquant.substack.com/p/overfitting-and-parameter-selection
- Robust GA optimisation of trading systems: https://riuma.uma.es/entities/publication/ac540a3a-138e-4ccf-8f4f-c798b7bdc803
