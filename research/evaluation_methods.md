# Evaluating a strategy against buy-and-hold VOO (with many variants tried)

Scope: daily data 2020-01-01..2026, TRAIN = 2020-2023 (design and selection), TEST = 2024+ (touched once).
About 10 hand-built models plus evolved variants, scored against a VOO buy-and-hold baseline with the
same cash, costs and fill convention (decide on close, fill at the next open).

Notation: `r_t` is the strategy's daily simple return, `b_t` is VOO's daily return, `rf_t` is the daily risk-free
rate (`risk_free()` annual / 252), `e_t = r_t - rf_t` is the excess return, `a_t = r_t - b_t` is the active return,
`T` is the number of daily observations and `A = 252` is the annualisation factor.

---

## 1. Risk-adjusted metrics (absolute)

| Metric | Formula (daily inputs) | Notes |
|---|---|---|
| CAGR | `(E_T/E_0)^(A/T) - 1` | Report it next to the baseline's CAGR. |
| Ann. volatility | `std(r) * sqrt(A)` | Use the sample std with ddof=1. |
| **Sharpe (excess)** | `SR = mean(e)/std(e) * sqrt(A)` | Use excess returns in both numerator and denominator (Sharpe 1994). Our `metrics()` uses `std(daily)`; the difference is negligible. |
| **Sortino** | `mean(e) / DD * sqrt(A)`, with `DD = sqrt(mean(min(r_t - MAR, 0)^2))` over **all** T days | MAR = rf, or 0. Divide by T, not by the number of negative days (Sortino & Price 1994). |
| **Max drawdown** | `MDD = max_t (1 - E_t / max_{s<=t} E_s)` | |
| **Max DD duration** | longest run of days with `E_t < running peak` | Also report time-to-recover. Flag it if the drawdown has not recovered by the end of the sample. |
| **Calmar** | `CAGR / MDD` | Usually measured over 36 months. We use the full window. It is noisy because it depends on a single event. |
| **Ulcer index** | `UI = sqrt(mean(D_t^2))`, with `D_t = 100*(E_t/peak_t - 1)` | Martin & McCann (1989). It penalises both the depth and the length of drawdowns. |
| Ulcer Performance Index (Martin ratio) | `(CAGR - rf) / UI` | |
| **CVaR / expected shortfall 95%** | `ES_95 = -mean(r_t | r_t <= q_0.05(r))` | Historical method. Also report the 99% level. Compare it with VOO's ES. Acerbi & Tasche (2002). |
| Skew, excess kurtosis | sample moments of r | These feed into PSR and DSR. |

## 2. Benchmark-relative statistics (vs VOO)

- **CAPM regression**: `e_t = alpha + beta * (b_t - rf_t) + eps_t`. Annual alpha `= alpha_d * A`.
  Use HAC (Newey-West) standard errors with about 5-10 lags. The t-stat on alpha is a direct test of skill net of market exposure.
  Long-only stock models usually have beta near 1. Option and trend models can show low beta with positive alpha, which is the interesting case.
- **Tracking error**: `TE = std(a) * sqrt(A)`.
- **Information ratio**: `IR = mean(a) * A / TE`. Grinold & Kahn put good at about 0.5, very good at about 0.75, exceptional at 1.0 or more.
  Useful rule: `t-stat(active) ≈ IR * sqrt(years)`. With 4 TRAIN years, IR ≈ 1.0 is needed for t ≈ 2.
- **Up / down capture** (Morningstar method, monthly): over months with `b > 0`,
  `UpCap = [prod(1+r_m)^(1/n_up) - 1] / [prod(1+b_m)^(1/n_up) - 1]`. DownCap uses the same formula over months with `b < 0`.
  Good: UpCap/DownCap > 1. Defensive: DownCap < 80%.
- **Relative drawdown**: the max drawdown of the ratio `E_t / VOO_t`. It shows how long you would underperform the index.

## 3. Random-window and rolling analysis

A single 2020-2023 path depends heavily on the start date (the COVID crash in Mar-2020, then the 2022 bear market).
- **Random start / horizon**: draw K = 2,000 (start, horizon) pairs with horizons in {3, 6, 12, 24} months inside the window.
  For each pair, compute the strategy-minus-VOO total return and the Sharpe difference.
  Report the **win rate** `P(R_strat > R_VOO)` per horizon, the median excess, and the 10th-percentile excess (the "bad case").
  Windows overlap, so treat the win rate as descriptive and not as an independent p-value.
- **Rolling 12-month excess** (252-day window): plot `prod(1+r) - prod(1+b)` over the window. Report the share of windows with excess > 0,
  the worst rolling 12-month excess, and the rolling 12-month Sharpe difference.
- **Sub-period stability**: report each calendar year and each regime separately (2020 crash and recovery, 2021 bull, 2022 bear, 2023 recovery).
  A strategy should not get all of its edge from a single year.

## 4. Statistical significance

### 4.1 Probabilistic Sharpe Ratio (Bailey & López de Prado 2012)
Inputs are the non-annualised per-period Sharpe `SR^` (daily), skew `g3` and **raw** kurtosis `g4` (= 3 under a normal distribution):

```
PSR(SR*) = Phi( (SR^ - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR^ + (g4 - 1)/4 * SR^2) )
```
`SR*` is the hurdle on the same daily scale, for example 0 or VOO's daily Sharpe. Accept the result at PSR > 0.95.
Minimum track record length: `MinTRL = 1 + [1 - g3*SR^ + (g4-1)/4*SR^2] * (Phi^-1(0.95) / (SR^ - SR*))^2`.

### 4.2 Deflated Sharpe Ratio (Bailey & López de Prado 2014, JPM 40(5))
DSR is PSR with the hurdle set to the **expected maximum Sharpe of N unskilled trials**:

```
SR0 = sqrt(V[SR_n]) * ( (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e)) )
DSR = PSR(SR0) = Phi( (SR^ - SR0) * sqrt(T - 1) / sqrt(1 - g3*SR^ + (g4 - 1)/4 * SR^2) )
```
- `gamma ≈ 0.5772156649` (Euler-Mascheroni), `e` is Euler's number, and `N` is the number of **independent** trials.
- `V[SR_n]` is the cross-sectional variance of the (daily, non-annualised) Sharpe ratios of **all** trials tried.
  So the Sharpe of every evolved variant has to be logged, not only the winners.
- **Effective N**: variants are highly correlated. Cluster the trial return series by correlation (for example, hierarchical
  clustering on `sqrt(0.5*(1-rho))`, López de Prado 2019 "A Data Science Solution to the Multiple-Testing Crisis"),
  and set N = the number of clusters. Bounds: `N_eff ≈ rho_avg + (1 - rho_avg) * M` for M trials with average pairwise correlation `rho_avg`.
  Report DSR at both the conservative N (all trials) and N_eff.
- Accept the result when DSR > 0.95.

### 4.3 Bootstrap of the Sharpe difference (Ledoit & Wolf 2008)
- Resample **paired** daily `(r_t, b_t)` rows with the **stationary bootstrap** (Politis & Romano 1994) to keep both
  autocorrelation and cross-correlation. Choose the mean block length with Politis & White (2004) and the Patton-Politis-White (2009) correction
  (`arch.bootstrap.optimal_block_length`), which is usually about 5-20 days for daily equity returns. Use B = 5,000-10,000 resamples.
- Compute `Delta* = SR(r*) - SR(b*)` for each resample. Report:
  - `P(SR_strat > SR_VOO) = mean(Delta* > 0)`.
  - The 90% or 95% percentile CI of Delta (Ledoit-Wolf recommend a studentized interval; a percentile CI is fine for a screen).
  - CIs for CAGR excess, MDD and alpha using the same procedure.
- Declare superiority when the lower bound of the 90% CI is above 0, which is roughly a one-sided 95% test.

### 4.4 Data-snooping tests (context)
- **White's Reality Check (2000)**: H0 says that no model among the K candidates beats the benchmark. The statistic is
  `V = max_k sqrt(T) * mean(d_k)`, with `d_k,t` = performance differential (for example, the active return), and its null distribution comes from the stationary bootstrap of the re-centred `d`.
- **Hansen SPA (2005)**: studentizes each `d_k` and re-centres poor models less, so irrelevant losers do not dilute power.
  It is the recommended choice over the Reality Check. **Romano-Wolf StepM (2005)** goes further and identifies *which* models beat the benchmark.
- These tests only apply to the whole set of candidates that was searched, which is a good fit for "10 models + evolved variants vs VOO".
  The `arch` Python package implements `SPA`, `StepM` and `MCS`.

## 5. How practitioners turn these into a verdict
- Out-of-sample first: the selection is made on TRAIN only, and TEST is looked at once (Bailey et al. 2014, "Pseudo-mathematics and financial charlatanism";
  Harvey & Liu 2015 "Backtesting" suggest haircutting in-sample Sharpe by about 50% or more after multiple testing; Harvey, Liu & Zhu 2016 use a t > 3 hurdle for new factors).
- Probability of backtest overfitting (PBO via CSCV, Bailey, Borwein, López de Prado & Zhu 2017): split TRAIN into S = 16 blocks,
  then over all C(16,8) train/test combinations, find how often the best in-sample variant ranks below the median out of sample. PBO > 0.5 means the selection process is overfitting.
- Consistency matters more than a single number. Allocators look at the Sharpe/IR, drawdown and Ulcer relative to the benchmark, the rolling win rate, and the economic rationale together.
  Morningstar and Portfolio Visualizer present capture ratios, alpha/beta, Sortino, Calmar and Ulcer side by side for this reason.

## 6. Recommended verdict rule set for this project

Compute everything on **TRAIN** for selection. On **TEST**, recompute everything once for the final verdict, without re-selecting.
All comparisons use VOO buy-and-hold with the same start cash, cost model and fill timing.

**Gate 0 – sanity**: at least 2 years of data, more than 30 trades or rebalances (or a documented low-turnover design), no look-ahead (decide on close, fill next open), and costs included.

**Gate 1 – Beats VOO risk-adjusted (all required)**
1. `SR_strat - SR_VOO > 0` and bootstrap `P(SR_strat > SR_VOO) >= 0.80` (stationary bootstrap, B=5000, optimal block length).
2. `MDD_strat <= 1.10 * MDD_VOO` **or** `Ulcer_strat <= Ulcer_VOO`.
3. `ES95_strat <= 1.25 * ES95_VOO` (daily CVaR no more than 25% worse).

**Gate 2 – Robustness (at least 3 of 4)**
4. 12-month random-window win rate vs VOO >= 55% **and** median 12-month excess > 0.
5. Rolling 252-day excess return > 0 in >= 50% of windows. Worst rolling 12-month excess >= -15 pp.
6. No single calendar year contributes more than 60% of the cumulative excess return.
7. Up/Down capture ratio > 1.0 (or DownCap < 85% with UpCap > 70%).

**Gate 3 – Significance after multiple testing**
8. `PSR(SR* = SR_VOO,daily) >= 0.90`.
9. `DSR >= 0.95` with N = effective number of independent trials (clustered) and `V[SR]` from **all** logged trials.
   Report DSR at the raw trial count as a conservative check.
10. Optional or report-only: Hansen SPA p-value < 0.10 for the whole candidate set vs VOO (RC as a cross-check), plus CSCV PBO < 0.5.

**Verdict labels**
- **GENUINE EDGE**: Gates 0-3 all pass on TRAIN, and on TEST `SR_strat > SR_VOO` with a bootstrap 90% CI lower bound on `Delta SR` > -0.25 and MDD within Gate 1 (2).
- **PROMISING / NOT PROVEN**: Gates 0-2 pass, but Gate 3 fails (DSR < 0.95). This is the common case with 4 years of daily data:
  with T ≈ 1000 and many trials, an annual Sharpe edge of about 1 or more is needed to clear DSR.
- **RISK REDUCER**: lower Sharpe than VOO or similar, but MDD ≤ 0.7×VOO, Ulcer ≤ 0.7×VOO, and alpha t-stat > 0 (a defensive sleeve, not an outperformer).
- **NO EDGE**: fails Gate 1 on TRAIN, or TEST Sharpe falls below VOO by more than its bootstrap CI.
- **OVERFIT**: passes on TRAIN, but TEST Delta SR < 0 with P(SR_strat > SR_VOO) < 0.3 on TEST, or PBO > 0.5.

**Ranking within a label**: DSR first, then the bootstrap `P(SR > SR_VOO)`, then Calmar. Do not rank by raw return.

**Implementation notes**: use `scipy.stats.norm` for Phi; `arch.bootstrap.StationaryBootstrap`, `optimal_block_length`, `SPA` and `StepM`;
`statsmodels` OLS with `cov_type='HAC'` for alpha/beta. Log the daily return series of every variant evaluated so that N, N_eff and V[SR] are honest.

## Sources
- Bailey & López de Prado (2014), "The Deflated Sharpe Ratio", JPM 40(5): https://papers.ssrn.com/abstract=2460551
- Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier" (PSR, MinTRL), Journal of Risk 15(2), SSRN 1821643
- Bailey, Borwein, López de Prado & Zhu (2017), "The Probability of Backtest Overfitting", J. Computational Finance, SSRN 2326253
- Ledoit & Wolf (2008), "Robust performance hypothesis testing with the Sharpe ratio", JEF 15: https://uzh.ch/cmsssl/econ/dam/jcr:ffffffff-935a-b0d6-0000-00007214c2bc/jef_2008pdf.pdf
- Politis & Romano (1994) stationary bootstrap; Politis & White (2004); Patton, Politis & White (2009) correction: https://public.econ.duke.edu/~ap172/Patton_Politis_White_2009.pdf
- `arch` bootstrap docs: https://arch.readthedocs.io/en/latest/_modules/arch/bootstrap/base.html
- White (2000) "A Reality Check for Data Snooping", Econometrica 68; Hansen (2005) "A Test for Superior Predictive Ability", JBES 23: https://ageconsearch.umn.edu/record/19039/files/cp05pa01.pdf
- Romano & Wolf (2005) "Stepwise Multiple Testing as Formalized Data Snooping", Econometrica 73
- Harvey & Liu (2015) "Backtesting", JPM; Harvey, Liu & Zhu (2016) "...and the Cross-Section of Expected Returns", RFS
- Morningstar capture ratio definitions: https://awgmain.morningstar.com/webhelp/glossary_definitions/mutual_fund/Upside_Capture_Ratio.htm , https://awgmain.morningstar.com/webhelp/glossary_definitions/mutual_fund/Downside_Capture_Ratio.htm
- Ulcer Index (Martin & McCann 1989): https://th.tradingview.com/support/solutions/43000773115/
- Sortino & Price (1994) "Performance Measurement in a Downside Risk Framework", J. Investing; Acerbi & Tasche (2002) on expected shortfall
- Grinold & Kahn, *Active Portfolio Management* (IR rules of thumb)
