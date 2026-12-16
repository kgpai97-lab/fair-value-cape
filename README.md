# Fair-Value CAPE: Forecasting 10-Year U.S. Stock Returns

A summer 2026 research project that forecasts 10-year U.S. stock returns with a two-step "fair-value" CAPE model,
building on Davis et al. (2018). The model's real-time forecasts are compared with the two standard benchmarks: the
historical-average return and a simple Shiller CAPE regression.

## Motivation

Long-horizon expected returns are a direct input to strategic asset allocation for retirement and institutional
portfolios. Shiller's CAPE (cyclically adjusted price-to-earnings) ratio is the most widely used valuation signal
for them, usually through a linear regression of future 10-year returns on the current CAPE.

That regression fits history well but has forecast poorly in real time since the mid-1980s. CAPE has drifted upward
since then, and a static regression implicitly assumes CAPE will revert to one fixed historical level. In practice,
real-time CAPE forecasts since 1985 have been worse than simply assuming the historical average return.

The project tests a different hypothesis: **CAPE mean-reverts conditionally**. Its fair value depends on the economic
environment (real interest rates, inflation and market volatility), so the level CAPE reverts to moves over time.

## Approach

**Step 1: forecast valuation with a VAR.** A vector autoregression (VAR) jointly forecasts five monthly state
variables 120 months ahead. Each variable depends on its own recent past and on the recent past of the others:

| Variable | Construction | Role |
|---|---|---|
| CAPE earnings yield | log(1 / CAPE), raw Shiller CAPE | Valuation state; the forecast target of Step 1 |
| Real 10-year bond yield | 10-year Treasury yield minus expected inflation (rolling AR(12) on CPI, lagged 1 month) | Discount rate / bond alternative |
| Inflation | Year-over-year CPI inflation, lagged 2 months for publication delay | Macro regime |
| Equity volatility | Trailing 12-month standard deviation of real price returns, through *t*−2 | Equity risk |
| Bond volatility | Trailing 12-month standard deviation of changes in the real yield, through *t*−1 | Rate risk |

The final model is an unrestricted VAR(3) with a free intercept. The lag order of 3 was chosen on information
criteria, coefficient stability across sub-samples and parsimony, not on forecast accuracy; Davis et al. (2018) use
12 lags. All 564 recursive estimates are stable (largest companion root below 1).

**Step 2: build the return from its parts.** Each month of the 10-year horizon is compounded as

> monthly return = percentage change in valuation (P/E) + earnings growth + dividend yield

- **Valuation change** comes from the Step 1 forecast path of the earnings yield.
- **Earnings growth** is the trailing 20-year geometric growth rate of nominal earnings, using earnings lagged six
  months. A 20-year window is long enough to smooth business cycles and is supported by the return-decomposition
  literature (Ferreira & Santa-Clara, 2011).
- **Dividend yield** is the forecast earnings yield times the latest observable payout ratio (dividend over
  6-month-lagged earnings), held constant over the horizon.

## Evaluation design

- **Strictly real time.** At every forecast origin the model is re-estimated using only data available at that
  date. Training starts in January 1926 and expands each month; future returns are used only for scoring.
- **Forecast origins:** monthly, January 1960 to December 2006 (564 forecasts).
- **Target:** annualized 10-year nominal total return of the S&P composite, from Shiller's total-return index.
- **Benchmarks:**
  - *Naive historical mean*: the average of all 10-year returns already realized at the origin.
  - *Recursive simple Shiller*: the nominal 10-year return regressed on the CAPE level, re-estimated monthly
    using only realized returns.
- **Significance:** Diebold-Mariano tests against the historical mean with squared-error loss. A Newey-West
  variance (bandwidth 119 months, 83 for the shorter post-2000 window) corrects for overlapping 10-year returns.

## Results

Root-mean-square error (RMSE) of annualized 10-year return forecasts:

| Model | Since 1960 | Since 1985 | Since 2000 |
|---|---|---|---|
| **Two-step VAR(3) model** | **3.8%\*\*\*** | **4.9%** | **2.5%\*\*** |
| Naive historical mean | 5.8% | 6.2% | 6.5% |
| Recursive simple Shiller | 5.5% | 7.8% | 7.2% |

`**` p < 0.05, `***` p < 0.01 (Diebold-Mariano vs. the historical mean; p = 0.009, 0.359 and 0.036).

- **The two-step model has the lowest error in every window.** Since 1960 it cuts RMSE from 5.8% to 3.8%, a
  statistically significant improvement over the historical mean.
- **Simple Shiller does not meaningfully beat the historical mean.** Since 1985 and since 2000 it is significantly
  worse (p = 0.030 and 0.008).
- **The model tracks the direction of returns.** Its forecasts correlate 0.77 with realized returns since 1960 and
  0.90 since 1985, while the historical mean is negatively correlated with them.

## Limitations

- **Post-1985 improvement is not statistically significant** (p = 0.36). Overlapping 10-year returns leave only a
  handful of independent observations in any window, so tests have little power.
- **Forecasts are too low on average.** Bias is −1.7 percentage points since 1960 and −3.9 since 1985. The model
  expects CAPE to move back toward its fair value; when valuations stayed high, as in the late 1990s, it
  under-forecast returns.
- **The benchmark's form matters.** A Shiller regression on the earnings yield (1/CAPE) instead of the CAPE level
  scores 3.8% / 5.1% / 1.9%, close to the two-step model. The table uses the CAPE-level regression, which is the
  conventional benchmark.
- The model does not capture structural changes in index composition, such as the rising technology weight since
  the 1990s.

## Repository contents

- **`reproduction/`**: reproduces every number in the results table.
  - `fair_value_cape_var3_main_model.ipynb`: the final model and the historical-mean benchmark. It includes an automated check against the expected RMSEs.
  - `benchmarks_and_significance.ipynb`: the simple Shiller benchmark, the Diebold-Mariano tests, the 1/CAPE
    sensitivity, and a check that all nine table cells match.
  - See `reproduction/README.md` for the full specification.
- **`research/`**: model-development work. It includes an alternative six-variable, mean-targeted VAR
  (`fair_value_cape_six_variable.ipynb`); sweeps over lag order, payout treatment and earnings-growth windows;
  convergence and mean-reversion checks; CUSUM and Diebold-Mariano tests; and a write-up,
  `model_validation_gates.md` (the checks each variable and choice had to pass). Scripts read the CSV files in the
  same folder. These are working files from model selection; the final model is the one in `reproduction/`.

## How to run

```bash
cd reproduction
pip install -r requirements.txt ipykernel
jupyter lab
```

Open `fair_value_cape_var3_main_model.ipynb` and run all cells (a few minutes). Then run
`benchmarks_and_significance.ipynb`, which runs the main notebook itself.

## Data

All inputs are built from Robert Shiller's public U.S. stock market dataset: S&P composite prices, dividends and
earnings, CPI, CAPE and the 10-year Treasury yield, monthly from 1871 to June 2026.

## References

- Arnott, R. D., & Asness, C. S. (2003). Surprise! Higher dividends = higher earnings growth. *Financial Analysts
  Journal*, 59(1), 70-87.
- Bogle, J. C., & Nolan, M. W. (2015). Occam's razor redux: Establishing reasonable expectations for financial market
  returns. *The Journal of Portfolio Management*, 42(1), 119-134.
- Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for testing the constancy of regression relationships
  over time. *Journal of the Royal Statistical Society: Series B*, 37(2), 149-192.
- Davis, J. H., Aliaga-Díaz, R., Ahluwalia, H., & Tolani, R. (2018). Improving U.S. stock return forecasts: A
  "fair-value" CAPE approach. *The Journal of Portfolio Management*, 44(3), 43-55.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
  Statistics*, 13(3), 253-263.
- Ferreira, M. A., & Santa-Clara, P. (2011). Forecasting stock market returns: The sum of the parts is more than the
  whole. *Journal of Financial Economics*, 100(3), 514-537.
- Shiller, R. J. U.S. stock market data (online dataset). https://shillerdata.com
