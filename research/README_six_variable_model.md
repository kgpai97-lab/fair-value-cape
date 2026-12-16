# Fair-Value CAPE — Final Model Bundle

Self-contained bundle for the final two-step Fair-Value CAPE model (an extension of Davis et al., 2018).

## Contents
- `fair_value_cape_final.ipynb` — the locked model, runs end-to-end.
- `constructed variables - data (3) copy.csv` — VAR Step-1 inputs (CAPE, real
  bond yield, CPI, volatilities, payout, expected inflation).
- `constructed variables - Shiller_clean (1).csv` — Shiller-derived prices,
  dividends, earnings used for the return target and Step-2 earnings growth.

## How to run
1. Put all three files in the same folder.
2. `pip install numpy pandas matplotlib nbformat jupyter`
3. Open the notebook and Run All (or:
   `jupyter nbconvert --to notebook --execute --inplace fair_value_cape_final.ipynb`).

## Model summary
- Step 1: mean-targeted 6-variable VAR(3) forecasting CAPE earnings yield 120m ahead;
  every variable reverts to its origin-available historical mean (convergence gate).
- Step 2: nominal sum-of-parts; earnings growth = expanding real growth compounded
  with origin expected inflation; payout forecast endogenously.
- Result: RMSE ~4.08% (since 1960), ~5.40% (since 1985); beats the historical-average
  benchmark at both windows; convergence gate passes exactly.

Includes appendices comparing VAR(3) vs VAR(12) and three payout treatments, plus
the actual-vs-forecast chart and the sum-of-parts error decomposition.
