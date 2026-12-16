# Fair-Value CAPE VAR(3) Main Model

This is the updated self-contained class handoff. Keep the notebook and `data/` folder together.

## Files

- `fair_value_cape_var3_main_model.ipynb`
- `data/var_model_inputs.csv`
- `data/shiller_ie_data_clean.csv`
- `requirements.txt`

## Run

1. Create a clean Python environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Open the notebook and run all cells from top to bottom.

The package was validated with Python 3.14.2 and the exact dependency versions listed in `requirements.txt`.

## Main specification

- Unrestricted five-state VAR(3) with a free intercept; no mean target or shrinkage.
- Expanding training starts 1926-01; recursive evaluation-window OOS origins are 1960-01 through 2006-12.
- Raw Shiller CAPE enters as log CAPE earnings yield.
- Expected inflation uses the prepared raw AR(12) series shifted one month. The notebook rebuilds real 10-year yield as nominal GS10 minus expected inflation.
- CPI is lag-safe year-over-year inflation; real yield and CPI use `log1p` transforms.
- Equity volatility is the trailing 12-month standard deviation of real-price returns through `t-2`.
- Bond volatility is the trailing 12-month standard deviation of real-yield changes through `t-1`.
- Earnings growth is trailing 20-year geometric nominal growth using earnings lagged six months.
- Payout is the latest current dividend divided by earnings lagged six months and is held over the 120-month horizon.
- Step 2 compounds the full 120-month direct nominal sum-of-parts return path.

## Expected evaluation-window results

- Since 1960: RMSE `3.8082%`, bias `-1.7185` pp, correlation `0.7723`.
- Since 1985: RMSE `4.9482%`, bias `-3.9050` pp, correlation `0.9040`.
- Since 2000: RMSE `2.4555%`, bias `-1.7787` pp, correlation `0.8473`.

The notebook contains automated RMSE-reproduction and recursive-VAR stability checks.

## Scope and timing

Only origin-observable inputs enter forecasts. Future realized returns are used only for evaluation. The included input history extends through June 2026, but the notebook's reported historical evaluation ends at the evaluation-window origin of December 2006.

VAR(3) is the promoted low-order main model. The unrestricted VAR(12) of Davis et al. (2018) remains the lag-order benchmark.

## Companion notebook: benchmarks and significance

`benchmarks_and_significance.ipynb` runs the main notebook, then rebuilds the rest of the final deck's results table:

- **Recursive simple Shiller** (5.5% / 7.8% / 7.2%): Davis et al.'s (2018) Equation (1), nominal 10-year return regressed on the
  CAPE level, with the same target, origins, 1926 training start and raw CAPE as the two-step model. Only realized
  return labels are used at each origin.
- **Diebold-Mariano tests** vs. the naive historical mean: squared-error loss, Newey-West bandwidth 119/119/83,
  two-sided (p = 0.009 / 0.359 / 0.036, which gives `***` / none / `**`).
- A check that all nine cells of the results table match the deck.
- Sensitivity: a Shiller regression on 1/CAPE instead of CAPE scores 3.8% / 5.1% / 1.9%.

Running it in Jupyter also needs `ipykernel`.
