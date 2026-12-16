"""
Fair-Value CAPE: VAR Step 1 + Step 2 Implementation
Two-step model of Davis et al. (2018)

Step 1: 5-variable VAR(12) in log form, expanding-window OOS
         → forecasts CAPE earnings yield 120 months ahead
Step 2: Sum-of-parts return imputation
         → monthly returns compounded geometrically over 120 months
"""

# ── Libraries we use (each "import" loads an external toolbox) ──
# pandas  : works with tables of data (like a spreadsheet in code). We call it "pd".
# numpy   : fast math on arrays/lists of numbers (logs, means, etc.). We call it "np".
# VAR     : the statistical model itself, from the statsmodels package.
# warnings: lets us silence non-critical warning messages so the output stays clean.
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')   # hide harmless warnings printed by statsmodels

# ─────────────────────────────────────────────────────────────
# 0. DATA LOADING AND PREPARATION
# ─────────────────────────────────────────────────────────────

# Read the CSV file into a table called `df` (short for "dataframe").
# parse_dates=['date'] tells pandas to treat the 'date' column as real calendar
# dates (not plain text), so we can sort and filter by time later.
df = pd.read_csv('constructed variables - data (2).csv',
                 parse_dates=['date'])
# Put the rows in chronological order, oldest first.
# reset_index(drop=True) just renumbers the rows 0,1,2,... after sorting.
df = df.sort_values('date').reset_index(drop=True)

# ── Variable definitions (Davis et al. (2018), Appendix) ────
#
# cape_yield      : 1/CAPE with 6-month earnings lag (CAPE_Yield_lag_adjusted)  [LOG]
# bond_yield      : real 10-yr bond yield level (nominal − inflation exp.)       [LEVEL]
# yoy_cpi         : YoY CPI inflation rate, decimal, 2-month lag (yoy_cpi_lag2)  [LEVEL]
# equity_vol      : realized real S&P 500 price volatility, trailing 12 months  [LOG]
# bond_yield_vol  : realized volatility of changes in real bond yield           [LOG]
#
# TRANSFORM CHOICE (data (2).csv, per 2026-06-19 project notes):
#   bond_yield and yoy_cpi take NEGATIVE values, so they cannot be logged and
#   enter the VAR in LEVELS. This also matches the project guidance to keep
#   economically meaningful level relationships and mean-reversion behavior
#   (CAPE-yield <-> real-yield cointegration) rather than forcing log/differences.
#   The three strictly-positive variables (cape_yield, equity_vol, bond_yield_vol)
#   are log-transformed as before.

# ── Model settings (these are just named numbers we reuse below) ──
# In Python, `NAME = value` stores a value under a name so we can refer to it
# later. Writing them once here means we change them in one place if needed.
LAGS        = 12            # VAR lag order: how many past months feed each forecast
HORIZON     = 120           # forecast horizon in months (10 years = the model's target)
SANITY_HRZ  = 480           # longer horizon used only for the 40-year sanity check

# Training start: Davis et al. (2018) use January 1926–December 1959 as the initial window.
# With your data starting 1902, we respect that convention.
TRAIN_START = '1926-01-01'
OOS_START   = '1960-01-01'   # out-of-sample period begins here

# ─────────────────────────────────────────────────────────────
# TRANSFORM EXPERIMENT
# ─────────────────────────────────────────────────────────────
# Davis et al. (2018) state all five variables enter "in logarithmic form", but two of
# them — real 10-yr bond yield and YoY CPI inflation — take NEGATIVE values in
# this sample, so log is undefined as written. We test three resolutions and
# compare OOS RMSE + 40-yr mean-reversion, then report the evidence:
#
#   'mixed'      : log the 3 strictly-positive vars; bond_yield & yoy_cpi in
#                  LEVELS (they go negative, so log is undefined as written).
#                  Statistically standard; departs from the literal wording of Davis et al. (2018).
#   'log_shift'  : log(x - min(x) + eps) for bond_yield & yoy_cpi so all five
#                  are "in log" like Davis et al. (2018). Matches the wording but injects
#                  an arbitrary, sign-dependent nonlinearity into those two.
#
# NOTE: CAPE earnings yield, equity vol, and bond-yield vol are ALWAYS log in
# every mode — they are strictly positive, Davis et al. (2018) log them, and Step 2
# relies on exp() of the CAPE-yield forecast path. The ONLY variables that
# differ across modes are bond_yield and yoy_cpi (the ones that go negative).
# An "all-levels" mode would be identical to 'mixed' for these two and would
# break Step 2's exp() reconstruction, so it is intentionally not included.
MODES = ['mixed', 'log_shift']
LOG_SHIFT_EPS = 1e-3        # cushion above zero before logging shifted vars

# ─────────────────────────────────────────────────────────────
# EQUITY-VOLATILITY EXPERIMENT
# ─────────────────────────────────────────────────────────────
# Davis et al. (2018) reference "Realized S&P 500 price volatility, over trailing
# 12 months", but an alternative definition uses RETURN volatility (see notes,
# Action Item #3: test both, match Davis et al. (2018) convention). The 4th VAR variable
# can therefore be one of:
#   'price_real'    : real S&P price volatility, trailing 12m   (Davis et al. (2018))
#   'price_nominal' : nominal S&P price volatility, trailing 12m
#   'returns'       : return volatility, trailing 12m           (alternative definition)
# All three are strictly positive, so they enter the VAR in LOG form in every
# transform mode (same treatment as before).
# A "dictionary" ({...}) maps a short nickname (left) to the actual CSV column
# name (right). E.g. asking for 'price_real' gives us the 'price vol real' column.
EQUITY_VOL_OPTIONS = {
    'price_real'    : 'price vol real',
    'price_nominal' : 'price vol nominal',
    'returns'       : 'returns vol nominal',
}
# A "list" ([...]) is just an ordered collection. This is the set of equity-vol
# definitions we loop over and compare further below.
EQUITY_VOL_MODES = ['price_real', 'price_nominal', 'returns']

# Raw source columns (the equity-vol column is chosen per run; here we keep all
# candidates so the common dropna sample is identical across equity-vol choices).
raw_vars = {
    'cape_yield'    : 'CAPE_Yield_lag_adjusted',   # 6-month lag already applied
    'bond_yield'    : 'bond yield',                 # real 10-yr yield level (note space)
    'yoy_cpi'       : 'yoy_cpi_lag2',               # YoY CPI, decimal, 2-month lag
    'bond_yield_vol': 'bond_yield_delta_vol',       # vol of changes in real yield
}

# `.values()` pulls the right-hand CSV column names out of a dictionary, and `+`
# joins two lists together. So `_required` is the full list of columns that must
# have data for a row to be usable.
_required = (list(raw_vars.values())
             + list(EQUITY_VOL_OPTIONS.values()))   # require all equity-vol cands

# Select just the columns we need into a new table `df_var`.
# df[[ ...list of column names... ]] picks those columns; .copy() makes an
# independent copy so we don't accidentally change the original `df`.
df_var = df[['date'] + list(raw_vars.values())
            + list(EQUITY_VOL_OPTIONS.values())
            + ['real_earnings_10y', 'cape', 'CAPE_lag_adjusted']].copy()

# Drop any row that is missing data in a required column (early years have gaps).
# `dropna(subset=...)` removes rows with blanks in those columns; the result is
# the longest stretch of dates where every variable is available.
df_var = df_var.dropna(subset=_required).reset_index(drop=True)


# `def` defines a reusable function. This one takes a column of numbers (`series`)
# and returns its natural logarithm. We use logs because they tame extreme spikes
# and make growth proportional (see the comments at the top of the file).
def to_log(series, name):
    # log is undefined for zero/negative numbers, so we check first and stop with
    # a clear error message rather than producing silent "NaN" (not-a-number) values.
    if (series <= 0).any():
        raise ValueError(f"Variable '{name}' has non-positive values; cannot log-transform.")
    return np.log(series)         # np.log = natural logarithm, applied to every value


def build_var_df(mode, equity_vol='price_real'):
    """
    Build the VAR dataset for a given transform mode and equity-vol choice.
    Returns (df_indexed_by_date, var_cols, log_vars_set).
    'cape_yield' is always log; the equity-vol and bond-yield-vol vars are always
    log; only bond_yield and yoy_cpi change between transform modes. The equity
    vol SOURCE column changes with `equity_vol` ('price_real'/'price_nominal'/'returns').
    """
    # Start a fresh table `out` that holds just the date column for now;
    # we add one transformed variable-column at a time below.
    out = pd.DataFrame({'date': df_var['date']})

    # Look up which CSV column to use for equity volatility this run.
    ev_col = EQUITY_VOL_OPTIONS[equity_vol]

    # These three variables are always positive, so we log them in every mode.
    # CAPE yield: always log (strictly positive, needed by Step 2 exp()).
    out['log_cape_yield']     = to_log(df_var['CAPE_Yield_lag_adjusted'], 'cape_yield')
    out['log_equity_vol']     = to_log(df_var[ev_col],                    'equity_vol')
    out['log_bond_yield_vol'] = to_log(df_var['bond_yield_delta_vol'],    'bond_yield_vol')

    # Keep track of which columns are in log form (a "set" is a list with no
    # duplicates). We use this later to interpret the forecasts correctly.
    log_vars = {'log_cape_yield', 'log_equity_vol', 'log_bond_yield_vol'}

    # Short nicknames for the two tricky variables (they can go negative).
    by = df_var['bond yield']
    cpi = df_var['yoy_cpi_lag2']

    # Handle the two negative-capable variables differently depending on `mode`.
    # `if/elif/else` picks exactly one branch based on the value of `mode`.
    if mode == 'mixed':
        # Keep them as-is (in "levels"), since logs would fail on negatives.
        out['bond_yield'] = by.values
        out['yoy_cpi']    = cpi.values
        bond_col, cpi_col = 'bond_yield', 'yoy_cpi'   # remember the column names
    elif mode == 'log_shift':
        # Shift each series up so its smallest value is just above zero, THEN log.
        # (by.min() is the minimum; LOG_SHIFT_EPS is a tiny cushion above zero.)
        out['log_bond_yield'] = np.log(by - by.min() + LOG_SHIFT_EPS).values
        out['log_yoy_cpi']    = np.log(cpi - cpi.min() + LOG_SHIFT_EPS).values
        bond_col, cpi_col = 'log_bond_yield', 'log_yoy_cpi'
        log_vars |= {'log_bond_yield', 'log_yoy_cpi'}  # `|=` adds these to the set
    else:
        # Guard against typos: stop with a clear error if `mode` is unexpected.
        raise ValueError(f"Unknown mode: {mode}")

    # Also carry along two raw columns that Step 2 needs (not part of the VAR
    # itself, just stored alongside): smoothed earnings and the P/E (CAPE) level.
    out['real_earnings_10y'] = df_var['real_earnings_10y'].values
    out['cape_raw']          = df_var['CAPE_lag_adjusted'].values

    # Make 'date' the row label (index). After this, we can look up a row by its
    # date, e.g. out.loc['1990-01-01'].
    out = out.set_index('date')

    # The exact 5 columns (in order) that go INTO the VAR model. CAPE yield is
    # deliberately first — Step 2 relies on it being column 0.
    var_cols = ['log_cape_yield', bond_col, cpi_col,
                'log_equity_vol', 'log_bond_yield_vol']

    # A function "returns" its results to whoever called it. Here we hand back
    # three things at once: the table, the column list, and the log-vars set.
    return out, var_cols, log_vars


# ─────────────────────────────────────────────────────────────
# STEP 2 HELPER: EXPANDING-WINDOW EARNINGS GROWTH
# ─────────────────────────────────────────────────────────────

def expanding_earnings_growth(log_df_full, current_date):
    """
    Compute the expanding-window average annual earnings growth rate
    from the start of the sample up to current_date.
    Uses real_earnings_10y (smoothed 10-yr average earnings).
    Returns annualized growth rate (decimal).
    """
    # Take the earnings column from the start of the data up to `current_date`.
    # `.loc[:current_date, 'real_earnings_10y']` slices rows by date; dropna()
    # removes blanks.
    sub = log_df_full.loc[:current_date, 'real_earnings_10y'].dropna()
    if len(sub) < 24:            # len() = number of rows; need at least ~2 years
        return 0.04              # not enough history yet → use a 4% fallback
    # Compound annual growth rate from first to last earnings value.
    # `.iloc[-1]` is the last value, `.iloc[0]` is the first. `** ` is "to the
    # power of", and dividing the exponent by years turns total growth into a
    # per-year rate. Subtracting 1 converts a ratio (e.g. 1.04) to a rate (0.04).
    n_months = len(sub) - 1
    growth = (sub.iloc[-1] / sub.iloc[0]) ** (12 / n_months) - 1
    return growth


# ─────────────────────────────────────────────────────────────
# 3. PIPELINE (Step 1 OOS loop + Step 2 imputation + eval + sanity)
#    Runs once per transform mode so modes can be compared.
# ─────────────────────────────────────────────────────────────

oos_start   = pd.Timestamp(OOS_START)
train_start = pd.Timestamp(TRAIN_START)

# Realized 10-yr returns for evaluation (mode-independent).
realized = (df.set_index('date')[['realized_return', 'stock_real_return']]
              .rename(columns={'realized_return': 'realized_nominal',
                               'stock_real_return': 'realized_real'}))

PAYOUT_RATIO = 0.50   # TODO: replace with expanding-window D/E if available


def run_pipeline(mode, equity_vol='price_real', verbose=False):
    """Run the full two-step pipeline for one transform mode + equity-vol choice.
    Returns dict with rmse, bias, n, eval_df, fc_long_df, and reversion table."""
    # Build the model dataset for this mode + equity-vol choice (see function above).
    vdf, var_cols, log_vars = build_var_df(mode, equity_vol=equity_vol)
    # A safety check: `assert` stops the program if the condition is false. We rely
    # on CAPE yield being the first column, so we verify it here.
    assert var_cols[0] in ('log_cape_yield',), "CAPE yield must be column 0 in log space"

    # The dates we make forecasts FROM (every month from OOS_START onward).
    # `vdf.index >= oos_start` produces True/False for each row; using it inside
    # vdf.index[...] keeps only the dates where it is True.
    oos_dates = vdf.index[vdf.index >= oos_start]
    results = []                    # an empty list we will fill with one row per forecast

    # ── EXPANDING-WINDOW LOOP ──
    # "Expanding window" = at each month we re-train the model using ALL data up to
    # that month (the window grows over time), mimicking what an analyst could have
    # known in real time. `for origin in oos_dates:` repeats the block once per date.
    for origin in oos_dates:
        # Training data = every row from the fixed start up to the current `origin`.
        train = vdf.loc[train_start:origin, var_cols].dropna()
        if len(train) < LAGS + 20:  # skip if we don't have enough months yet
            continue                # `continue` jumps to the next date in the loop

        # `try/except` runs the risky code and, if it errors, handles it gracefully
        # instead of crashing the whole run.
        try:
            # Fit (estimate) the VAR on the training data. maxlags=12 uses 12 months
            # of history; trend='c' includes a constant (intercept) term.
            fitted = VAR(train).fit(maxlags=LAGS, ic=None, trend='c')
        except Exception as e:
            if verbose:
                print(f"  VAR fit failed at {origin.date()}: {e}")
            continue

        # STEP 1 — forecast the next 120 months.
        # The model needs the last 12 months as a starting point. `.values[-LAGS:]`
        # takes the final 12 rows as raw numbers; forecast() projects 120 steps ahead.
        last_obs = train.values[-LAGS:]
        fc = fitted.forecast(last_obs, steps=HORIZON)   # result shape: 120 rows x 5 cols

        # `fc[:, 0]` = column 0 of the forecast (the CAPE earnings-yield path, in log).
        # np.exp undoes the log to get the actual yield; 1/yield gives the P/E path.
        ey_path = np.exp(fc[:, 0])      # forecasted earnings-yield path (120 values)
        pe_path = 1.0 / ey_path         # corresponding price/earnings (P/E) path

        # STEP 2 — turn the forecasted P/E path into a stock-return forecast.
        # First, today's actual P/E (the starting point for the path).
        cape_now = vdf.loc[origin, 'cape_raw']
        if pd.isna(cape_now) or cape_now <= 0:   # pd.isna = "is this value blank?"
            continue
        pe_now = float(cape_now)
        g = expanding_earnings_growth(vdf, origin)   # long-run earnings growth rate

        # Glue today's P/E onto the front of the forecast path → 121 values total.
        # np.concatenate joins arrays; np.zeros(120) makes a list of 120 zeros to fill.
        pe_full = np.concatenate([[pe_now], pe_path])
        monthly_returns = np.zeros(HORIZON)
        # Build each month's return from three pieces (Davis et al.'s (2018) "sum of parts"):
        for t in range(HORIZON):        # t goes 0,1,2,...,119 (each future month)
            pct_delta_pe = (pe_full[t + 1] - pe_full[t]) / pe_full[t]   # % change in P/E
            delta_e      = g / 12                                       # monthly earnings growth
            dp           = ey_path[t] * PAYOUT_RATIO / 12               # monthly dividend yield
            monthly_returns[t] = pct_delta_pe + delta_e + dp           # total monthly return

        # Compound the 120 monthly returns, then express as an annual rate.
        # np.prod multiplies (1+r) for all months; **(1/10) takes the 10th root
        # (since 120 months = 10 years); -1 converts back to a rate.
        ann_return = np.prod(1 + monthly_returns) ** (1.0 / 10.0) - 1.0

        # Save this forecast as one row (a dictionary of named values) in `results`.
        results.append({
            'forecast_origin': origin,
            'target_date'    : origin + pd.DateOffset(months=HORIZON),
            'ann_return_fc'  : ann_return,
            'pe_now'         : pe_now,
            'ey_120m'        : ey_path[-1],
            'earnings_growth': g,
            'n_train_obs'    : len(train),
        })

    # Turn the list of forecast-rows into a table, labelled by the forecast date.
    results_df = pd.DataFrame(results).set_index('forecast_origin')

    # ── Compare forecasts against what ACTUALLY happened (to score accuracy) ──
    # `merge` is like a spreadsheet VLOOKUP: it lines up our forecasts with the
    # realized 10-year returns by matching on `target_date` (the date the forecast
    # was aiming at). how='left' keeps all our forecasts even if a realized value
    # is missing (recent forecasts have no 10-year outcome yet).
    eval_df = results_df.reset_index()
    eval_df['target_date'] = pd.to_datetime(eval_df['target_date'])
    eval_df = eval_df.merge(realized.reset_index().rename(columns={'date': 'target_date'}),
                            on='target_date', how='left').set_index('forecast_origin')

    # `.notna()` flags rows that DO have a realized return. We only score those.
    has_real = eval_df['realized_nominal'].notna()
    if has_real.sum() > 0:          # .sum() counts the True flags
        # Forecast error = predicted minus actual, for the scorable rows.
        err  = eval_df.loc[has_real, 'ann_return_fc'] - eval_df.loc[has_real, 'realized_nominal']
        # RMSE (root-mean-square error): square the errors, average, square-root.
        # Lower is better. It's the headline accuracy number.
        rmse = float(np.sqrt((err ** 2).mean()))
        bias = float(err.mean())    # average error: positive = we over-predict
    else:
        rmse = bias = np.nan        # np.nan = "not a number" placeholder for "no data"

    # ── 40-YEAR SANITY CHECK ──
    # Fit the VAR once on ALL available data and forecast 480 months (40 yrs) out.
    # A healthy model should drift back toward each variable's historical average
    # over such a long horizon; if it shoots off instead, something is wrong.
    train_full = vdf[var_cols].dropna()
    fitted_full = VAR(train_full).fit(maxlags=LAGS, ic=None, trend='c')
    fc_long = fitted_full.forecast(train_full.values[-LAGS:], steps=SANITY_HRZ)
    hist_means = train_full.mean()      # the historical average of each column

    # For each variable, compare its 40-year forecast endpoint to its historical
    # mean and record whether it "reverted" (came close enough).
    reversion = []
    for j, col in enumerate(var_cols):  # enumerate gives position `j` AND name `col`
        hist_val = hist_means[col]      # historical average
        fc_end   = fc_long[-1, j]       # last forecast value ([-1] = last row)
        space    = 'log' if col in log_vars else 'level'
        # How close counts as "reverted": 0.30 for log variables; for level
        # variables, 15% of the mean's size (so the tolerance scales with units).
        tol      = 0.30 if col in log_vars else max(0.15 * abs(hist_val), 1e-6)
        # Append a tuple (a fixed group of values): name, space, mean, endpoint, OK?
        reversion.append((col, space, hist_val, fc_end, abs(fc_end - hist_val) < tol))

    # Build a list of future month-dates for the 40-year forecast, then wrap the
    # forecast numbers in a labelled table. freq='MS' = "month start" dates.
    fc_dates = pd.date_range(train_full.index[-1], periods=SANITY_HRZ + 1, freq='MS')[1:]
    fc_long_df = pd.DataFrame(fc_long, index=fc_dates, columns=var_cols)
    # Add human-readable versions of the CAPE-yield forecast (undo the log, then
    # invert to get the implied CAPE ratio).
    fc_long_df['cape_yield_level']   = np.exp(fc_long_df['log_cape_yield'])
    fc_long_df['cape_ratio_implied'] = 1.0 / fc_long_df['cape_yield_level']

    # Hand back everything the rest of the script needs, bundled in a dictionary
    # so the caller can pick out results by name (e.g. result['rmse']).
    return {
        'mode': mode, 'equity_vol': equity_vol, 'rmse': rmse, 'bias': bias,
        'n': int(has_real.sum()), 'n_forecasts': len(results_df), 'eval_df': eval_df,
        'fc_long_df': fc_long_df, 'reversion': reversion,
        'var_cols': var_cols, 'log_vars': log_vars,
        'train_full': train_full, 'hist_means': hist_means,
    }


def plot_long_horizon(res, fname='var_long_horizon_paths.png'):
    """Per-variable: historical series + long-run historical mean + 30-40yr
    forecast path, all in each variable's own modeling space. This is the
    sanity-check plot — the forecast should drift back toward the
    historical-average line; if it does not, suspect a code/transform/stability
    issue (minutes: VAR Long-Horizon Sanity Check)."""
    import matplotlib
    matplotlib.use('Agg')          # file output, no display needed
    import matplotlib.pyplot as plt

    var_cols = res['var_cols']
    hist     = res['train_full']
    means    = res['hist_means']
    fc       = res['fc_long_df']

    n = len(var_cols)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.6 * n), sharex=True)
    for ax, col in zip(axes, var_cols):
        ax.plot(hist.index, hist[col], color='steelblue', lw=0.8, label='history')
        ax.plot(fc.index, fc[col], color='crimson', lw=1.4,
                label=f'{SANITY_HRZ//12}-yr forecast')
        ax.axhline(means[col], color='black', ls='--', lw=1.0,
                   label='historical mean')
        space = 'log' if col in res['log_vars'] else 'level'
        ok    = dict((r[0], r[4]) for r in res['reversion'])[col]
        ax.set_title(f"{col}  ({space})   reverts: {'OK' if ok else 'CHECK'}",
                     fontsize=10, loc='left')
        ax.legend(fontsize=7, loc='upper left', ncol=3)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Long-horizon VAR sanity check — mode '{res['mode']}', "
                 f"equity_vol '{res['equity_vol']}'\n"
                 f"Forecast paths should revert toward the historical-mean line",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    return fname


# ─────────────────────────────────────────────────────────────
# 4. EXPERIMENT GRID: transform mode  x  equity-vol definition
# ─────────────────────────────────────────────────────────────

PRIMARY_MODE = 'mixed'        # transform convention used for saved outputs
PRIMARY_EVOL = 'price_real'   # equity-vol definition used for saved outputs

print("=" * 72)
print("EXPERIMENT GRID — VAR over transform mode x equity-volatility definition")
print(f"Train start {TRAIN_START} | OOS start {OOS_START} | horizon {HORIZON}m")
print("Equity vol: price_real / price_nominal (Davis et al. (2018)) vs returns (alternative definition)")
print("=" * 72)

# `runs` is a dictionary that will store every result, looked up by the pair
# (mode, equity_vol). The nested loops below run the model for EVERY combination:
# 2 transform modes × 3 equity-vol definitions = 6 runs in total.
runs = {}   # keyed by (mode, equity_vol)
for mode in MODES:                      # outer loop: each transform mode
    for evol in EQUITY_VOL_MODES:       # inner loop: each equity-vol definition
        # Run the whole pipeline for this combination and store the result.
        res = runs[(mode, evol)] = run_pipeline(mode, equity_vol=evol)
        # Count how many of the variables reverted (r[4] is the True/False flag).
        nrev = sum(r[4] for r in res['reversion'])
        # Print a one-line summary. The `:<9`, `:5.2f`, `*100` etc. just control
        # number formatting (width, decimals, and turning 0.068 into 6.80%).
        print(f"  mode={mode:<9} equity_vol={evol:<13} "
              f"RMSE={res['rmse']*100:5.2f}%  bias={res['bias']*100:+5.2f}%  "
              f"reverts={nrev}/{len(res['reversion'])}")

# ── EQUITY-VOL focus: hold transform = PRIMARY_MODE, compare the three vol defs
print("\n" + "=" * 72)
print(f"EQUITY-VOLATILITY COMPARISON  (transform mode fixed = '{PRIMARY_MODE}')")
print("(Davis et al. (2018) reference: ~4.1% RMSE since 1985)")
print("-" * 72)
print(f"{'equity_vol':<14} {'source column':<22} {'eval_n':>7} {'RMSE %':>8} {'bias %':>8} {'reverts':>9}")
for evol in EQUITY_VOL_MODES:
    r = runs[(PRIMARY_MODE, evol)]
    nrev = sum(x[4] for x in r['reversion'])
    print(f"{evol:<14} {EQUITY_VOL_OPTIONS[evol]:<22} {r['n']:>7} "
          f"{r['rmse']*100:>7.2f}% {r['bias']*100:>+7.2f}% {nrev:>4}/{len(r['reversion'])}")

# Pick the equity-vol definition with the lowest (best) RMSE. `min(..., key=...)`
# finds the smallest item; the `lambda` is a tiny throwaway function that tells
# min what number to compare (here, each option's RMSE).
best_evol = min(EQUITY_VOL_MODES, key=lambda e: runs[(PRIMARY_MODE, e)]['rmse'])
print(f"\nLowest OOS RMSE equity-vol definition (mode '{PRIMARY_MODE}'): "
      f"'{best_evol}' ({runs[(PRIMARY_MODE, best_evol)]['rmse']*100:.2f}%)")
print("  price_real/price_nominal = Davis et al. (2018) convention;  "
      "returns = alternative definition.")

# ── Save outputs for the primary (chosen) configuration ──
# Pull out the one run we treat as the main result, then write its tables to CSV
# files (`.to_csv` saves a table to disk so you can open it in Excel).
primary = runs[(PRIMARY_MODE, PRIMARY_EVOL)]
primary['eval_df'].to_csv('var_step2_forecasts.csv')
primary['fc_long_df'].to_csv('var_sanity_check_40yr.csv')

# ── Long-horizon sanity-check PLOTS (priority before refining Step 2)
plot_file = plot_long_horizon(primary)

print()
print("=" * 72)
print(f"Output files saved (primary = mode '{PRIMARY_MODE}', equity_vol '{PRIMARY_EVOL}'):")
print("  var_step2_forecasts.csv   — OOS forecast + realized return columns")
print("  var_sanity_check_40yr.csv — 40-yr long-horizon forecast paths")
print(f"  {plot_file} — per-variable history + hist-mean + {SANITY_HRZ//12}yr forecast")
print()
print("NEXT STEPS:")
print("  1. [DONE] Long-horizon sanity-check plots written to", plot_file)
print("  2. Run RMSE comparison vs. Shiller CAPE regression benchmark")
print("  3. Run Diebold-Mariano test vs. historical mean")
print("  4. Run CUSUM test on VAR residuals")
print("  5. Review PAYOUT_RATIO constant — replace with expanding D/E if you have dividends")
print("  6. Decide transform mode from the SUMMARY table above (Davis et al. (2018) say 'all log',")
print("     but bond_yield & yoy_cpi go negative — to be reviewed).")
