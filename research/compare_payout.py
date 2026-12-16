"""
One-variable comparison ("change one thing at a time"):
    Dividend yield in Step 2 — CONSTANT 0.50 payout  vs  LATEST PAYOUT RATIO.

Latest-payout method (simplified approach):
    At each forecast origin t, take the most recent payout ratio available
    (payout = dividend / earnings), hold it constant over the 120-month path,
    and set monthly dividend yield = payout_t * forecast_earnings_yield / 12.

Everything else fixed at the primary config: mixed / price_real / VAR(12),
horizon 120m, expanding OOS from 1960, expanding-window earnings growth,
nominal returns.

REQUIREMENT: a nominal dividend-per-share column in the CSV. Set DIV_COL to its
name. Payout ratio = dividend / earnings on the SAME (nominal) basis, trailing
12 months. If the column is absent the script says so and exits cleanly.
"""

import sys
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

# Payout ratio is supplied directly in the CSV (D/E from Shiller data).
PAYOUT_COL = 'div_payout'         # payout ratio = dividends / earnings

LAGS, HORIZON = 12, 120
TRAIN_START, OOS_START = pd.Timestamp('1926-01-01'), pd.Timestamp('1960-01-01')
CONST_PAYOUT = 0.50

df = pd.read_csv('constructed variables - data (2).csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

if PAYOUT_COL not in df.columns:
    print(f"[blocked] No '{PAYOUT_COL}' column in the CSV yet.")
    print(f"Available columns:\n  {list(df.columns)}")
    sys.exit(0)

# Payout ratio supplied directly (D/E from Shiller data).
df = df.assign(payout_ratio=df[PAYOUT_COL].where(lambda s: np.isfinite(s)))

# Build 'mixed' / 'price_real' VAR dataset (cape_yield first).
vdf = pd.DataFrame({'date': df['date']})
vdf['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
vdf['bond_yield']         = df['bond yield']
vdf['yoy_cpi']            = df['yoy_cpi_lag2']
vdf['log_equity_vol']     = np.log(df['price vol real'])
vdf['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
vdf['real_earnings_10y']  = df['real_earnings_10y']
vdf['cape_raw']           = df['CAPE_lag_adjusted']
vdf['payout_ratio']       = df['payout_ratio'].values
var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol']
vdf = vdf.set_index('date').dropna(subset=var_cols + ['cape_raw'])

realized = df.set_index('date')['realized_return'].rename('realized_nominal')


def expanding_growth(series_up_to_now):
    sub = series_up_to_now.dropna()
    if len(sub) < 24:
        return 0.04
    return (sub.iloc[-1] / sub.iloc[0]) ** (12 / (len(sub) - 1)) - 1


def latest_payout(series_up_to_now):
    """Most recent finite payout ratio at/<= origin; fallback to 0.50."""
    sub = series_up_to_now.dropna()
    return float(sub.iloc[-1]) if len(sub) else CONST_PAYOUT


def run(payout_mode):
    oos_dates = vdf.index[vdf.index >= OOS_START]
    rows = []
    for origin in oos_dates:
        train = vdf.loc[TRAIN_START:origin, var_cols].dropna()
        if len(train) < LAGS + 20:
            continue
        try:
            fitted = VAR(train).fit(maxlags=LAGS, ic=None, trend='c')
        except Exception:
            continue
        fc = fitted.forecast(train.values[-LAGS:], steps=HORIZON)
        ey_path = np.exp(fc[:, 0])
        pe_path = 1.0 / ey_path

        cape_now = vdf.loc[origin, 'cape_raw']
        if pd.isna(cape_now) or cape_now <= 0:
            continue
        g = expanding_growth(vdf.loc[:origin, 'real_earnings_10y'])
        if payout_mode == 'constant':
            payout = CONST_PAYOUT
        else:
            payout = latest_payout(vdf.loc[:origin, 'payout_ratio'])

        pe_full = np.concatenate([[float(cape_now)], pe_path])
        mret = np.empty(HORIZON)
        for t in range(HORIZON):
            pct_pe = (pe_full[t + 1] - pe_full[t]) / pe_full[t]
            mret[t] = pct_pe + g / 12 + ey_path[t] * payout / 12
        ann = np.prod(1 + mret) ** (1.0 / 10.0) - 1.0
        rows.append({'origin': origin,
                     'target': origin + pd.DateOffset(months=HORIZON),
                     'fc': ann, 'payout': payout})

    res = pd.DataFrame(rows).merge(
        realized.reset_index().rename(columns={'date': 'target'}),
        on='target', how='left').set_index('origin')
    return res


def windowed(res, start):
    s = res[res.index >= start].dropna(subset=['realized_nominal'])
    e = s['fc'] - s['realized_nominal']
    return np.sqrt((e ** 2).mean()), e.mean(), len(s)


const_res  = run('constant')
latest_res = run('latest')

print("=" * 70)
print("DIVIDEND YIELD: constant 0.50 payout  vs  latest payout ratio")
print("(all else fixed: mixed / price_real / VAR12 / expanding growth / nominal)")
print("=" * 70)
print(f"{'payout method':<18}{'window':<14}{'n':>5}{'RMSE':>9}{'bias':>9}")
for label, r in [('constant 0.50', const_res), ('latest payout', latest_res)]:
    for wl, ws in [('since 1960', OOS_START), ('since 1985', pd.Timestamp('1985-01-01'))]:
        rmse, bias, n = windowed(r, ws)
        print(f"{label:<18}{wl:<14}{n:>5}{rmse*100:>8.2f}%{bias*100:>+8.2f}%")
print("-" * 70)
print("Davis et al. (2018) reference RMSE since 1985 ~ 4.1%")

p = latest_res['payout']
print(f"\nLatest payout ratio across OOS origins: "
      f"mean {p.mean():.3f}  range [{p.min():.3f}, {p.max():.3f}]")
