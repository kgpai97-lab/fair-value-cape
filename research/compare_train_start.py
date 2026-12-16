"""
One-variable comparison ("change one thing at a time"):
    VAR TRAINING START — 1926 (consistent with Davis et al. (2018)) vs 1902 (max available data).

The data file begins 1871, but the five VAR variables only ALL exist from
1902-05 (real bond yield starts 1901-04, bond-yield vol 1902-05). So 1902 is
the earliest the VAR can actually fit. Davis et al. (2018) use an initial window of
1926-1959; this script tests whether using the extra ~24 years (1902-1925)
to estimate the VAR dynamics changes out-of-sample accuracy.

Everything else held fixed at the primary config:
    transform = mixed, equity_vol = price_real, VAR(12), horizon 120m,
    expanding OOS from 1960, expanding-window earnings growth,
    latest payout ratio (div_payout), nominal returns.

Only TRAIN_START changes between the two runs. OOS origins (1960+) are
identical, so both are scored on exactly the same forecast dates.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

LAGS, HORIZON = 12, 120
OOS_START = pd.Timestamp('1960-01-01')

df = pd.read_csv('constructed variables - data (2).csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

# Build 'mixed' / 'price_real' VAR dataset (cape_yield first).
vdf = pd.DataFrame({'date': df['date']})
vdf['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
vdf['bond_yield']         = df['bond yield']
vdf['yoy_cpi']            = df['yoy_cpi_lag2']
vdf['log_equity_vol']     = np.log(df['price vol real'])
vdf['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
vdf['real_earnings_10y']  = df['real_earnings_10y']
vdf['cape_raw']           = df['CAPE_lag_adjusted']
vdf['payout_ratio']       = df['div_payout']
var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol']
vdf = vdf.set_index('date').dropna(subset=var_cols + ['cape_raw'])

# Earliest month all five VAR variables exist (the true data floor).
DATA_FLOOR = vdf.index.min()
print(f"Earliest month all 5 VAR variables present: {DATA_FLOOR.date()}")
print(f"(real bond yield + bond-yield vol are the binding constraint)\n")

realized = df.set_index('date')['realized_return'].rename('realized_nominal')


def expanding_growth(s):
    sub = s.dropna()
    if len(sub) < 24:
        return 0.04
    return (sub.iloc[-1] / sub.iloc[0]) ** (12 / (len(sub) - 1)) - 1


def latest_payout(s):
    sub = s.dropna()
    return float(sub.iloc[-1]) if len(sub) else 0.50


def run(train_start):
    ts = pd.Timestamp(train_start)
    oos_dates = vdf.index[vdf.index >= OOS_START]
    rows = []
    for origin in oos_dates:
        train = vdf.loc[ts:origin, var_cols].dropna()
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
        payout = latest_payout(vdf.loc[:origin, 'payout_ratio'])

        pe_full = np.concatenate([[float(cape_now)], pe_path])
        mret = np.empty(HORIZON)
        for t in range(HORIZON):
            pct_pe = (pe_full[t + 1] - pe_full[t]) / pe_full[t]
            mret[t] = pct_pe + g / 12 + ey_path[t] * payout / 12
        ann = np.prod(1 + mret) ** (1.0 / 10.0) - 1.0
        rows.append({'origin': origin,
                     'target': origin + pd.DateOffset(months=HORIZON),
                     'fc': ann, 'n_train': len(train)})

    res = pd.DataFrame(rows).merge(
        realized.reset_index().rename(columns={'date': 'target'}),
        on='target', how='left').set_index('origin')
    return res


def windowed(res, start):
    s = res[res.index >= start].dropna(subset=['realized_nominal'])
    e = s['fc'] - s['realized_nominal']
    return np.sqrt((e ** 2).mean()), e.mean(), len(s)


runs = {'1926 (Davis et al.)': run('1926-01-01'),
        '1902 (max data)': run('1902-01-01')}

print("=" * 72)
print("VAR TRAIN START: 1926 (Davis et al. window) vs 1902 (all available data)")
print("(all else fixed: mixed / price_real / VAR12 / expanding growth /")
print(" latest payout / nominal; identical OOS origins from 1960)")
print("=" * 72)
print(f"{'train start':<18}{'window':<14}{'n':>5}{'RMSE':>9}{'bias':>9}")
for label, r in runs.items():
    for wl, ws in [('since 1960', OOS_START), ('since 1985', pd.Timestamp('1985-01-01'))]:
        rmse, bias, n = windowed(r, ws)
        print(f"{label:<18}{wl:<14}{n:>5}{rmse*100:>8.2f}%{bias*100:>+8.2f}%")
print("-" * 72)
print("Davis et al. (2018) reference RMSE since 1985 ~ 4.1%")

# How much extra training history does 1902 give at a couple of OOS origins?
print("\nTraining-sample size at selected OOS origins (months):")
for origin in [pd.Timestamp('1960-01-01'), pd.Timestamp('1985-01-01'),
               pd.Timestamp('2010-01-01')]:
    n26 = runs['1926 (Davis et al.)'].loc[origin, 'n_train'] if origin in runs['1926 (Davis et al.)'].index else None
    n02 = runs['1902 (max data)'].loc[origin, 'n_train'] if origin in runs['1902 (max data)'].index else None
    print(f"  {origin.date()}:  1926-start = {n26}   1902-start = {n02}")
