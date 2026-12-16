"""
One-variable comparison ("change one thing at a time"):
    Earnings-growth assumption in Step 2 — EXPANDING WINDOW vs TRAILING 30-YEAR.

Everything else is held fixed at the primary config used in var_model.py:
    transform mode = 'mixed', equity_vol = 'price_real', VAR(12), horizon 120m,
    expanding OOS window from 1960, nominal returns, payout ratio = 0.50.

Only the `delta_e` term (monthly earnings growth) changes between runs.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

# ── settings (identical to var_model.py primary config) ──
LAGS, HORIZON = 12, 120
TRAIN_START, OOS_START = pd.Timestamp('1926-01-01'), pd.Timestamp('1960-01-01')
PAYOUT_RATIO = 0.50

df = pd.read_csv('constructed variables - data (2).csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

# Build the 'mixed' / 'price_real' VAR dataset (cape_yield first).
vdf = pd.DataFrame({'date': df['date']})
vdf['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
vdf['bond_yield']         = df['bond yield']           # level (can go negative)
vdf['yoy_cpi']            = df['yoy_cpi_lag2']         # level (can go negative)
vdf['log_equity_vol']     = np.log(df['price vol real'])
vdf['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
vdf['real_earnings_10y']  = df['real_earnings_10y']
vdf['cape_raw']           = df['CAPE_lag_adjusted']
var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
            'log_equity_vol', 'log_bond_yield_vol']
vdf = vdf.set_index('date')
vdf = vdf.dropna(subset=var_cols + ['cape_raw'])

realized = df.set_index('date')['realized_return'].rename('realized_nominal')


def earnings_growth(series_up_to_now, method):
    """Annualized earnings growth (decimal) using real_earnings_10y up to 'now'."""
    sub = series_up_to_now.dropna()
    if method == 'trailing30':
        sub = sub.iloc[-360:]              # last 30 years of monthly obs
    if len(sub) < 24:
        return 0.04
    n_months = len(sub) - 1
    return (sub.iloc[-1] / sub.iloc[0]) ** (12 / n_months) - 1


def run(method):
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
        g = earnings_growth(vdf.loc[:origin, 'real_earnings_10y'], method)

        pe_full = np.concatenate([[float(cape_now)], pe_path])
        mret = np.empty(HORIZON)
        for t in range(HORIZON):
            pct_pe = (pe_full[t + 1] - pe_full[t]) / pe_full[t]
            mret[t] = pct_pe + g / 12 + ey_path[t] * PAYOUT_RATIO / 12
        ann = np.prod(1 + mret) ** (1.0 / 10.0) - 1.0
        rows.append({'origin': origin,
                     'target': origin + pd.DateOffset(months=HORIZON),
                     'fc': ann, 'g': g})

    res = pd.DataFrame(rows)
    res = res.merge(realized.reset_index().rename(columns={'date': 'target'}),
                    on='target', how='left')
    scor = res.dropna(subset=['realized_nominal'])
    err = scor['fc'] - scor['realized_nominal']
    return {'rmse': np.sqrt((err ** 2).mean()), 'bias': err.mean(),
            'n': len(scor), 'res': res.set_index('origin')}


def windowed(res, start):
    s = res[res.index >= start].dropna(subset=['realized_nominal'])
    e = s['fc'] - s['realized_nominal']
    return np.sqrt((e ** 2).mean()), e.mean(), len(s)


exp_r = run('expanding')
t30_r = run('trailing30')

print("=" * 70)
print("EARNINGS GROWTH: expanding window vs trailing 30-year")
print("(all else fixed: mixed / price_real / VAR12 / payout 0.50 / nominal)")
print("=" * 70)
print(f"{'method':<14}{'window':<14}{'n':>5}{'RMSE':>9}{'bias':>9}")
for label, r in [('expanding', exp_r), ('trailing30', t30_r)]:
    for wlabel, wstart in [('since 1960', OOS_START), ('since 1985', pd.Timestamp('1985-01-01'))]:
        rmse, bias, n = windowed(r['res'], wstart)
        print(f"{label:<14}{wlabel:<14}{n:>5}{rmse*100:>8.2f}%{bias*100:>+8.2f}%")
print("-" * 70)
print(f"Davis et al. (2018) reference RMSE since 1985 ~ 4.1%")

# Show how different the two growth assumptions actually are over time.
g_exp = exp_r['res']['g']
g_t30 = t30_r['res']['g']
print(f"\nEarnings-growth assumption (annual), summary over OOS origins:")
print(f"  expanding : mean {g_exp.mean()*100:5.2f}%  range [{g_exp.min()*100:.2f}%, {g_exp.max()*100:.2f}%]")
print(f"  trailing30: mean {g_t30.mean()*100:5.2f}%  range [{g_t30.min()*100:.2f}%, {g_t30.max()*100:.2f}%]")
print(f"  mean abs diff between the two: {(g_exp - g_t30).abs().mean()*100:.2f} pp")
