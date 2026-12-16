"""
QUICK CHECK: is Branch B's low RMSE mainly due to the 43-year earnings-growth
window (a choice selected on realized RMSE, which the project's rule prohibits)?

Reproduces Branch B's main spec as closely as our data allows:
  raw Shiller CAPE | mean-targeted VAR(12) | 0.90 shrink | latest payout D/E(lag6)
and toggles ONLY the Step 2 earnings-growth window:
    43yr  (his choice)   vs   expanding  (defensible, selection-bias-free)
Everything else identical. If the 43yr window is the lever, expanding should
raise RMSE toward our model's level.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

LAGS = 12
SHRINK = 0.90
HORIZON = 120
OOS = pd.Timestamp('1960-01-01')
OOS85 = pd.Timestamp('1985-01-01')
EVAL_END = pd.Timestamp('2006-12-01')
TRAIN_START = pd.Timestamp('1926-01-01')

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

px = c['sp500_price']; div_m = c['dividend'] / 12.0
mtr = (px + div_m) / px.shift(1) - 1.0
def fwd(m, h=HORIZON):
    o = pd.Series(index=m.index, dtype=float); val = m.values
    for i in range(len(val) - h):
        w = val[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            o.iloc[i] = np.prod(1 + w) ** 0.1 - 1
    return o
target_ret = fwd(mtr)
earn_lag6 = c['earnings_lag6']

# Branch B's state vector: raw CAPE earnings yield + the same 4 macro/vol vars.
v = pd.DataFrame({'date': df['date']})
v['ey']         = 1.0 / df['cape']                 # RAW Shiller CAPE (his choice)
v['bond_yield'] = df['bond yield']
v['yoy_cpi']    = df['yoy_cpi_lag2']
v['equity_vol'] = df['price vol real']
v['bond_vol']   = df['bond_yield_delta_vol']
v['payout']     = df['dividend'] / df['earnings_lag6'] if 'dividend' in df.columns else np.nan
v['cape_raw']   = df['cape']
v = v.set_index('date')
# his payout = dividend / earnings_lag6, from Shiller file
v['payout'] = (c['dividend'] / c['earnings_lag6']).reindex(v.index)
v['earn_lag6'] = earn_lag6.reindex(v.index)

# transforms matching his notebook: log ey, log1p on yields/cpi, log vols
def transform(a):
    out = np.empty_like(a, dtype=float)
    out[:, 0] = np.log(a[:, 0])
    out[:, 1] = np.log1p(a[:, 1])
    out[:, 2] = np.log1p(a[:, 2])
    out[:, 3] = np.log(a[:, 3])
    out[:, 4] = np.log(a[:, 4])
    return out
def inverse(a):
    out = np.empty_like(a, dtype=float)
    out[:, 0] = np.exp(a[:, 0]); out[:, 1] = np.expm1(a[:, 1])
    out[:, 2] = np.expm1(a[:, 2]); out[:, 3] = np.exp(a[:, 3]); out[:, 4] = np.exp(a[:, 4])
    return out

STATE = ['ey', 'bond_yield', 'yoy_cpi', 'equity_vol', 'bond_vol']
v = v.dropna(subset=STATE + ['cape_raw', 'payout'])
v = v[(v['ey'] > 0) & (v['equity_vol'] > 0) & (v['bond_vol'] > 0)
      & (v['bond_yield'] > -1) & (v['yoy_cpi'] > -1)]


def fit_targeted(vals, mu, lags, shrink):
    n, k = vals.shape; dev = vals - mu
    X = np.empty((n - lags, lags * k))
    for lag in range(lags):
        X[:, lag * k:(lag + 1) * k] = dev[lags - 1 - lag: n - 1 - lag]
    return np.linalg.lstsq(X, dev[lags:], rcond=None)[0] * shrink

def forecast_targeted(vals, coefs, mu, steps, lags):
    hist = list(vals[-lags:]); out = []
    for _ in range(steps):
        lagged = np.asarray(hist[-lags:][::-1])
        pred = mu + (lagged - mu).ravel() @ coefs
        out.append(pred); hist.append(pred)
    return np.asarray(out)

def egrow(s, mode, years=43):
    s = s.dropna()
    if mode == 'trailing':
        s = s.tail(years * 12 + 1)
    if len(s) < 24:
        return 0.045
    months = len(s) - 1
    return (s.iloc[-1] / s.iloc[0]) ** (1 / months) - 1   # MONTHLY rate (his convention)


def run(growth_mode):
    rows = []
    for o in v.index[(v.index >= OOS) & (v.index <= EVAL_END)]:
        tr = v.loc[TRAIN_START:o, STATE].dropna()
        if len(tr) < LAGS + 20:
            continue
        vals = transform(tr.values); mu = vals.mean(axis=0)
        coefs = fit_targeted(vals, mu, LAGS, SHRINK)
        fc = inverse(forecast_targeted(vals, coefs, mu, HORIZON, LAGS))
        ey = fc[:, 0]
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g_m = egrow(v.loc[:o, 'earn_lag6'], growth_mode)      # already MONTHLY
        pay = v.loc[:o, 'payout'].dropna()
        payout = float(pay.iloc[-1]) if len(pay) else 0.5
        pe = np.r_[cn, 1.0 / ey]
        pe_change = pe[1:] / pe[:-1] - 1
        mr = pe_change + g_m + payout * ey / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target_ret.get(o, np.nan)})
    r = pd.DataFrame(rows).set_index('o')
    out = {}
    for wl, ws in [('1960', OOS), ('1985', OOS85)]:
        s = r[r.index >= ws].dropna(subset=['rz']); e = s['fc'] - s['rz']
        out[wl] = (np.sqrt((e**2).mean())*100, e.mean()*100, len(s))
    return out


print("=" * 74)
print("BRANCH B SPEC (raw CAPE, targeted VAR(12), 0.90 shrink) — growth window swap")
print("=" * 74)
print(f"{'growth window':<22}{'RMSE60':>10}{'bias60':>10}{'RMSE85':>10}{'bias85':>10}")
for label, mode in [('43-year (his)', 'trailing'), ('expanding (defensible)', 'expanding')]:
    o = run(mode)
    print(f"{label:<22}{o['1960'][0]:>9.2f}%{o['1960'][1]:>+9.2f}%"
          f"{o['1985'][0]:>9.2f}%{o['1985'][1]:>+9.2f}%")
print("\nOur mean-targeted 6-var VAR(3), expanding growth (for reference): "
      "RMSE85 ~ 6.58%")
