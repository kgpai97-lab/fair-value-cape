"""
BASELINE + ONE-FACTOR-AT-A-TIME PERTURBATIONS, on the CORRECTED pipeline.

Type-B errors are already corrected and FROZEN into the baseline:
  - target = forward 10-yr annualized NOMINAL total return (reinvested dividends)
  - alignment = scored at the SAME origin t (no 120m misalignment)
  - earnings growth = NOMINAL (matches the nominal target)

Baseline design choices (growth = trailing-30yr, the strongest lever):
  - transform   = mixed (bond_yield, cpi in levels; rest log)
  - equity_vol  = price vol real
  - growth      = trailing 30-year window
  - payout      = latest available payout ratio
  - train start = 1926
  - lags        = 12

Each run perturbs exactly ONE design choice (ceteris paribus) and reports
1960/1985 RMSE and bias. This is the Type-A robustness sweep done correctly.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

HORIZON = 120
OOS = pd.Timestamp('1960-01-01')
EPS = 1e-3

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# ── corrected nominal target (frozen) ──
px = c['sp500_price']; div_m = c['dividend'] / 12.0
mtr = (px + div_m) / px.shift(1) - 1.0
def fwd(m, h=HORIZON):
    o = pd.Series(index=m.index, dtype=float); val = m.values
    for i in range(len(val) - h):
        w = val[i + 1:i + 1 + h]
        if not np.isnan(w).any():
            o.iloc[i] = np.prod(1 + w) ** 0.1 - 1
    return o
target = fwd(mtr)
nom_earn = c['earnings']; real_earn = c['real_earnings']

EVOL = {'price_real': 'price vol real', 'price_nominal': 'price vol nominal',
        'returns_nom': 'returns vol nominal', 'returns_real': 'returns vol real'}

def egrow(s, mode):
    s = s.dropna()
    if mode == 'trailing30':
        s = s.iloc[-360:]
    if len(s) < 24:
        return 0.045
    return (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1
def lpay(s, mode):
    s = s.dropna()
    if len(s) == 0:
        return 0.5
    if mode == 'constant':
        return 0.50
    if mode == 'latest_smooth':
        return float(s.iloc[-12:].mean())   # 12m-smoothed latest
    return float(s.iloc[-1])                 # latest


def run(transform='mixed', equity_vol='price_real', growth='trailing30',
        payout='latest', train_start='1926-01-01', lags=12):
    by = df['bond yield']; cpi = df['yoy_cpi_lag2']
    v = pd.DataFrame({'date': df['date']})
    v['log_cape_yield'] = np.log(df['CAPE_Yield_lag_adjusted'])
    if transform == 'mixed':
        v['bond_yield'] = by.values; v['yoy_cpi'] = cpi.values
        bcol, ccol = 'bond_yield', 'yoy_cpi'
    else:  # log_shift
        v['bond_yield'] = np.log((by - by.min() + EPS).values)
        v['yoy_cpi'] = np.log((cpi - cpi.min() + EPS).values)
        bcol, ccol = 'bond_yield', 'yoy_cpi'
    v['log_equity_vol'] = np.log(df[EVOL[equity_vol]])
    v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
    v['cape_raw'] = df['CAPE_lag_adjusted']; v['payout'] = df['div_payout']
    vc = ['log_cape_yield', bcol, ccol, 'log_equity_vol', 'log_bond_yield_vol']
    v = v.set_index('date')
    v['nom_earn'] = nom_earn.reindex(v.index); v['real_earn'] = real_earn.reindex(v.index)
    v = v.dropna(subset=vc + ['cape_raw'])
    egcol = 'real_earn' if growth == 'real' else 'nom_earn'

    rows = []
    for o in v.index[v.index >= OOS]:
        tr = v.loc[train_start:o, vc].dropna()
        if len(tr) < lags + 20:
            continue
        try:
            f = VAR(tr).fit(maxlags=lags, ic=None, trend='c')
        except Exception:
            continue
        fc = f.forecast(tr.values[-lags:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = egrow(v.loc[:o, egcol], growth); pay = lpay(v.loc[:o, 'payout'], payout)
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g / 12 + ey[t] * pay / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target.get(o, np.nan)})
    r = pd.DataFrame(rows).set_index('o')
    out = {}
    for wl, ws in [('1960', OOS), ('1985', pd.Timestamp('1985-01-01'))]:
        s = r[r.index >= ws].dropna(subset=['rz']); e = s['fc'] - s['rz']
        out[wl] = (np.sqrt((e ** 2).mean()) * 100, e.mean() * 100)
    return out


# Baseline + perturbations (each changes ONE factor)
experiments = [
    ('BASELINE (trailing-30yr growth)', dict()),
    ('  transform: log_shift',    dict(transform='log_shift')),
    ('  equity_vol: price_nom',   dict(equity_vol='price_nominal')),
    ('  equity_vol: returns_nom', dict(equity_vol='returns_nom')),
    ('  equity_vol: returns_real',dict(equity_vol='returns_real')),
    ('  growth: expanding',       dict(growth='expanding')),
    ('  payout: constant 0.50',   dict(payout='constant')),
    ('  payout: latest_smooth',   dict(payout='latest_smooth')),
    ('  train_start: 1902',       dict(train_start='1902-01-01')),
    ('  lags: 6',                 dict(lags=6)),
    ('  lags: 18',                dict(lags=18)),
]

print("=" * 78)
print("BASELINE=trailing-30yr growth + ONE-FACTOR PERTURBATIONS | Davis et al. (2018): 3.2%/4.1%")
print("=" * 78)
print(f"{'specification':<30}{'1960 RMSE':>11}{'1960 bias':>11}{'1985 RMSE':>11}{'1985 bias':>11}")
base = None
for label, kw in experiments:
    o = run(**kw)
    if base is None:
        base = o
    d60 = o['1960'][0] - base['1960'][0]
    d85 = o['1985'][0] - base['1985'][0]
    tag = '' if label.startswith('BASE') else f"  (d1985={d85:+.2f}pp)"
    print(f"{label:<30}{o['1960'][0]:>10.2f}%{o['1960'][1]:>+10.2f}%"
          f"{o['1985'][0]:>10.2f}%{o['1985'][1]:>+10.2f}%{tag}")
