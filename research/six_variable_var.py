"""
SIX-VARIABLE JOINT-PAYOUT VAR (payout ratio as an endogenous variable).

Extends the 5-variable model (var_model.py / baseline_perturbations.py) by adding
log(payout ratio) as a 6th VAR variable, so payout is forecast jointly with
cape_yield/bond_yield/cpi/equity_vol/bond_yield_vol instead of being plugged into
Step 2 as a constant or latest-observed value.

Design choices (per project guidance):
  - payout enters in LOG form (strictly positive, mean ~0.60) — consistent with
    how cape_yield/equity_vol/bond_yield_vol are already logged.
  - lag sweep: 1, 2, 3, 6, 12, 18 — extends the existing 6/12/18 grid down to
    very low lags, since the meeting notes flagged VAR(1) as lowest-RMSE in one
    sweep and parsimony is a stated project priority.
  - Step 2 uses the VAR's OWN forecasted payout path (not latest/expanding),
    since the point of this test is making payout genuinely endogenous.

Everything else held at the baseline_perturbations.py primary config: mixed
transform, price-vol-real equity vol, trailing-30yr nominal earnings growth,
1926 train start, nominal target aligned at the same origin.

Compares each 6-variable lag run against the existing 5-variable baseline at
the same lag, using the identical evaluation protocol (same target definition,
same OOS dates, same compounding) per the meeting's "one common evaluation
protocol" requirement.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

HORIZON = 120
OOS = pd.Timestamp('1960-01-01')
TRAIN_START = '1926-01-01'
LAG_GRID = [1, 2, 3, 6, 12, 18]

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
c = pd.read_csv('constructed variables - Shiller_clean (1).csv', parse_dates=['date']).set_index('date')

# payout ratio on the SAME earnings basis as CAPE (10-yr smoothed real earnings),
# instead of trailing-12m earnings. Trailing-12m E->0 in any earnings trough makes
# D/E explode mechanically (e.g. 2008-09: 0.31 -> 3.97), independent of the trough's
# cause or duration. The 10-yr basis is stable through 2008-09 (only ~3% dip) because
# it reflects sustainable/normalized earnings power, the same rationale Shiller uses
# for CAPE's own earnings smoothing.
df = df.set_index('date')
df['payout_10yrE'] = (c['dividend'].reindex(df.index) / df['real_earnings_10y'])
df = df.reset_index()

# ── corrected nominal target (same construction as baseline_perturbations.py) ──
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
# Step 2 earnings growth uses NOMINAL, 6-month-lagged earnings for real-time
# consistency (matches Davis et al.'s (2018) 6-mo E lag, line 117, and Branch B's series).
nom_earn = c['earnings_lag6']

def egrow(s, mode='expanding'):
    """Geometric nominal earnings growth. Default = EXPANDING window (team
    decision: use all origin-available history; avoid trailing-window selection
    bias). Returns an ANNUAL rate; Step 2 converts to a monthly compound rate."""
    s = s.dropna()
    if mode == 'trailing30':
        s = s.iloc[-360:]
    if len(s) < 24:
        return 0.045
    return (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1


def build_base_df():
    """5-variable columns common to both the 5-var baseline and the 6-var run."""
    v = pd.DataFrame({'date': df['date']})
    v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
    v['bond_yield']         = df['bond yield']
    v['yoy_cpi']            = df['yoy_cpi_lag2']
    v['log_equity_vol']     = np.log(df['price vol real'])
    v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
    v['log_payout']         = np.log(df['payout_10yrE'])
    v['cape_raw']           = df['CAPE_lag_adjusted']
    v = v.set_index('date')
    v['nom_earn'] = nom_earn.reindex(v.index)
    return v


def run(lags, six_var):
    """Run one lag order, either the 5-variable baseline or the 6-variable
    joint-payout model. Returns dict of RMSE/bias for 1960 and 1985 windows."""
    v = build_base_df()
    var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
                'log_equity_vol', 'log_bond_yield_vol']
    if six_var:
        var_cols = var_cols + ['log_payout']
    v = v.dropna(subset=var_cols + ['cape_raw'])

    rows = []
    for o in v.index[v.index >= OOS]:
        tr = v.loc[TRAIN_START:o, var_cols].dropna()
        if len(tr) < lags + 20:
            continue
        try:
            f = VAR(tr).fit(maxlags=lags, ic=None, trend='c')
        except Exception:
            continue
        fc = f.forecast(tr.values[-lags:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey

        if six_var:
            # payout is the last column; VAR forecasts it in log space
            payout_path = np.exp(fc[:, var_cols.index('log_payout')])
        else:
            # exogenous: latest observed payout ratio (10yr-E basis), held constant
            latest = df.loc[df['date'] <= o, 'payout_10yrE'].dropna()
            const_payout = float(latest.iloc[-1]) if len(latest) else 0.50
            payout_path = np.full(HORIZON, const_payout)

        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = egrow(v.loc[:o, 'nom_earn'])
        g_monthly = (1 + g) ** (1 / 12) - 1   # correct monthly compound rate (not g/12)
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g_monthly + ey[t] * payout_path[t] / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target.get(o, np.nan)})

    r = pd.DataFrame(rows).set_index('o')
    out = {}
    for wl, ws in [('1960', OOS), ('1985', pd.Timestamp('1985-01-01'))]:
        s = r[r.index >= ws].dropna(subset=['rz']); e = s['fc'] - s['rz']
        out[wl] = (np.sqrt((e ** 2).mean()) * 100, e.mean() * 100, len(s))
    return out


# ── 40-YEAR CONVERGENCE CHECK for the 6-variable model (per convergence gate: verify
#    convergence BEFORE trusting return RMSE) ──
def convergence_check(lags):
    v = build_base_df()
    var_cols = ['log_cape_yield', 'bond_yield', 'yoy_cpi',
                'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
    v = v.dropna(subset=var_cols + ['cape_raw'])
    train_full = v[var_cols].dropna()
    fitted = VAR(train_full).fit(maxlags=lags, ic=None, trend='c')
    fc_long = fitted.forecast(train_full.values[-lags:], steps=480)
    hist_means = train_full.mean()
    rows = []
    for j, col in enumerate(var_cols):
        hist_val = hist_means[col]
        fc_end = fc_long[-1, j]
        is_log = col.startswith('log_')
        tol = 0.30 if is_log else max(0.15 * abs(hist_val), 1e-6)
        rows.append((col, hist_val, fc_end, abs(fc_end - hist_val) < tol))
    return rows


print("=" * 86)
print("SIX-VARIABLE JOINT-PAYOUT VAR  vs  5-VARIABLE BASELINE (exogenous latest payout)")
print("payout = dividend / 10yr-smoothed real earnings (same basis as CAPE), LOG form")
print("Step 2 uses the VAR's own forecasted payout path")
print("all else fixed: mixed transform / price_real vol / trailing-30yr nominal growth / 1926 start")
print("=" * 86)
print(f"{'lags':<6}{'variant':<10}{'n(1960)':>8}{'RMSE60':>9}{'bias60':>9}"
      f"{'n(1985)':>9}{'RMSE85':>9}{'bias85':>9}")

results = {}
for lags in LAG_GRID:
    for six in (False, True):
        o = run(lags, six)
        results[(lags, six)] = o
        variant = '6-var' if six else '5-var'
        print(f"{lags:<6}{variant:<10}{o['1960'][2]:>8}{o['1960'][0]:>8.2f}%"
              f"{o['1960'][1]:>+8.2f}%{o['1985'][2]:>9}{o['1985'][0]:>8.2f}%{o['1985'][1]:>+8.2f}%")

print("-" * 86)
print("Delta (6-var minus 5-var), RMSE since 1985, positive = 6-var worse:")
for lags in LAG_GRID:
    d = results[(lags, True)]['1985'][0] - results[(lags, False)]['1985'][0]
    print(f"  lags={lags:<4} d1985={d:+.2f}pp")

print()
print("=" * 86)
print("40-YEAR CONVERGENCE CHECK — 6-variable model (the project's convergence gate)")
print("=" * 86)
for lags in [3, 12]:
    print(f"\n-- lags={lags} --")
    for col, hist_val, fc_end, ok in convergence_check(lags):
        print(f"  {col:<18} hist_mean={hist_val:8.4f}  40yr_forecast={fc_end:8.4f}  "
              f"{'OK' if ok else 'CHECK'}")
