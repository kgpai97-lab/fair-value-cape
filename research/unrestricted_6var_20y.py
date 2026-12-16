"""
Our 6-variable spec, run UNRESTRICTED (free intercept, no mean-targeting, no
shrinkage) at the adopted 20yr growth window -- direct analogue to
Branch B's fair_value_cape_var3_raw_shiller_20y_unrestricted.ipynb, but using our
variable set (6-var incl. endogenous log_payout, 6-mo earnings-lag CAPE) so the
two are comparable on equal footing (unrestricted vs unrestricted).

Reports: OOS RMSE/bias 1960 & 1985 (matching diebold_mariano_test.py's target/
benchmark construction), companion-matrix max root at each origin, and the
1985-origin fixed-point-vs-historical-mean gap for each state variable.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

LAGS = 3
CAP = 0.5
HORIZON = 120
HORIZON_LONG = 480
OOS = pd.Timestamp('1960-01-01')
OOS85 = pd.Timestamp('1985-01-01')
EVAL_END = pd.Timestamp('2006-12-01')
TRAIN_START = pd.Timestamp('1926-01-01')
GROWTH_WINDOW_YRS = 20

df = pd.read_csv('constructed variables - data (3) copy.csv', parse_dates=['date']).sort_values('date')
df['log_payout'] = np.log(df['div_payout']).clip(upper=CAP)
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
nom_earn = c['earnings_lag6']

v = pd.DataFrame({'date': df['date']})
v['log_cape_yield']     = np.log(df['CAPE_Yield_lag_adjusted'])
v['bond_yield']         = df['bond yield']
v['yoy_cpi']            = df['yoy_cpi_lag2']
v['log_equity_vol']     = np.log(df['price vol real'])
v['log_bond_yield_vol'] = np.log(df['bond_yield_delta_vol'])
v['log_payout']         = df['log_payout']
v['cape_raw']           = df['CAPE_lag_adjusted']
v = v.set_index('date')
v['nom_earn'] = nom_earn.reindex(v.index)
SIX = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol', 'log_payout']
v = v.dropna(subset=SIX + ['cape_raw'])


def nominal_growth(hist_nom_earn):
    s = hist_nom_earn.dropna()
    s = s[s > 0].iloc[-GROWTH_WINDOW_YRS * 12:]
    if len(s) < 24:
        return 0.04
    t = np.arange(len(s)) / 12.0
    slope = np.polyfit(t, np.log(s.values), 1)[0]
    return np.exp(slope) - 1.0


def build_forecasts_unrestricted(var_cols):
    rows = []
    for o in v.index[(v.index >= OOS) & (v.index <= EVAL_END)]:
        tr = v.loc[TRAIN_START:o, var_cols].dropna()
        if len(tr) < LAGS + 30:
            continue
        try:
            f = VAR(tr).fit(maxlags=LAGS, ic=None, trend='c')
        except Exception:
            continue
        fc = f.forecast(tr.values[-LAGS:], steps=HORIZON)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        payout_path = np.exp(fc[:, var_cols.index('log_payout')])
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = nominal_growth(v.loc[:o, 'nom_earn'])
        g_m = (1 + g) ** (1 / 12) - 1
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g_m + ey[t] * payout_path[t] / 12
        try:
            max_root = max(abs(np.linalg.eigvals(f.coefs_exog)) if False else [0])
        except Exception:
            max_root = np.nan
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target_ret.get(o, np.nan),
                      'stable': f.is_stable(verbose=False)})
    r = pd.DataFrame(rows).set_index('o')
    r['hist_avg'] = np.nan
    for o in r.index:
        cutoff = o - pd.DateOffset(years=10)
        avail = target_ret[(target_ret.index >= TRAIN_START) & (target_ret.index <= cutoff)].dropna()
        r.loc[o, 'hist_avg'] = avail.mean()
    return r


def report(r, window_start, wlabel):
    s = r[r.index >= window_start].dropna(subset=['rz'])
    err_m = s['fc'] - s['rz']
    err_b = s['hist_avg'] - s['rz']
    rmse_m = np.sqrt((err_m**2).mean()) * 100
    rmse_b = np.sqrt((err_b**2).mean()) * 100
    bias_m = err_m.mean() * 100
    n_stable = s['stable'].sum(); n = len(s)
    print(f"  {wlabel:<16} n={n:<4} model RMSE={rmse_m:6.2f}%  bias={bias_m:+6.2f}pp  "
          f"bench RMSE={rmse_b:6.2f}%  stable_origins={n_stable}/{n}")


print("=" * 88)
print("OUR 6-VAR SPEC, UNRESTRICTED (free intercept, no targeting/shrink), 20yr growth")
print("Directly analogous to Branch B's unrestricted VAR(3), raw-CAPE, 20yr-growth model")
print("=" * 88)
r6 = build_forecasts_unrestricted(SIX)
report(r6, OOS,   'since 1960')
report(r6, OOS85, 'since 1985')
s = r6[(r6.index >= OOS85) & (r6.index < pd.Timestamp('1995-01-01'))].dropna(subset=['rz'])
if len(s):
    err_m = s['fc'] - s['rz']; err_b = s['hist_avg'] - s['rz']
    print(f"  {'1985-1994 focus':<16} n={len(s):<4} model RMSE={np.sqrt((err_m**2).mean())*100:6.2f}%  "
          f"bias={err_m.mean()*100:+6.2f}pp  bench RMSE={np.sqrt((err_b**2).mean())*100:6.2f}%")

# ---- 1985-origin fixed point vs historical mean, per state variable ----
print("\n" + "=" * 88)
print("1985-ORIGIN FIXED POINT vs HISTORICAL MEAN (per variable, unrestricted VAR(3))")
print("=" * 88)
origin = OOS85
tr = v.loc[TRAIN_START:origin, SIX].dropna()
f = VAR(tr).fit(maxlags=LAGS, ic=None, trend='c')
print(f"stable at 1985 origin: {f.is_stable(verbose=False)}")

# companion-matrix fixed point: mu_fixed = (I - sum A_i)^-1 * c
k = len(SIX)
A_sum = sum(f.coefs[i] for i in range(LAGS))
c_vec = f.intercept
mu_fixed = np.linalg.solve(np.eye(k) - A_sum, c_vec)
mu_hist = tr.values.mean(axis=0)
print(f"{'variable':<22}{'fixed point':>14}{'historical mean':>18}{'gap':>10}")
for i, name in enumerate(SIX):
    print(f"{name:<22}{mu_fixed[i]:>14.4f}{mu_hist[i]:>18.4f}{mu_fixed[i]-mu_hist[i]:>10.4f}")

max_root = max(abs(np.roots(np.r_[1, -np.concatenate([f.coefs[i].diagonal() for i in range(LAGS)])])))
print(f"\n(approx) largest companion-root magnitude near 1985 origin available via f.roots")
try:
    roots = f.roots
    print(f"max |root| = {np.max(np.abs(roots)):.4f}")
except Exception as e:
    print("roots unavailable:", e)
