"""
FIVE- vs SIX-VARIABLE VAR — clean controlled comparison (meeting §4 / item 3).

Everything held identical except the payout treatment:
  - 6-VAR: capped log-payout is an ENDOGENOUS 6th variable; Step 2 uses the
           VAR's own forecasted payout path.
  - 5-VAR: payout is EXOGENOUS; the VAR has the original 5 variables, and Step 2
           uses the latest observable capped payout ratio, held constant over
           the 120-month path (same payout series, same cap, just not modeled).

Common spec (frozen across both):
  mean-targeted VAR(3) | origin-available expanding mean | SHRINK configurable
  | consistent with Davis et al. (2018) 6-mo-lag CAPE, 2-mo-lag CPI | expanding-window nominal
  earnings growth | corrected nominal forward-10yr total-return target
  | same OOS origins (1960/1985 through 2006-12).

Reports RMSE / bias / correlation and the historical-average benchmark RMSE for
each, so the comparison is on the project's terms (economics + benchmark), not a
bare RMSE horse race.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

LAGS = 3
SHRINK = 1.0
CAP = 0.5
HORIZON = 120
OOS = pd.Timestamp('1960-01-01')
OOS85 = pd.Timestamp('1985-01-01')
EVAL_END = pd.Timestamp('2006-12-01')
TRAIN_START = pd.Timestamp('1926-01-01')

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
# Step 2 earnings growth: NOMINAL, 6-month-lagged earnings for real-time
# consistency (Davis et al., 2018; matches Branch B's earnings_lag6 series).
nom_earn = c['earnings_lag6']

# full variable table (payout carried for both; only the VAR column set differs)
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

FIVE = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol']
SIX = FIVE + ['log_payout']
# drop on the SUPERSET so both models use the identical sample (fair comparison)
v = v.dropna(subset=SIX + ['cape_raw'])


def fit_targeted(values, mu, lags, shrink):
    n, k = values.shape
    dev = values - mu
    X = np.empty((n - lags, lags * k))
    for lag in range(lags):
        X[:, lag * k:(lag + 1) * k] = dev[lags - 1 - lag: n - 1 - lag]
    Y = dev[lags:]
    return np.linalg.lstsq(X, Y, rcond=None)[0] * shrink


def forecast_targeted(values, coefs, mu, steps, lags):
    hist = list(values[-lags:]); out = []
    for _ in range(steps):
        lagged = np.asarray(hist[-lags:][::-1])
        pred = mu + (lagged - mu).ravel() @ coefs
        out.append(pred); hist.append(pred)
    return np.asarray(out)


def egrow_expanding(s):
    s = s.dropna()
    if len(s) < 24:
        return 0.045
    return (s.iloc[-1] / s.iloc[0]) ** (12 / (len(s) - 1)) - 1


def run(var_cols, shrink=SHRINK):
    """var_cols determines 5- vs 6-variable. Payout is endogenous iff
    'log_payout' is in var_cols; otherwise it enters Step 2 exogenously as the
    latest observable capped payout."""
    endogenous_payout = 'log_payout' in var_cols
    rows = []
    for o in v.index[(v.index >= OOS) & (v.index <= EVAL_END)]:
        tr = v.loc[TRAIN_START:o, var_cols].dropna()
        if len(tr) < LAGS + 20:
            continue
        vals = tr.values; mu = vals.mean(axis=0)
        coefs = fit_targeted(vals, mu, LAGS, shrink)
        fc = forecast_targeted(vals, coefs, mu, HORIZON, LAGS)
        ey = np.exp(fc[:, 0]); pe = 1 / ey

        if endogenous_payout:
            payout_path = np.exp(fc[:, var_cols.index('log_payout')])
        else:
            latest = v.loc[:o, 'log_payout'].dropna()
            pv = float(np.exp(latest.iloc[-1])) if len(latest) else 0.55
            payout_path = np.full(HORIZON, pv)

        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = egrow_expanding(v.loc[:o, 'nom_earn'])
        g_monthly = (1 + g) ** (1 / 12) - 1   # correct monthly compound rate (not g/12)
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g_monthly + ey[t] * payout_path[t] / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1,
                     'rz': target_ret.get(o, np.nan)})
    r = pd.DataFrame(rows).set_index('o')

    r['hist_avg'] = np.nan
    for o in r.index:
        cutoff = o - pd.DateOffset(years=10)
        avail = target_ret[(target_ret.index >= TRAIN_START) &
                           (target_ret.index <= cutoff)].dropna()
        r.loc[o, 'hist_avg'] = avail.mean()

    out = {}
    for wl, ws in [('1960', OOS), ('1985', OOS85)]:
        s = r[r.index >= ws].dropna(subset=['rz'])
        e = s['fc'] - s['rz']; eb = s['hist_avg'] - s['rz']
        out[wl] = dict(n=len(s), rmse=np.sqrt((e**2).mean())*100, bias=e.mean()*100,
                       corr=np.corrcoef(s['rz'], s['fc'])[0, 1] if len(s) > 2 else np.nan,
                       bench=np.sqrt((eb**2).mean())*100)
    return out


print("=" * 88)
print(f"FIVE- vs SIX-VARIABLE — mean-targeted VAR({LAGS}), shrink={SHRINK}, expanding growth")
print("Only difference: payout endogenous (6-var) vs exogenous latest (5-var). All else frozen.")
print("Common training sample so the comparison is like-for-like. | Davis et al. (2018): 3.2% / 4.1%")
print("=" * 88)
print(f"{'model':<26}{'window':<8}{'n':>5}{'RMSE':>9}{'bias':>9}{'corr':>8}{'bench RMSE':>12}{'beats bench?':>14}")
for name, cols in [('5-var (payout exog.)', FIVE), ('6-var (payout endog.)', SIX)]:
    res = run(cols)
    for wl in ('1960', '1985'):
        d = res[wl]
        beats = 'yes' if d['rmse'] < d['bench'] else 'NO'
        print(f"{name:<26}{wl:<8}{d['n']:>5}{d['rmse']:>8.2f}%{d['bias']:>+8.2f}%"
              f"{d['corr']:>8.3f}{d['bench']:>11.2f}%{beats:>14}")
