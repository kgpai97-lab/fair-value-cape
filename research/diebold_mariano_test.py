"""
DIEBOLD-MARIANO TEST — is the model significantly better than the historical-
average benchmark? (THE central statistical question.)

Two comparisons:
  (A) mean-targeted 6-var VAR(3)  vs  historical-average benchmark
  (B) mean-targeted 6-var VAR(3)  vs  mean-targeted 5-var VAR(3)
      (does endogenous payout significantly improve on exogenous?)

CRITICAL — overlapping returns:
  The forecasts are of 10-year (120-month) returns produced every month, so
  consecutive forecast errors share 119 of 120 months of realized data. The
  loss-differential series d_t is therefore strongly autocorrelated. A naive
  DM statistic (which assumes iid d_t) would grossly overstate significance.
  We use a Newey-West HAC long-run variance with bandwidth h-1 = 119 months
  (Harvey-Leybourne-Newbold small-sample correction applied), the standard
  treatment for overlapping multi-period forecasts.

Loss = squared error. Negative DM => model 1 has LOWER loss (is better).
"""

import pandas as pd
import numpy as np
from scipy import stats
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
FIVE = ['log_cape_yield', 'bond_yield', 'yoy_cpi', 'log_equity_vol', 'log_bond_yield_vol']
SIX = FIVE + ['log_payout']
v = v.dropna(subset=SIX + ['cape_raw'])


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

GROWTH_WINDOW_YRS = 20   # trailing MA window — MATCHES notebook (see Appendix D sweep)

def nominal_growth(hist_nom_earn):
    """Trailing 30yr NOMINAL earnings-growth MA (OLS log-slope, endpoint-robust).
    Origin-available. Identical to fair_value_cape_final.ipynb nominal_growth()."""
    s = hist_nom_earn.dropna()
    s = s[s > 0].iloc[-GROWTH_WINDOW_YRS * 12:]
    if len(s) < 24:
        return 0.04
    t = np.arange(len(s)) / 12.0
    slope = np.polyfit(t, np.log(s.values), 1)[0]
    return np.exp(slope) - 1.0


def build_forecasts(var_cols):
    endog_payout = 'log_payout' in var_cols
    rows = []
    for o in v.index[(v.index >= OOS) & (v.index <= EVAL_END)]:
        tr = v.loc[TRAIN_START:o, var_cols].dropna()
        if len(tr) < LAGS + 20:
            continue
        vals = tr.values; mu = vals.mean(axis=0)
        coefs = fit_targeted(vals, mu, LAGS, SHRINK)
        fc = forecast_targeted(vals, coefs, mu, HORIZON, LAGS)
        ey = np.exp(fc[:, 0]); pe = 1 / ey
        if endog_payout:
            payout_path = np.exp(fc[:, var_cols.index('log_payout')])
        else:
            latest = v.loc[:o, 'log_payout'].dropna()
            pv = float(np.exp(latest.iloc[-1])) if len(latest) else 0.55
            payout_path = np.full(HORIZON, pv)
        cn = v.loc[o, 'cape_raw']
        if pd.isna(cn) or cn <= 0:
            continue
        g = nominal_growth(v.loc[:o, 'nom_earn'])
        g_m = (1 + g) ** (1 / 12) - 1
        pf = np.concatenate([[float(cn)], pe]); mr = np.empty(HORIZON)
        for t in range(HORIZON):
            mr[t] = (pf[t + 1] - pf[t]) / pf[t] + g_m + ey[t] * payout_path[t] / 12
        rows.append({'o': o, 'fc': np.prod(1 + mr) ** 0.1 - 1, 'rz': target_ret.get(o, np.nan)})
    r = pd.DataFrame(rows).set_index('o')
    # historical-average benchmark
    r['hist_avg'] = np.nan
    for o in r.index:
        cutoff = o - pd.DateOffset(years=10)
        avail = target_ret[(target_ret.index >= TRAIN_START) & (target_ret.index <= cutoff)].dropna()
        r.loc[o, 'hist_avg'] = avail.mean()
    return r


def newey_west_lrv(d, bandwidth):
    """Newey-West long-run variance of the mean of d (HAC), Bartlett kernel."""
    d = np.asarray(d, dtype=float); n = len(d); dbar = d.mean(); e = d - dbar
    gamma0 = (e @ e) / n
    lrv = gamma0
    for k in range(1, bandwidth + 1):
        w = 1.0 - k / (bandwidth + 1)          # Bartlett weight
        gk = (e[k:] @ e[:-k]) / n
        lrv += 2 * w * gk
    return lrv, dbar, n


def dm_test(loss1, loss2, h=HORIZON, label=''):
    """DM test with HAC (overlap) correction + Harvey-Leybourne-Newbold small-
    sample adjustment. d = loss1 - loss2; negative mean => model 1 better."""
    d = np.asarray(loss1) - np.asarray(loss2)
    bw = h - 1                                  # overlap bandwidth = 119
    lrv, dbar, n = newey_west_lrv(d, bw)
    if lrv <= 0:
        lrv = (d - dbar) @ (d - dbar) / n       # fallback
    dm = dbar / np.sqrt(lrv / n)
    # Harvey, Leybourne & Newbold (1997) small-sample correction
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_adj = dm * hln
    # use t distribution with n-1 df (HLN recommendation)
    p = 2 * (1 - stats.t.cdf(abs(dm_adj), df=n - 1))
    return dm_adj, p, n, dbar


def report(r, window_start, wlabel):
    s = r[r.index >= window_start].dropna(subset=['rz'])
    err_m = s['fc'] - s['rz']
    err_b = s['hist_avg'] - s['rz']
    loss_m = err_m ** 2; loss_b = err_b ** 2
    rmse_m = np.sqrt(loss_m.mean()) * 100
    rmse_b = np.sqrt(loss_b.mean()) * 100
    dm, p, n, dbar = dm_test(loss_m.values, loss_b.values, label=wlabel)
    verdict = ('model SIGNIFICANTLY better' if (dm < 0 and p < 0.05) else
               'benchmark SIGNIFICANTLY better' if (dm > 0 and p < 0.05) else
               'NOT significantly different')
    print(f"  {wlabel:<14} n={n:<4} model RMSE={rmse_m:5.2f}%  bench RMSE={rmse_b:5.2f}%  "
          f"DM={dm:+6.2f}  p={p:6.3f}  -> {verdict}")
    return s


print("=" * 92)
print("DIEBOLD-MARIANO  —  overlapping-return HAC (Newey-West bw=119) + HLN correction")
print("Loss = squared error.  Negative DM => first model has lower loss (better).")
print("=" * 92)

r6 = build_forecasts(SIX)
r5 = build_forecasts(FIVE)

print("\n(A) 6-var VAR(3) mean-targeted  vs  HISTORICAL-AVERAGE benchmark:")
report(r6, OOS,   'since 1960')
report(r6, OOS85, 'since 1985')

print("\n    5-var VAR(3) mean-targeted  vs  HISTORICAL-AVERAGE benchmark (for context):")
report(r5, OOS,   'since 1960')
report(r5, OOS85, 'since 1985')

print("\n(B) 6-var  vs  5-var  (does endogenous payout SIGNIFICANTLY improve accuracy?)")
for wlabel, ws in [('since 1960', OOS), ('since 1985', OOS85)]:
    s6 = r6[r6.index >= ws].dropna(subset=['rz'])
    s5 = r5[r5.index >= ws].dropna(subset=['rz'])
    idx = s6.index.intersection(s5.index)
    l6 = ((s6.loc[idx, 'fc'] - s6.loc[idx, 'rz']) ** 2).values
    l5 = ((s5.loc[idx, 'fc'] - s5.loc[idx, 'rz']) ** 2).values
    dm, p, n, dbar = dm_test(l6, l5)
    verdict = ('6-var SIGNIFICANTLY better' if (dm < 0 and p < 0.05) else
               '5-var SIGNIFICANTLY better' if (dm > 0 and p < 0.05) else
               'NOT significantly different')
    print(f"  {wlabel:<14} n={n:<4} DM={dm:+6.2f}  p={p:6.3f}  -> {verdict}")

print("\nNote: with overlapping 10-yr returns the effective independent sample is")
print("~n/120, so power is low; 'not significant' is expected and honest, not a bug.")

# ─────────────────────────────────────────────────────────────
# SENSITIVITY: how the DM verdict depends on the HAC bandwidth.
# Davis et al. (2018) claim 1% significance since 1985. That is only reproducible if the
# overlap is NOT (or barely) corrected. bw=0 => naive iid DM (wrong for
# overlapping returns but standard in much of this literature); bw=119 => full
# overlap correction (correct). We show the p-value across bandwidths so the
# team can see exactly where Davis et al.'s (2018) "99%" claim comes from.
# ─────────────────────────────────────────────────────────────
def dm_p_bw(loss1, loss2, bw, h=HORIZON):
    d = np.asarray(loss1) - np.asarray(loss2); n = len(d)
    lrv, dbar, _ = newey_west_lrv(d, bw) if bw > 0 else \
        (((d - d.mean()) @ (d - d.mean())) / n, d.mean(), n)
    if lrv <= 0: lrv = ((d - d.mean()) @ (d - d.mean())) / n
    dm = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= hln
    return dm, 2 * (1 - stats.t.cdf(abs(dm), df=n - 1))

print("\n" + "=" * 92)
print("HAC-BANDWIDTH SENSITIVITY — 6-var vs benchmark (why Davis et al. (2018) can report 1%)")
print("=" * 92)
print(f"{'bandwidth':<12}{'1960 DM':>10}{'1960 p':>10}{'1985 DM':>10}{'1985 p':>10}   interpretation")
for bw, note in [(0, 'naive iid (overstates)'), (12, 'short lag'),
                 (60, 'half overlap'), (119, 'full overlap (correct)')]:
    line = f"{bw:<12}"
    for ws in (OOS, OOS85):
        s = r6[r6.index >= ws].dropna(subset=['rz'])
        lm = ((s['fc'] - s['rz']) ** 2).values
        lb = ((s['hist_avg'] - s['rz']) ** 2).values
        dm, p = dm_p_bw(lm, lb, bw)
        line += f"{dm:>10.2f}{p:>10.3f}"
    print(line + f"   {note}")
